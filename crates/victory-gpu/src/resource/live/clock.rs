//! `VICTORY_SWEEP_CLOCK=1` (with `VICTORY_SWEEP_LIVE=1`; off by default):
//! the live sweep walks the index ([`super::LIVE`]) as a clock hand instead
//! of copying a window of 16,384, sorting it oldest first and walking what
//! its time allows.
//!
//! Downtown the window sweep looked at 49,152 textures, let 4 go and left
//! 48,550 (3.1 GB) "when the time was up": the copy and the look took
//! 1.5 ms of its 2, and its next window began past the whole of the last,
//! so most of each was skipped until the cursor came round ~9 s later. The
//! hand takes [`CHUNK`] entries at a time from where it stopped, holding the
//! table's lock (`super::super::textures`) around each chunk and the
//! index's only while it copies them (`super::super::let_go_one` takes the
//! index's lock to take one out), asks of each the cheap idle test and then
//! `let_go_one` with every rule it had, and goes on only past what it
//! asked. It asks the time every 32 and after each chunk. At the index's
//! end (a lap done) it goes on from the first, until its time or enough
//! let go stops it or it comes round to the entry it began at (the whole
//! index walked in one sweep: it stops there, and the next begins there).

use super::super::{HostTexture, Resource, Why, WHY};
use super::{Swept, copy_bytes, sampled_bytes_of};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

/// `VICTORY_SWEEP_SLOT_SKIP=1`: copies held by a descriptor slot gone past.
pub(super) mod slot_skip;
/// `VICTORY_SWEEP_TRY_LOCK=1`: each chunk tries the table's lock.
mod try_lock;

/// `VICTORY_SWEEP_CLOCK=1`, with `VICTORY_SWEEP_LIVE=1` only.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("VICTORY_SWEEP_CLOCK");
        let on = asked && super::on();
        if on {
            tracing::info!(
                "VICTORY_SWEEP_CLOCK=1: the live texture sweep walks its index as a clock, {CHUNK} at a time from where it \
                 stopped, without a window or a sort"
            );
        } else if asked {
            tracing::warn!("VICTORY_SWEEP_CLOCK=1 is off without VICTORY_SWEEP_LIVE=1");
        }
        on
    })
}

/// Entries of the index taken at a time, under the table's lock.
pub(super) const CHUNK: usize = 256;

/// The most copies of each reason kept by the cheap test whose bytes one
/// chunk reads (`super::sampled_bytes_of`).
pub(super) const CHUNK_SAMPLE: usize = 16;

/// Where the hand stands: the next entry it asks is the first at or past it.
static HAND: AtomicU64 = AtomicU64::new(0);

/// Since the start: sweeps, entries walked, microseconds walking (from the
/// first chunk had on, the waits for the table's lock with it), chunks,
/// laps completed, sweeps stopped when the time was up, once enough was let
/// go, and back at the entry they began at (the whole index walked).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// The longest the table's lock was held for one chunk (µs) since the line
/// took it.
static HOLD_MAX: AtomicU64 = AtomicU64::new(0);

/// One lap's walk: entries, let go and their bytes, held by a descriptor
/// slot, and when it began (`crate::host::now_ms`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Lap {
    walked: u64,
    let_go: u64,
    bytes: u64,
    slot_held: u64,
    began_ms: u64,
}

const NO_LAP: Lap = Lap { walked: 0, let_go: 0, bytes: 0, slot_held: 0, began_ms: 0 };

/// The lap under way, and the last completed with how long it took (ms).
struct Laps {
    now: Lap,
    last: Option<(Lap, u64)>,
}

static LAPS: Mutex<Laps> = Mutex::new(Laps { now: NO_LAP, last: None });

fn laps() -> std::sync::MutexGuard<'static, Laps> {
    LAPS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Up to `chunk` entries of `set` at or past `from` and before `until`,
/// and whether they reach `until` (`usize::MAX`: the set's end).
fn chunk_from(set: &BTreeSet<usize>, from: usize, until: usize, chunk: usize) -> (Vec<usize>, bool) {
    if from >= until {
        return (Vec::new(), true);
    }
    let taken: Vec<usize> = set.range(from..until).take(chunk).copied().collect();
    let end = taken.len() < chunk;
    (taken, end)
}

/// Where the hand goes once the first `asked` of `chunk` (taken at `from`;
/// `end`: they reach the index's end) were asked: past the last asked, or
/// where it was if none was; to the first again once all to the end were
/// asked, with a lap done.
fn advance(from: usize, chunk: &[usize], asked: usize, end: bool) -> (usize, bool) {
    if end && asked >= chunk.len() {
        return (0, true);
    }
    match asked.checked_sub(1).and_then(|i| chunk.get(i)) {
        Some(&at) => (at.saturating_add(1), false),
        None => (from, false),
    }
}

/// Where the hand goes after a chunk of a sweep that began at `start`
/// (`wrapped`: it went on from the first past the index's end, and the
/// chunk was taken short of `start`): on from `.0`; `.1`: it came to the
/// index's end, a lap done; `.2`: it came round to `start`, the whole index
/// walked, and the sweep stops (the hand at `start`).
fn after_chunk(from: usize, start: usize, wrapped: bool, chunk: &[usize], asked: usize, end: bool) -> (usize, bool, bool) {
    match advance(from, chunk, asked, end) {
        (next, false) => (next, false, false),
        // From the first on to where it began: back there.
        (_, true) if wrapped => (start, false, true),
        // The index's end: on from the first, unless it began there.
        (_, true) => (0, true, start == 0),
    }
}

/// Why a sweep stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    OutOfTime,
    Enough,
    /// Back at the entry it began at, the whole index walked.
    Round,
    /// The table's lock busy at a chunk (`VICTORY_SWEEP_TRY_LOCK=1`).
    Busy,
}

/// What a sweep walked, let go (and the bytes) and found held by a
/// descriptor slot until now, as a [`Lap`] (`began_ms` 0).
fn walked_so_far(walked: u64, why: &[u64; WHY], bytes: u64) -> Lap {
    Lap { walked, let_go: why[Why::LetGo as usize], bytes, slot_held: why[Why::SlotHeld as usize], began_ms: 0 }
}

/// [`walked_so_far`] `now` less `before`, an earlier of the same sweep.
fn since(now: Lap, before: Lap) -> Lap {
    Lap {
        walked: now.walked - before.walked,
        let_go: now.let_go - before.let_go,
        bytes: now.bytes - before.bytes,
        slot_held: now.slot_held - before.slot_held,
        began_ms: 0,
    }
}

/// Adds `stretch` of a sweep to the lap under way; with `done` (the hand
/// came to the index's end) that lap is completed, if it walked any (an
/// empty index comes to its end at every sweep: not counted).
fn add_to_lap(stretch: Lap, done: bool) {
    let mut laps = laps();
    let now_ms = crate::host::now_ms();
    let lap = &mut laps.now;
    if lap.began_ms == 0 {
        lap.began_ms = now_ms.max(1);
    }
    lap.walked += stretch.walked;
    lap.let_go += stretch.let_go;
    lap.bytes += stretch.bytes;
    lap.slot_held += stretch.slot_held;
    if done && lap.walked > 0 {
        COUNTS[4].fetch_add(1, Relaxed);
        let done = *lap;
        laps.last = Some((done, now_ms.saturating_sub(done.began_ms)));
        laps.now = Lap { began_ms: now_ms.max(1), ..NO_LAP };
    }
}

/// The clock sweep: as `super::sweep`, with idle time `idle_ms`, at most
/// `most` bytes, `budget` from `began`.
pub(super) fn sweep(
    idle_ms: u64,
    most: u64,
    budget: Option<std::time::Duration>,
    began: std::time::Instant,
) -> Swept {
    let mut why = [0u64; WHY];
    let mut why_bytes = [0u64; WHY];
    let mut gone: Vec<(usize, Arc<HostTexture>)> = Vec::new();
    let mut bytes = 0u64;
    let out_of_time = || budget.is_some_and(|b| began.elapsed() >= b);
    let mut from = HAND.load(Relaxed) as usize;
    let start = from;
    // (Past the index's end: on from the first, short of `start`.)
    let mut wrapped = false;
    // (What was walked until the lap done at the index's end.)
    let mut lap_before = NO_LAP;
    let (mut walked, mut chunks, mut hold_max) = (0u64, 0u64, 0u64);
    let mut locked = None;
    let mut skip = slot_skip::on().then(|| slot_skip::Walk::new(COUNTS[4].load(Relaxed)));
    let stop = loop {
        if bytes >= most {
            break Stop::Enough;
        }
        if out_of_time() {
            break Stop::OutOfTime;
        }
        // The table's lock first and around the chunk: a texture in the
        // index while it is held is alive (`Drop for Resource` takes it out
        // under it). The index's lock only to copy the chunk.
        let all = if try_lock::on() {
            let Some(all) = super::super::textures_now() else {
                try_lock::busy(chunks == 0);
                break Stop::Busy;
            };
            all
        } else {
            super::super::textures()
        };
        let held = std::time::Instant::now();
        let until = if wrapped { start } else { usize::MAX };
        let (chunk, end) = chunk_from(&super::live(), from, until, CHUNK);
        // (Until the table's lock and the first chunk were had.)
        locked.get_or_insert_with(|| began.elapsed());
        // (Those the cheap test kept, by why: their bytes from a sample.)
        let mut kept_at: [Vec<usize>; WHY] = std::array::from_fn(|_| Vec::new());
        let mut asked = 0;
        let mut stopped = None;
        for (i, &at) in chunk.iter().enumerate() {
            if bytes >= most {
                stopped = Some(Stop::Enough);
                break;
            }
            if i & 31 == 31 && out_of_time() {
                stopped = Some(Stop::OutOfTime);
                break;
            }
            asked += 1;
            // SAFETY: in the index under the table's lock (above).
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            let kept = if used == 0 {
                Why::NeverUsed
            } else if !super::super::fills(&r.desc) {
                Why::HostFills
            } else if !crate::host::long_ago(used, idle_ms, super::super::SWEEP_IDLE_FRAMES) {
                Why::NotIdle
            } else {
                // (`VICTORY_SWEEP_SLOT_SKIP=1`: one found held by a slot gone
                // past until its state can have changed.)
                let look = skip.as_mut().map(|walk| walk.look(at, used));
                if look == Some(slot_skip::Look::Skip) {
                    continue;
                }
                let went = super::super::let_go_one(at, r, idle_ms);
                if let (Some(walk), Some(look)) = (skip.as_mut(), look) {
                    walk.asked(at, used, look, went.as_ref().err().copied());
                }
                match went {
                    Ok(host) => {
                        why[Why::LetGo as usize] += 1;
                        why_bytes[Why::LetGo as usize] += host.bytes;
                        bytes += host.bytes;
                        gone.push((at, host));
                    }
                    Err(kept) => {
                        why[kept as usize] += 1;
                        why_bytes[kept as usize] += copy_bytes(at);
                    }
                }
                continue;
            };
            why[kept as usize] += 1;
            kept_at[kept as usize].push(at);
        }
        for (sum, kept) in why_bytes.iter_mut().zip(&kept_at) {
            *sum += sampled_bytes_of(kept, CHUNK_SAMPLE, copy_bytes);
        }
        drop(all);
        hold_max = hold_max.max(held.elapsed().as_micros() as u64);
        chunks += 1;
        walked += asked as u64;
        let (next, lap, round) = after_chunk(from, start, wrapped, &chunk, asked, end);
        from = next;
        if lap {
            let so_far = walked_so_far(walked, &why, bytes);
            add_to_lap(since(so_far, lap_before), true);
            lap_before = so_far;
            wrapped = true;
            if let Some(walk) = skip.as_mut() {
                walk.lap(COUNTS[4].load(Relaxed));
            }
        }
        if round {
            break Stop::Round;
        }
        if let Some(stop) = stopped {
            break stop;
        }
    };
    HAND.store(from as u64, Relaxed);
    if let Some(walk) = skip {
        walk.done();
    }
    why[Why::Looked as usize] += walked;
    let walk_us = began.elapsed().saturating_sub(locked.unwrap_or_default()).as_micros() as u64;
    let stop_at = match stop {
        Stop::OutOfTime => Some(5),
        Stop::Enough => Some(6),
        Stop::Round => Some(7),
        // (Counted by `try_lock`.)
        Stop::Busy => None,
    };
    for (i, n) in [(0, 1), (1, walked), (2, walk_us), (3, chunks)] {
        COUNTS[i].fetch_add(n, Relaxed);
    }
    if let Some(i) = stop_at {
        COUNTS[i].fetch_add(1, Relaxed);
    }
    HOLD_MAX.fetch_max(hold_max, Relaxed);
    // (The rest since the index's end, or all of it: in the lap under way.)
    add_to_lap(since(walked_so_far(walked, &why, bytes), lap_before), false);
    for (count, n) in super::LIVE_WHY.iter().zip(why) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in super::LIVE_WHY_BYTES.iter().zip(why_bytes) {
        count.fetch_add(n, Relaxed);
    }
    let locked_us = locked.unwrap_or_default().as_micros() as u64;
    for (count, n) in super::LIVE_TIME.iter().zip([1, locked_us, 0, walk_us, 0]) {
        count.fetch_add(n, Relaxed);
    }
    super::LIVE_BYTES.fetch_add(bytes, Relaxed);
    let first = gone.first().map(|&(at, _)| at);
    Swept { why, bytes, first, to_retire: gone.into_iter().map(|(_, host)| host).collect() }
}

/// The clock's part of the live sweep's line: its counts since the line
/// before (`now`, `before` as [`COUNTS`]), the longest hold of the table's
/// lock for a chunk, the last lap completed with its time, and the lap
/// under way.
fn part(now: &[u64; 8], before: &[u64; 8], hold_max_us: u64, last: Option<(Lap, u64)>, lap: Lap) -> String {
    let d = |i: usize| now[i].saturating_sub(before[i]);
    let (sweeps, walked) = (d(0), d(1));
    let last = match last {
        Some((l, ms)) => format!(
            "the last walked {}, let go {} ({} MB), {} held by a descriptor slot, in {:.1} s",
            l.walked,
            l.let_go,
            l.bytes >> 20,
            l.slot_held,
            ms as f64 / 1000.0
        ),
        None => "none yet".to_string(),
    };
    format!(
        "clock (VICTORY_SWEEP_CLOCK=1): walked {walked} in {sweeps} sweeps ({} a sweep) and {} chunks, {:.2} µs a walked \
         entry (with the waits for the table's lock), the table's lock held at most {hold_max_us} µs for a chunk; stopped {} \
         when the time was up, {} once enough was let go, {} back where they began (the whole index walked); {} laps completed, {last}; this lap so far \
         walked {}, let go {} ({} MB), {} held by a descriptor slot",
        walked / sweeps.max(1),
        d(3),
        d(2) as f64 / walked.max(1) as f64,
        d(5),
        d(6),
        d(7),
        d(4),
        lap.walked,
        lap.let_go,
        lap.bytes >> 20,
        lap.slot_held,
    )
}

/// The clock's part of the line now, and the counts it was made of (for
/// `before` of the next): the longest hold starts again.
pub(super) fn part_now(before: &[u64; 8]) -> (String, [u64; 8]) {
    let now = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let hold = HOLD_MAX.swap(0, Relaxed);
    let (last, lap) = {
        let laps = laps();
        (laps.last, laps.now)
    };
    let mut text = part(&now, before, hold, last, lap);
    // (The skip's and the try's counts after the clock's, with their switches.)
    if slot_skip::on() {
        text = format!("{text}; {}", slot_skip::part_now());
    }
    if try_lock::on() {
        text = format!("{text}; {}", try_lock::part_now());
    }
    (text, now)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunk_is_taken_from_the_hand_and_says_whether_it_reaches_the_end() {
        let set: BTreeSet<usize> = [10, 20, 30, 40, 50].into_iter().collect();
        let all = usize::MAX;
        assert_eq!(chunk_from(&set, 0, all, 2), (vec![10, 20], false));
        assert_eq!(chunk_from(&set, 21, all, 2), (vec![30, 40], false));
        assert_eq!(chunk_from(&set, 41, all, 2), (vec![50], true));
        assert_eq!(chunk_from(&set, 51, all, 2), (vec![], true));
        assert_eq!(chunk_from(&BTreeSet::new(), 0, all, CHUNK), (vec![], true));
        // Short of where a sweep began, past the index's end.
        assert_eq!(chunk_from(&set, 0, 30, 2), (vec![10, 20], false));
        assert_eq!(chunk_from(&set, 21, 30, 2), (vec![], true));
        // A full chunk up to it: the next is empty and reaches it.
        assert_eq!(chunk_from(&set, 0, 31, 3), (vec![10, 20, 30], false));
        assert_eq!(chunk_from(&set, 31, 31, 3), (vec![], true));
        assert_eq!(chunk_from(&set, 31, 30, 2), (vec![], true));
    }

    #[test]
    fn the_hand_goes_only_past_what_was_asked() {
        // All of a full chunk asked: past its last.
        assert_eq!(advance(0, &[10, 20], 2, false), (21, false));
        // Stopped after the first of three: past it alone, the rest asked next.
        assert_eq!(advance(5, &[10, 20, 30], 1, false), (11, false));
        // None asked: where it was.
        assert_eq!(advance(5, &[10, 20, 30], 0, false), (5, false));
        // Short of the end of a chunk that reaches the index's end: no lap.
        assert_eq!(advance(41, &[50, 60], 1, true), (51, false));
    }

    #[test]
    fn the_hand_wraps_at_the_end_with_a_lap() {
        // All to the end: to the first again, a lap done.
        assert_eq!(advance(41, &[50], 1, true), (0, true));
        // A full chunk that ended at the last entry: the next is empty and
        // reaches the end.
        assert_eq!(advance(51, &[], 0, true), (0, true));
        // A walk over the whole index chunk by chunk comes back to 0 once.
        let set: BTreeSet<usize> = (1..=7).map(|i| i * 8).collect();
        let (mut from, mut laps, mut asked_all) = (0, 0, Vec::new());
        for _ in 0..5 {
            let (chunk, end) = chunk_from(&set, from, usize::MAX, 3);
            asked_all.extend_from_slice(&chunk);
            let (next, lap) = advance(from, &chunk, chunk.len(), end);
            from = next;
            if lap {
                laps += 1;
                break;
            }
        }
        assert_eq!((from, laps), (0, 1));
        assert_eq!(asked_all, set.iter().copied().collect::<Vec<_>>());
    }

    /// One sweep from `start` with chunks of `chunk`, asking all of each:
    /// what it asked in order, the laps done, where the hand stands after.
    fn one_sweep(set: &BTreeSet<usize>, start: usize, chunk: usize) -> (Vec<usize>, u32, usize) {
        let (mut from, mut wrapped, mut laps, mut asked_all) = (start, false, 0, Vec::new());
        for _ in 0..100 {
            let until = if wrapped { start } else { usize::MAX };
            let (taken, end) = chunk_from(set, from, until, chunk);
            asked_all.extend_from_slice(&taken);
            let (next, lap, round) = after_chunk(from, start, wrapped, &taken, taken.len(), end);
            from = next;
            if lap {
                laps += 1;
                wrapped = true;
            }
            if round {
                return (asked_all, laps, from);
            }
        }
        panic!("the sweep never came round");
    }

    #[test]
    fn a_sweep_goes_on_past_the_end_until_it_comes_round() {
        let set: BTreeSet<usize> = (1..=7).map(|i| i * 8).collect();
        // From the middle: to the end, a lap, then the first up to where it
        // began; the hand stays there.
        assert_eq!(one_sweep(&set, 33, 3), (vec![40, 48, 56, 8, 16, 24, 32], 1, 33));
        // The hand past the last entry: not an empty sweep but the whole index.
        assert_eq!(one_sweep(&set, 57, 3), (vec![8, 16, 24, 32, 40, 48, 56], 1, 57));
        // A full chunk that ended at the last entry: on past it.
        assert_eq!(one_sweep(&set, 33, 3).0, one_sweep(&set, 33, 4).0);
        // From the first: one lap, the hand back at the first.
        assert_eq!(one_sweep(&set, 0, 3), (set.iter().copied().collect(), 1, 0));
        // An entry at the start itself is asked in the first stretch alone.
        assert_eq!(one_sweep(&set, 32, 2), (vec![32, 40, 48, 56, 8, 16, 24], 1, 32));
        // An empty index: nothing, and the hand where it was.
        assert_eq!(one_sweep(&BTreeSet::new(), 33, 3), (vec![], 1, 33));
        // Stopped short within the stretch after the end: on from there,
        // still short of the start.
        assert_eq!(after_chunk(0, 33, true, &[8, 16, 24], 2, false), (17, false, false));
        assert_eq!(after_chunk(17, 33, true, &[24, 32], 1, true), (25, false, false));
        assert_eq!(after_chunk(25, 33, true, &[32], 1, true), (33, false, true));
    }

    #[test]
    fn the_clocks_part_says_what_it_walked_and_its_laps() {
        let now = [4, 1000, 2000, 6, 1, 2, 1, 1];
        let lap = Lap { walked: 10, let_go: 1, bytes: 3 << 20, slot_held: 2, began_ms: 5 };
        let last = Some((Lap { walked: 900, let_go: 30, bytes: 64 << 20, slot_held: 12, began_ms: 1 }, 2500));
        let s = part(&now, &[0; 8], 700, last, lap);
        assert!(s.starts_with("clock (VICTORY_SWEEP_CLOCK=1): walked 1000 in 4 sweeps (250 a sweep) and 6 chunks, 2.00 µs"), "{s}");
        assert!(s.contains("held at most 700 µs for a chunk; stopped 2 when the time was up, 1 once enough"), "{s}");
        assert!(s.contains("1 back where they began (the whole index walked); 1 laps completed"), "{s}");
        assert!(s.contains("1 laps completed, the last walked 900, let go 30 (64 MB), 12 held by a descriptor slot, in 2.5 s"), "{s}");
        assert!(s.ends_with("this lap so far walked 10, let go 1 (3 MB), 2 held by a descriptor slot"), "{s}");
        assert!(part(&now, &now, 0, None, NO_LAP).contains("0 laps completed, none yet"));
    }
}
