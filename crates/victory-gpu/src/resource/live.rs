//! `VICTORY_SWEEP_LIVE=1` (off by default): the idle texture sweep
//! (`super::let_go_idle`) walks only the textures that have a host copy now,
//! oldest first, instead of a window of the whole table.
//!
//! The table holds every title texture alive, with or without a copy; the
//! sweep looked at 16,384 of them a second with 2 ms to spend, and most of
//! what it looked at had nothing to let go: a ten-minute drive counted 2.23
//! million "without a host copy" and 2.68 million left "when the time was
//! up" against 105,905 copies let go. With the switch a second index,
//! [`LIVE`], holds the textures whose copy is made (`super::hosted`) until
//! it is taken out again (`super::let_go_one`, `super::want_level`,
//! `super::grow_small`, `super::hosted` made whole, `Drop for Resource`);
//! the sweep takes its window from that, sorts it by when each was last
//! asked for, and lets go with every rule it had (`super::let_go_one`: the
//! host renders to it, the host copied into it, a list or a slot holds it,
//! not idle). Its own line every five seconds says what it looked at and
//! let go.
//!
//! An entry is put in or taken out under the texture's copy lock, and taken
//! out by `Drop for Resource` under the table's lock: the sweep holds the
//! table's lock while it takes its window and looks at the textures, so a
//! texture in the index then is alive.

use super::{HostTexture, Resource, Why, WHY};

/// `VICTORY_SWEEP_CLOCK=1`: the index walked as a clock, without a window.
mod clock;
use std::collections::BTreeSet;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

/// `VICTORY_SWEEP_LIVE=1`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SWEEP_LIVE");
        if on {
            tracing::info!(
                "VICTORY_SWEEP_LIVE=1: the texture sweep walks only the textures with a host copy, oldest first"
            );
        }
        on
    })
}

/// Textures with a host copy now, by the address of their table entry
/// (`super::TEXTURES`). Kept only with [`on`].
static LIVE: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

fn live() -> std::sync::MutexGuard<'static, BTreeSet<usize>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Texture `at` has a host copy now (its copy lock held).
pub(super) fn made(at: usize) {
    if on() {
        live().insert(at);
    }
}

/// Texture `at` has no host copy any more (its copy lock held, or the
/// table's lock by `Drop for Resource`).
pub(super) fn gone(at: usize) {
    if on() {
        live().remove(&at);
        // (`VICTORY_SWEEP_SLOT_SKIP=1`: its note goes too.)
        clock::slot_skip::forget(at);
    }
}

/// Textures one sweep looks at: as the old window of the table.
const PART: usize = 16384;

/// Where the next window begins.
static FROM: AtomicU64 = AtomicU64::new(0);

/// Since the start (the live sweep only): its counts of [`Why`] and the
/// bytes it let go.
static LIVE_WHY: [AtomicU64; WHY] = [const { AtomicU64::new(0) }; WHY];
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
/// The same of the bytes of the copies of each [`Why`] (those of copies
/// busy at the look are not counted; past [`SAMPLE`] of a group, from a
/// sample of them), and the sweeps' time: sweeps,
/// microseconds until the table's lock and the window were had, of the look
/// before the walk, of the walk, and of counting what was left.
static LIVE_WHY_BYTES: [AtomicU64; WHY] = [const { AtomicU64::new(0) }; WHY];
static LIVE_TIME: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`window`] of the index now, its lock held only to copy it
/// (`VICTORY_MIP_CENSUS=1`'s walk, under the table's lock).
pub(super) fn window_now(from: usize, part: usize) -> (Vec<usize>, usize, bool) {
    window(&live(), from, part)
}

/// Up to `part` entries of `set` from `from` on: the window, where the next
/// begins, and whether it reached the end (the next begins at 0).
fn window(set: &BTreeSet<usize>, from: usize, part: usize) -> (Vec<usize>, usize, bool) {
    let slice: Vec<usize> = set.range(from..).take(part).copied().collect();
    let next = slice.last().map_or(0, |&at| at.saturating_add(1));
    let end = slice.len() < part;
    (slice, if end { 0 } else { next }, end)
}

/// Of `(used, at)`, the textures oldest first: by the time in `used`
/// (`crate::host::moment`, its low half), as the old sweep under a limit.
fn oldest_first(mut by_age: Vec<(u64, usize)>) -> Vec<usize> {
    by_age.sort_unstable_by_key(|&(used, at)| (used & 0xffff_ffff, at));
    by_age.into_iter().map(|(_, at)| at).collect()
}

/// What one walk did: its counts of [`Why`] (not [`Why::Looked`]) and
/// their bytes, the bytes let go, what it let go, in order, and where it
/// stopped (the rest left, counted as [`Why::Enough`] or
/// [`Why::OutOfTime`]).
#[derive(Debug)]
struct Walked<T> {
    why: [u64; WHY],
    why_bytes: [u64; WHY],
    bytes: u64,
    gone: Vec<(usize, T)>,
    stopped: usize,
}

/// Lets go of `candidates` in order with `let_go` (a value and its bytes,
/// or why it stays) until `most` bytes are let go or `out_of_time` says so
/// (asked every 32, as the old sweep). `bytes_of` says the bytes of the
/// copy of one kept (not of those left: [`left_bytes`]).
fn walk<T>(
    candidates: &[usize],
    most: u64,
    mut out_of_time: impl FnMut() -> bool,
    mut let_go: impl FnMut(usize) -> Result<(T, u64), Why>,
    mut bytes_of: impl FnMut(usize) -> u64,
) -> Walked<T> {
    let looked = candidates.len();
    let mut w = Walked { why: [0; WHY], why_bytes: [0; WHY], bytes: 0, gone: Vec::new(), stopped: looked };
    for (i, &at) in candidates.iter().enumerate() {
        if w.bytes >= most {
            w.why[Why::Enough as usize] += (looked - i) as u64;
            w.stopped = i;
            break;
        }
        if i & 31 == 31 && out_of_time() {
            w.why[Why::OutOfTime as usize] += (looked - i) as u64;
            w.stopped = i;
            break;
        }
        match let_go(at) {
            Ok((value, bytes)) => {
                w.why[Why::LetGo as usize] += 1;
                w.why_bytes[Why::LetGo as usize] += bytes;
                w.bytes += bytes;
                w.gone.push((at, value));
            }
            Err(why) => {
                w.why[why as usize] += 1;
                w.why_bytes[why as usize] += bytes_of(at);
            }
        }
    }
    w
}

/// The bytes of the copies of `left` (those a walk left: `Walked::stopped`
/// on), counted as `why` into `why_bytes` ([`sampled_bytes`]).
fn left_bytes(left: &[usize], why: Why, why_bytes: &mut [u64; WHY], bytes_of: impl FnMut(usize) -> u64) {
    why_bytes[why as usize] += sampled_bytes(left, bytes_of);
}

/// The most copies whose bytes one group of a sweep reads ([`sampled_bytes`]).
const SAMPLE: usize = 256;

/// The bytes of the copies of `items` by `bytes_of`: all of them up to
/// [`SAMPLE`], else every n-th of them (at most [`SAMPLE`]) scaled to all.
/// The sweep reads them under the table's lock: a window of 16,384 left
/// when the time was up must not hold it for 16,384 copy locks.
fn sampled_bytes(items: &[usize], bytes_of: impl FnMut(usize) -> u64) -> u64 {
    sampled_bytes_of(items, SAMPLE, bytes_of)
}

/// [`sampled_bytes`] reading at most `sample` copies.
fn sampled_bytes_of(items: &[usize], sample: usize, mut bytes_of: impl FnMut(usize) -> u64) -> u64 {
    let step = items.len().div_ceil(sample.max(1)).max(1);
    let (mut sum, mut read) = (0u64, 0u64);
    for &at in items.iter().step_by(step) {
        sum += bytes_of(at);
        read += 1;
    }
    if read == 0 { 0 } else { (u128::from(sum) * items.len() as u128 / u128::from(read)) as u64 }
}

/// The bytes of the host copy of the texture at `at` (its table entry,
/// alive under the table's lock), 0 if it has none or it is busy.
fn copy_bytes(at: usize) -> u64 {
    // SAFETY: called under the table's lock for an entry in the index.
    let r = unsafe { &*(at as *const Resource) };
    r.host.made.try_lock().ok().and_then(|made| made.as_ref().map(|(host, _)| host.bytes)).unwrap_or(0)
}

/// One sweep over the textures with a host copy (`super::let_go_idle`
/// with [`on`]): its counts of [`Why`], the bytes let go, the first let go,
/// and the copies to retire.
pub(super) struct Swept {
    pub(super) why: [u64; WHY],
    pub(super) bytes: u64,
    pub(super) first: Option<usize>,
    pub(super) to_retire: Vec<std::sync::Arc<HostTexture>>,
}

/// The sweep over the textures with a host copy: as `super::let_go_idle`,
/// with idle time `idle_ms`, at most `most` bytes, `budget` from `began`.
pub(super) fn sweep(
    idle_ms: u64,
    most: u64,
    budget: Option<std::time::Duration>,
    began: std::time::Instant,
) -> Swept {
    if clock::on() {
        return clock::sweep(idle_ms, most, budget, began);
    }
    let mut why = [0u64; WHY];
    let mut why_bytes = [0u64; WHY];
    // The table's lock first and throughout: a texture in the index while
    // it is held is alive (`Drop for Resource` takes it out under it).
    let all = super::textures();
    let from = FROM.load(Relaxed) as usize;
    let (slice, next, _) = window(&live(), from, PART);
    FROM.store(next as u64, Relaxed);
    let locked = began.elapsed();
    why[Why::Looked as usize] += slice.len() as u64;
    let mut by_age = Vec::with_capacity(slice.len());
    // (The copies kept at the look, by why: their bytes read after it,
    // [`sampled_bytes`].)
    let mut kept_at: [Vec<usize>; WHY] = std::array::from_fn(|_| Vec::new());
    for at in slice {
        // SAFETY: in the index under the table's lock (above).
        let r = unsafe { &*(at as *const Resource) };
        let used = r.host.used.load(Relaxed);
        let kept = if used == 0 {
            Why::NeverUsed
        } else if !super::fills(&r.desc) {
            Why::HostFills
        } else if !crate::host::long_ago(used, idle_ms, super::SWEEP_IDLE_FRAMES) {
            Why::NotIdle
        } else {
            by_age.push((used, at));
            continue;
        };
        why[kept as usize] += 1;
        kept_at[kept as usize].push(at);
    }
    for (sum, kept) in why_bytes.iter_mut().zip(&kept_at) {
        *sum += sampled_bytes(kept, copy_bytes);
    }
    drop(kept_at);
    let candidates = oldest_first(by_age);
    let looked = began.elapsed();
    let w = walk(
        &candidates,
        most,
        || budget.is_some_and(|b| began.elapsed() >= b),
        |at| {
            // SAFETY: as above.
            let r = unsafe { &*(at as *const Resource) };
            super::let_go_one(at, r, idle_ms).map(|host| {
                let bytes = host.bytes;
                (host, bytes)
            })
        },
        copy_bytes,
    );
    let walked = began.elapsed();
    // (What was left, by its bytes: past the sweep's time, under the lock
    // still, from a sample of at most [`SAMPLE`] copies.)
    let mut w_bytes = w.why_bytes;
    let left_why = if w.why[Why::Enough as usize] > 0 { Why::Enough } else { Why::OutOfTime };
    left_bytes(&candidates[w.stopped..], left_why, &mut w_bytes, copy_bytes);
    drop(all);
    let counted = began.elapsed();
    for (sum, n) in why.iter_mut().zip(w.why) {
        *sum += n;
    }
    for (sum, n) in why_bytes.iter_mut().zip(w_bytes) {
        *sum += n;
    }
    for (count, n) in LIVE_WHY.iter().zip(why) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in LIVE_WHY_BYTES.iter().zip(why_bytes) {
        count.fetch_add(n, Relaxed);
    }
    let us = |d: std::time::Duration| d.as_micros() as u64;
    let spans = [
        1,
        us(locked),
        us(looked.saturating_sub(locked)),
        us(walked.saturating_sub(looked)),
        us(counted.saturating_sub(walked)),
    ];
    for (count, n) in LIVE_TIME.iter().zip(spans) {
        count.fetch_add(n, Relaxed);
    }
    LIVE_BYTES.fetch_add(w.bytes, Relaxed);
    let first = w.gone.first().map(|&(at, _)| at);
    Swept { why, bytes: w.bytes, first, to_retire: w.gone.into_iter().map(|(_, host)| host).collect() }
}

/// The live sweep's line: its counts since the line before (`now`, `before`
/// as [`super::sweep_line`]), the bytes let go in that while, and the
/// textures in the index now; then every [`Why`] with its bytes
/// (`now_bytes`, `before_bytes`), and the sweeps' time (`time`, as
/// [`LIVE_TIME`], since the line before). With `clock` (the clock's sweeps,
/// `clock::on`) it says what those count: nothing left, their samples by
/// chunk, and the first chunk's time and the walk's alone.
#[allow(clippy::too_many_arguments)]
fn line(
    now: &[u64; WHY],
    before: &[u64; WHY],
    bytes: u64,
    indexed: usize,
    now_bytes: &[u64; WHY],
    before_bytes: &[u64; WHY],
    time: [u64; 5],
    clock: bool,
) -> String {
    let d = |w: Why| now[w as usize].saturating_sub(before[w as usize]);
    let mb = |w: Why| now_bytes[w as usize].saturating_sub(before_bytes[w as usize]) >> 20;
    let all = [
        (Why::LetGo, "let go"),
        (Why::ListHeld, "held by a list"),
        (Why::SlotHeld, "held by a descriptor slot"),
        (Why::NotIdle, "not idle"),
        (Why::NeverUsed, "never used"),
        (Why::HostFills, "the host renders to or writes"),
        (Why::HostWrote, "the host copied into"),
        (Why::NoCopy, "without a host copy"),
        (Why::Enough, "left once enough was let go"),
        (Why::OutOfTime, "left when the time was up"),
    ];
    // (The clock leaves nothing as left: its next sweep goes on from there.)
    let shown = |w: Why| !clock || !matches!(w, Why::Enough | Why::OutOfTime);
    let every: Vec<String> =
        all.iter().filter(|&&(w, _)| shown(w)).map(|&(w, name)| format!("{name} {} ({} MB)", d(w), mb(w))).collect();
    let [sweeps, locked, looked, walked, counted] = time;
    let ms = |us: u64| us as f64 / 1000.0 / sweeps.max(1) as f64;
    let (left, sample, times) = if clock {
        (
            "none counted (each sweep stops where the next goes on)".to_string(),
            format!(
                "never used, the host's and not idle from a sample of at most {} of each a chunk of {}",
                clock::CHUNK_SAMPLE,
                clock::CHUNK
            ),
            format!(
                "{sweeps} sweeps, each {:.2} ms until the table's lock and the first chunk were had, {:.2} ms walking (the later \
                 chunks' locks and copies with it)",
                ms(locked),
                ms(walked)
            ),
        )
    } else {
        (
            format!("{} once enough was let go, {} when the time was up", d(Why::Enough), d(Why::OutOfTime)),
            format!("never used, the host's, not idle and left from a sample of at most {SAMPLE} a sweep"),
            format!(
                "{sweeps} sweeps, each {:.2} ms until the table's lock and the window were had, {:.2} ms looking before the walk, \
                 {:.2} ms walking, {:.2} ms counting what was left",
                ms(locked),
                ms(looked),
                ms(walked),
                ms(counted)
            ),
        )
    };
    format!(
        "sweep over live copies: looked {}, let go {} ({} MB); kept: {} held by a list, {} held by a descriptor slot, {} not \
         idle, {} never used, {} the host renders to or writes, {} the host copied into, {} without a host copy; left: {left}; \
         {} textures with a host copy indexed (VICTORY_SWEEP_LIVE=1); every reason with the bytes of its copies (busy ones not \
         counted; {sample}): {}; {times}",
        d(Why::Looked),
        d(Why::LetGo),
        bytes >> 20,
        d(Why::ListHeld),
        d(Why::SlotHeld),
        d(Why::NotIdle),
        d(Why::NeverUsed),
        d(Why::HostFills),
        d(Why::HostWrote),
        d(Why::NoCopy),
        indexed,
        every.join(", "),
    )
}

/// The live sweep's line, at most every five seconds (with [`on`]).
pub(super) fn line_due() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static BEFORE: Mutex<([u64; WHY], u64, [u64; WHY], [u64; 5])> = Mutex::new(([0; WHY], 0, [0; WHY], [0; 5]));
    let now_ms = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now_ms.saturating_sub(last) < 5000
        || LAST.compare_exchange(last, now_ms, Relaxed, Relaxed).is_err()
    {
        return;
    }
    let now = LIVE_WHY.each_ref().map(|c| c.load(Relaxed));
    let bytes = LIVE_BYTES.load(Relaxed);
    let now_bytes = LIVE_WHY_BYTES.each_ref().map(|c| c.load(Relaxed));
    let time = LIVE_TIME.each_ref().map(|c| c.load(Relaxed));
    let indexed = live().len();
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let since = std::array::from_fn(|i| time[i].saturating_sub(before.3[i]));
    let mut text =
        line(&now, &before.0, bytes.saturating_sub(before.1), indexed, &now_bytes, &before.2, since, clock::on());
    // The clock's and the urgent sweeps' counts on the same line.
    static PARTS_BEFORE: Mutex<([u64; 8], [u64; super::urgent::COUNTED])> =
        Mutex::new(([0; 8], [0; super::urgent::COUNTED]));
    let mut parts_before = PARTS_BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    if clock::on() {
        let (part, counts) = clock::part_now(&parts_before.0);
        text = format!("{text}; {part}");
        parts_before.0 = counts;
    }
    if super::urgent::on() {
        let counts = super::urgent::COUNTS.each_ref().map(|c| c.load(Relaxed));
        text = format!("{text}; {}", super::urgent::part(&counts, &parts_before.1));
        parts_before.1 = counts;
    }
    tracing::info!("{text}");
    *before = (now, bytes, now_bytes, time);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_takes_its_part_and_says_where_the_next_begins() {
        let set: BTreeSet<usize> = [10, 20, 30, 40, 50].into_iter().collect();
        assert_eq!(window(&set, 0, 2), (vec![10, 20], 21, false));
        assert_eq!(window(&set, 21, 2), (vec![30, 40], 41, false));
        // The rest, short of a part: the next begins at 0.
        assert_eq!(window(&set, 41, 2), (vec![50], 0, true));
        assert_eq!(window(&set, 0, PART), (vec![10, 20, 30, 40, 50], 0, true));
        assert_eq!(window(&BTreeSet::new(), 7, 2), (vec![], 0, true));
    }

    #[test]
    fn the_oldest_come_first_by_their_time_not_their_frame() {
        // Frame in the high half, tenths of seconds in the low.
        let used = |frame: u64, tenths: u64| (frame << 32) | tenths;
        let order = oldest_first(vec![(used(1, 50), 0xa), (used(9, 10), 0xb), (used(5, 30), 0xc), (used(2, 10), 0x9)]);
        assert_eq!(order, vec![0x9, 0xb, 0xc, 0xa]);
    }

    #[test]
    fn every_refusal_is_counted_and_only_what_goes_is_let_go() {
        let w = walk(
            &[1, 2, 3, 4, 5, 6, 7],
            u64::MAX,
            || false,
            |at| match at {
                1 => Err(Why::ListHeld),
                2 => Err(Why::SlotHeld),
                3 => Err(Why::HostWrote),
                4 => Err(Why::NotIdle),
                5 => Err(Why::NoCopy),
                _ => Ok((at * 10, 1 << 20)),
            },
            |at| at as u64 * 100,
        );
        for why in [Why::ListHeld, Why::SlotHeld, Why::HostWrote, Why::NotIdle, Why::NoCopy] {
            assert_eq!(w.why[why as usize], 1, "{why:?}");
        }
        // Each kept with the bytes of its copy, those let go with theirs.
        assert_eq!(w.why_bytes[Why::ListHeld as usize], 100);
        assert_eq!(w.why_bytes[Why::NoCopy as usize], 500);
        assert_eq!(w.why_bytes[Why::LetGo as usize], 2 << 20);
        assert_eq!(w.stopped, 7);
        assert_eq!(w.why[Why::LetGo as usize], 2);
        assert_eq!(w.bytes, 2 << 20);
        assert_eq!(w.gone, vec![(6, 60), (7, 70)]);
        assert_eq!(w.why[Why::Enough as usize] + w.why[Why::OutOfTime as usize], 0);
    }

    #[test]
    fn it_stops_once_enough_is_let_go_and_counts_the_rest() {
        let mut asked = Vec::new();
        let w = walk(
            &[1, 2, 3, 4, 5],
            3 << 20,
            || false,
            |at| {
                asked.push(at);
                Ok(((), 2 << 20))
            },
            |_| 0,
        );
        assert_eq!(asked, vec![1, 2]);
        assert_eq!(w.why[Why::LetGo as usize], 2);
        assert_eq!(w.why[Why::Enough as usize], 3);
        assert_eq!(w.stopped, 2);
        // What was left, by the bytes of its copies.
        let mut bytes = [0; WHY];
        left_bytes(&[1, 2, 3, 4, 5][w.stopped..], Why::Enough, &mut bytes, |at| at as u64);
        assert_eq!(bytes[Why::Enough as usize], 3 + 4 + 5);
    }

    #[test]
    fn many_copies_are_weighed_by_a_sample() {
        // Up to the sample: every one.
        let few: Vec<usize> = (0..SAMPLE).collect();
        let mut read = 0;
        assert_eq!(sampled_bytes(&few, |_| { read += 1; 2 }), 2 * SAMPLE as u64);
        assert_eq!(read, SAMPLE);
        // 16,384 left: 256 read, scaled to all.
        let many: Vec<usize> = (0..16_384).collect();
        let mut read = 0;
        assert_eq!(sampled_bytes(&many, |_| { read += 1; 3 }), 3 * 16_384);
        assert_eq!(read, SAMPLE);
        assert_eq!(sampled_bytes(&[], |_| 1), 0);
    }

    #[test]
    fn it_asks_the_time_every_32_and_counts_what_it_left() {
        let candidates: Vec<usize> = (0..100).collect();
        let mut asks = 0;
        let w = walk(
            &candidates,
            u64::MAX,
            || {
                asks += 1;
                asks == 2
            },
            |_| Err::<((), u64), _>(Why::SlotHeld),
            |_| 1,
        );
        // Asked at the 32nd and the 64th; left from the 64th on.
        assert_eq!(asks, 2);
        assert_eq!(w.why[Why::SlotHeld as usize], 63);
        assert_eq!(w.why[Why::OutOfTime as usize], 37);
        assert_eq!((w.stopped, w.why_bytes[Why::SlotHeld as usize]), (63, 63));
    }

    #[test]
    fn the_line_says_what_it_looked_at_and_let_go() {
        let mut now = [0u64; WHY];
        let mut before = [0u64; WHY];
        now[Why::Looked as usize] = 1200;
        before[Why::Looked as usize] = 200;
        now[Why::LetGo as usize] = 40;
        now[Why::SlotHeld as usize] = 7;
        now[Why::OutOfTime as usize] = 3;
        let mut now_bytes = [0u64; WHY];
        now_bytes[Why::SlotHeld as usize] = 70 << 20;
        now_bytes[Why::OutOfTime as usize] = 3000 << 20;
        let s = line(&now, &before, 96 << 20, 15_000, &now_bytes, &[0; WHY], [2, 3000, 1000, 400, 200], false);
        assert!(s.starts_with("sweep over live copies: looked 1000, let go 40 (96 MB); "), "{s}");
        assert!(s.contains("left: 0 once enough was let go, 3 when the time was up; 15000"), "{s}");
        assert!(s.contains("not idle and left from a sample of at most 256 a sweep): "), "{s}");
        assert!(s.contains("7 held by a descriptor slot"), "{s}");
        assert!(s.contains("3 when the time was up"), "{s}");
        assert!(s.contains("15000 textures with a host copy indexed"), "{s}");
        assert!(s.contains("held by a descriptor slot 7 (70 MB)"), "{s}");
        assert!(s.contains("left when the time was up 3 (3000 MB)"), "{s}");
        assert!(s.contains("never used 0 (0 MB)"), "{s}");
        assert!(s.contains("2 sweeps, each 1.50 ms until the table's lock and the window were had, 0.50 ms looking"), "{s}");
        assert!(s.contains("0.20 ms walking, 0.10 ms counting what was left"), "{s}");
        // The clock's: nothing left, samples by chunk, two times.
        let s = line(&now, &before, 96 << 20, 15_000, &now_bytes, &[0; WHY], [2, 3000, 0, 400, 0], true);
        assert!(s.contains("left: none counted (each sweep stops where the next goes on); 15000"), "{s}");
        assert!(s.contains("the host's and not idle from a sample of at most 16 of each a chunk of 256): "), "{s}");
        assert!(!s.contains("left when the time was up"), "{s}");
        assert!(
            s.ends_with(
                "2 sweeps, each 1.50 ms until the table's lock and the first chunk were had, 0.20 ms walking (the later \
                 chunks' locks and copies with it)"
            ),
            "{s}"
        );
    }
}
