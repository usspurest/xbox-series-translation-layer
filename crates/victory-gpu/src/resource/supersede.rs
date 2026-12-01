//! `VICTORY_SUPERSEDE=1` (off by default): when the title places a texture
//! at an address where placed textures of other descriptions already have
//! host copies ([`super::PLACED_TEXTURES`] is keyed by address and
//! description and keeps each for the run), the older ones are marked, and
//! the next texture sweep (`super::let_go_idle`) asks to let their copies go
//! first, by the sweep's own rules ([`super::let_go_one`]): a texture the
//! title fills that the host never copied into, held by no list and shown
//! by no descriptor slot, not asked for within the idle time. Only the idle
//! time is shorter: [`idle_ms`] (`VICTORY_SUPERSEDE_IDLE_MS`, default and
//! least 1000, the sweep's own under pressure) and the sweep's frames,
//! where the sweep waits up to ten minutes while the card is under its line.
//!
//! In a firefight drive 103,237 host copies lay over 46,229 distinct starts
//! (`VICTORY_DUP_RANGES=1`): 57,008 past the first of a start, 3.6 GB. A
//! new texture over the memory of an older one need not mean the older is
//! dead (two views of one memory in two formats are both alive), so nothing
//! is let go that the sweep would keep but for its idle time: a copy still
//! used is kept and asked again at the next sweep; one let go is made again
//! from title memory on its next use, as any the sweep let go. A texture is
//! marked once, when another description first takes its address (the
//! table keeps its key after that: no mark again on later uses).
//!
//! A mark goes when the copy is let go, when there is no copy any more, for
//! a texture the sweep never lets go (the host renders to it, writes it or
//! copied into it), and after [`MARK_MS`] still refused (used, held by a
//! list or a slot): given up. At most [`PART`] marks are asked per sweep,
//! within the sweep's time; what is let go counts toward the sweep's bytes.

use super::{HostTexture, Resource, Why, fills};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_SUPERSEDE=1`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SUPERSEDE");
        if on {
            tracing::info!(
                "VICTORY_SUPERSEDE=1: host copies of placed textures another description took the address of are asked to go \
                 first at the next texture sweep, idle {} ms and the sweep's frames, by the sweep's rules",
                idle_ms()
            );
        }
        on
    })
}

/// The idle time a marked texture's copy must have
/// (`VICTORY_SUPERSEDE_IDLE_MS`, default 1000; less is taken as 1000, the
/// sweep's own with the card at 85 % and past, `crate::host::vram_idle_ms`).
fn idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_SUPERSEDE_IDLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(LEAST_MS)
            .max(LEAST_MS)
    })
}

const LEAST_MS: u64 = 1000;

/// How long a mark stays while its copy is refused (used, held by a list or
/// a slot): given up after.
const MARK_MS: u64 = 60_000;

/// The most marks one sweep asks.
const PART: usize = 4096;

/// Marked textures (their resource) and when they were marked
/// (`crate::host::now_ms`). Taken under [`super::PLACED_TEXTURES`]' lock
/// ([`mark`]) and alone (the sweep): never held while taking another.
static MARKED: Mutex<std::collections::BTreeMap<usize, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// Where the next sweep's asks begin among the marks.
static FROM: AtomicU64 = AtomicU64::new(0);

/// Since the start, by [`Count`]'s number.
static COUNTS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

/// What [`COUNTS`] counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Count {
    /// Textures marked.
    Marked,
    /// Copies let go, and their bytes.
    LetGo,
    Bytes,
    /// Asked and kept, the mark kept: used within the idle time, held by a
    /// list, shown by a descriptor slot, never used since made.
    NotIdle,
    ListHeld,
    SlotHeld,
    NeverUsed,
    /// The mark dropped: the host renders to it or writes it, copied into
    /// it, it has no copy any more, it left the table, given up.
    HostFills,
    HostWrote,
    NoCopy,
    Gone,
    GivenUp,
    /// Not asked: the sweep's time was up.
    OutOfTime,
}

const COUNT: usize = Count::OutOfTime as usize + 1;

/// What becomes of a mark the sweep refused for `why`: what it is counted
/// as, and whether the mark is kept.
fn fate(why: Why) -> (Count, bool) {
    match why {
        Why::NotIdle => (Count::NotIdle, true),
        Why::ListHeld => (Count::ListHeld, true),
        Why::SlotHeld => (Count::SlotHeld, true),
        Why::NeverUsed => (Count::NeverUsed, true),
        Why::HostFills => (Count::HostFills, false),
        Why::HostWrote => (Count::HostWrote, false),
        // No copy (and what `let_go_one` never says).
        _ => (Count::NoCopy, false),
    }
}

/// Marks `older`, the placed textures at the address the title just placed
/// one of another description at (under [`super::PLACED_TEXTURES`]' lock,
/// which keeps them alive): those of textures the title fills with a host
/// copy now (or its lock held: perhaps). Without waiting for any lock but
/// [`MARKED`]'s.
pub(super) fn mark(older: impl Iterator<Item = usize>) {
    let now = crate::host::now_ms();
    let mut marked = None;
    for at in older {
        // SAFETY: in the placed table, under its lock: kept for the run.
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) || r.host.made.try_lock().is_ok_and(|made| made.is_none()) {
            continue;
        }
        let marked = marked.get_or_insert_with(|| MARKED.lock().unwrap_or_else(|e| e.into_inner()));
        if marked.insert(at, now).is_none() {
            COUNTS[Count::Marked as usize].fetch_add(1, Relaxed);
        }
    }
}

/// What the marks' part of one sweep let go: how many, their bytes, the
/// first, and the copies to retire.
pub(super) struct Went {
    pub(super) went: u64,
    pub(super) bytes: u64,
    pub(super) first: Option<usize>,
    pub(super) to_retire: Vec<std::sync::Arc<HostTexture>>,
}

/// The marks' part of the sweep, before the rest of it: at most [`PART`]
/// marks from where the last one stopped, each let go by the sweep's rules
/// with [`idle_ms`] (the sweep's own if shorter) while `budget` from `began`
/// lasts. Nothing without [`on`].
pub(super) fn sweep(sweep_idle_ms: u64, budget: Option<std::time::Duration>, began: std::time::Instant) -> Went {
    let mut w = Went { went: 0, bytes: 0, first: None, to_retire: Vec::new() };
    if !on() {
        return w;
    }
    let batch: Vec<(usize, u64)> = {
        let marked = MARKED.lock().unwrap_or_else(|e| e.into_inner());
        if marked.is_empty() {
            return w;
        }
        let from = FROM.load(Relaxed) as usize;
        let mut batch: Vec<(usize, u64)> = marked.range(from..).take(PART).map(|(&at, &since)| (at, since)).collect();
        if batch.len() < PART {
            let more = PART - batch.len();
            batch.extend(marked.range(..from).take(more).map(|(&at, &since)| (at, since)));
        }
        batch
    };
    let idle = idle_ms().min(sweep_idle_ms.max(LEAST_MS));
    let now = crate::host::now_ms();
    let mut c = [0u64; COUNT];
    let mut drop_marks = Vec::new();
    let mut next = None;
    {
        // The table's lock throughout: a texture in it is alive.
        let all = super::textures();
        for (i, &(at, since)) in batch.iter().enumerate() {
            if i & 31 == 31 && budget.is_some_and(|b| began.elapsed() >= b) {
                c[Count::OutOfTime as usize] += (batch.len() - i) as u64;
                next = Some(at);
                break;
            }
            if !all.contains(&at) {
                c[Count::Gone as usize] += 1;
                drop_marks.push(at);
                continue;
            }
            // SAFETY: in the table, whose lock is held.
            let r = unsafe { &*(at as *const Resource) };
            match super::let_go_one(at, r, idle) {
                Ok(host) => {
                    c[Count::LetGo as usize] += 1;
                    c[Count::Bytes as usize] += host.bytes;
                    w.went += 1;
                    w.bytes += host.bytes;
                    w.first.get_or_insert(at);
                    w.to_retire.push(host);
                    drop_marks.push(at);
                }
                Err(why) => {
                    let (count, kept) = fate(why);
                    if kept && now.saturating_sub(since) >= MARK_MS {
                        c[Count::GivenUp as usize] += 1;
                        drop_marks.push(at);
                    } else {
                        c[count as usize] += 1;
                        if !kept {
                            drop_marks.push(at);
                        }
                    }
                }
            }
        }
    }
    let last = batch.last().map_or(0, |&(at, _)| at);
    FROM.store(next.unwrap_or(last.saturating_add(1)) as u64, Relaxed);
    if !drop_marks.is_empty() {
        let mut marked = MARKED.lock().unwrap_or_else(|e| e.into_inner());
        for at in drop_marks {
            marked.remove(&at);
        }
    }
    for (count, n) in COUNTS.iter().zip(c) {
        count.fetch_add(n, Relaxed);
    }
    w
}

/// For the sweep's line: the marks' counts since the line before, and the
/// marks waiting now; empty without [`on`].
pub(crate) fn said() -> String {
    if !on() {
        return String::new();
    }
    static BEFORE: Mutex<[u64; COUNT]> = Mutex::new([0; COUNT]);
    let now = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let waiting = MARKED.lock().unwrap_or_else(|e| e.into_inner()).len();
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let s = line_of(&now, &before, waiting);
    *before = now;
    s
}

fn line_of(now: &[u64; COUNT], before: &[u64; COUNT], waiting: usize) -> String {
    let d = |c: Count| now[c as usize].saturating_sub(before[c as usize]);
    format!(
        "; superseded placed textures (VICTORY_SUPERSEDE=1): {} marked, {} let go ({} MB); kept marked: {} not idle, {} held \
         by a list, {} held by a descriptor slot, {} never used; marks dropped: {} the host renders to or writes, {} the host \
         copied into, {} without a host copy, {} gone from the table, {} given up after {} s; {} not asked (time up); {waiting} \
         marks waiting",
        d(Count::Marked),
        d(Count::LetGo),
        d(Count::Bytes) >> 20,
        d(Count::NotIdle),
        d(Count::ListHeld),
        d(Count::SlotHeld),
        d(Count::NeverUsed),
        d(Count::HostFills),
        d(Count::HostWrote),
        d(Count::NoCopy),
        d(Count::Gone),
        d(Count::GivenUp),
        MARK_MS / 1000,
        d(Count::OutOfTime),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusals_keep_or_drop_the_mark() {
        for why in [Why::NotIdle, Why::ListHeld, Why::SlotHeld, Why::NeverUsed] {
            assert!(fate(why).1, "{why:?}");
        }
        assert_eq!(fate(Why::HostFills), (Count::HostFills, false));
        assert_eq!(fate(Why::HostWrote), (Count::HostWrote, false));
        assert_eq!(fate(Why::NoCopy), (Count::NoCopy, false));
    }

    #[test]
    fn the_line_says_marked_let_go_and_kept() {
        let mut now = [0u64; COUNT];
        let mut before = [0u64; COUNT];
        now[Count::Marked as usize] = 120;
        before[Count::Marked as usize] = 20;
        now[Count::LetGo as usize] = 40;
        now[Count::Bytes as usize] = 300 << 20;
        now[Count::SlotHeld as usize] = 7;
        now[Count::GivenUp as usize] = 3;
        let s = line_of(&now, &before, 55);
        assert!(s.contains("100 marked, 40 let go (300 MB)"), "{s}");
        assert!(s.contains("7 held by a descriptor slot"), "{s}");
        assert!(s.contains("3 given up after 60 s"), "{s}");
        assert!(s.ends_with("55 marks waiting"), "{s}");
    }
}
