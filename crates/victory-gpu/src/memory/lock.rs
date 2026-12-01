//! Counters of the lock of title memory by address in [`super::ready`],
//! always on (a log line, no change of what is done): per frame the time the
//! recording threads waited for `MEMORY` and held it there, summed over the
//! threads, the longest single wait, the calls by use and those of them that
//! found nothing to do (every page named already there and looked at this
//! frame, nothing brought up, nothing written: what a path past the lock
//! would skip), and how many threads waited over a millisecond in a frame.
//! The line goes beside the memory line ([`line`]).
//!
//! `VICTORY_LOCK_SAMPLE=N` (read once; default 1: every call): one call in N
//! of each thread (its own count) is timed, and its times count N times. The
//! calls are counted at every call, under the lock, in [`super::Stats`]; the
//! look at whether a call found nothing to do (a snapshot of what `Memory`
//! holds at entry and at exit, inside the lock) is taken on timed calls only,
//! and counts N times. `VICTORY_LOCK_SAMPLE=0`: none of it (no timing, no
//! snapshot, no line): the lock is taken as before the counters.
//!
//! Threads that waited over a millisecond in a frame are told by the waits
//! timed, not scaled: with N over 1 a lower bound (a thread whose timed calls
//! alone waited that long), not one sampled wait times N.
//!
//! A timed call: an `Instant` before the lock is tried, one after it is taken
//! when it had to wait (inside the lock), one after it is let go (outside
//! it). The sums stay with the thread and go to the shared counters once a
//! frame, when the thread's first timed call of the next frame lets go.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::Instant;

/// `VICTORY_LOCK_SAMPLE`: one call in so many is timed (0: none, the
/// counters off).
pub(super) fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_LOCK_SAMPLE").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1))
}

/// Since the last line: nanoseconds waited and held (scaled by
/// [`every`]), calls timed, of them those that waited, the longest single
/// wait in nanoseconds (as timed), threads' frames with over [`LONG`]
/// waited, the most threads that did in one frame.
static SUMS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The frame (above the low 8 bits) and how many threads waited over
/// [`LONG`] in it.
static THIS_FRAME: AtomicU64 = AtomicU64::new(0);

/// A thread that waited longer than this in a frame is counted (ns).
const LONG: u64 = 1_000_000;

/// A thread's own: its count towards the next timed call, and its frame's
/// sums ([`SUMS`]).
#[derive(Clone, Copy)]
struct Mine {
    tick: u64,
    frame: u64,
    wait: u64,
    /// `wait` as timed, not scaled by [`every`].
    raw: u64,
    hold: u64,
    timed: u64,
    waited: u64,
    longest: u64,
}

const NONE: Mine = Mine { tick: 0, frame: u64::MAX, wait: 0, raw: 0, hold: 0, timed: 0, waited: 0, longest: 0 };

thread_local! {
    static MINE: Cell<Mine> = const { Cell::new(NONE) };
}

/// A call's timing, taken with the lock; it counts when dropped, after the
/// guard (declare it first: `let (probe, guard) = take(..)`).
pub(super) struct Probe {
    /// When the lock was taken (or tried, when it was free at once); none if
    /// this call is not timed.
    from: Option<Instant>,
    /// Nanoseconds it waited (0: not at all).
    waited: u64,
}

impl Probe {
    /// Whether this call is timed (and so looked at for nothing to do).
    pub(super) fn timed(&self) -> bool {
        self.from.is_some()
    }
}

/// Takes `mutex` (as `lock`, a poisoned one too), timing one call in
/// [`every`] (none with 0).
pub(super) fn take<T>(mutex: &Mutex<T>) -> (Probe, MutexGuard<'_, T>) {
    if !timed_now(every()) {
        return (Probe { from: None, waited: 0 }, mutex.lock().unwrap_or_else(|e| e.into_inner()));
    }
    let from = Instant::now();
    match mutex.try_lock() {
        Ok(guard) => (Probe { from: Some(from), waited: 0 }, guard),
        Err(TryLockError::Poisoned(e)) => (Probe { from: Some(from), waited: 0 }, e.into_inner()),
        Err(TryLockError::WouldBlock) => {
            let guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            let waited = (now - from).as_nanos() as u64;
            (Probe { from: Some(now), waited: waited.max(1) }, guard)
        }
    }
}

/// Whether this call of the thread is timed: every one with 1, none with 0,
/// else one in `every` by the thread's own count. (It was `every == 1 ||
/// every > 1 || ..`: every call timed whatever N, and with N over 1 its times
/// counted N times, so the sums came out N times too high; 0 timed every call
/// too, without a line.)
fn timed_now(every: u64) -> bool {
    match every {
        0 => false,
        1 => true,
        _ => MINE.with(|m| {
            let mut mine = m.get();
            mine.tick += 1;
            let hit = mine.tick >= every;
            if hit {
                mine.tick = 0;
            }
            m.set(mine);
            hit
        }),
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        let Some(from) = self.from else { return };
        let hold = from.elapsed().as_nanos() as u64;
        let every = every();
        let frame = crate::frame::current();
        MINE.with(|m| {
            let mut mine = m.get();
            if mine.frame != frame {
                flush(&mine);
                mine = Mine { tick: mine.tick, frame, ..NONE };
            }
            mine.wait += self.waited * every;
            mine.raw += self.waited;
            mine.hold += hold * every;
            mine.timed += 1;
            mine.waited += u64::from(self.waited > 0);
            mine.longest = mine.longest.max(self.waited);
            m.set(mine);
        });
    }
}

/// Whether a thread waited over [`LONG`] in its frame, by its timed waits
/// alone (sampled: one wait times the sampling would mark a whole frame).
fn waited_long(mine: &Mine) -> bool {
    mine.raw > LONG
}

/// A thread's sums of a frame go to the shared ones.
fn flush(mine: &Mine) {
    if mine.timed == 0 || mine.frame == u64::MAX {
        return;
    }
    let r = Ordering::Relaxed;
    SUMS[0].fetch_add(mine.wait, r);
    SUMS[1].fetch_add(mine.hold, r);
    SUMS[2].fetch_add(mine.timed, r);
    SUMS[3].fetch_add(mine.waited, r);
    SUMS[4].fetch_max(mine.longest, r);
    if !waited_long(mine) {
        return;
    }
    SUMS[5].fetch_add(1, r);
    let f = mine.frame;
    // (A thread that comes late with an older frame counts in the sum alone.)
    let now = THIS_FRAME.fetch_update(r, r, |x| match (x >> 8).cmp(&f) {
        std::cmp::Ordering::Less => Some(f << 8 | 1),
        std::cmp::Ordering::Equal => Some(x + u64::from(x & 0xFF < 0xFF)),
        std::cmp::Ordering::Greater => None,
    });
    if let Ok(was) = now {
        let count = if was >> 8 == f { ((was & 0xFF) + 1).min(0xFF) } else { 1 };
        SUMS[6].fetch_max(count, r);
    }
}

/// What a call that does nothing leaves as it found it: the counts of what
/// [`super::Memory`] holds, its events since the last line, and the arenas'
/// refreshes put into lists (`VICTORY_ARENA_DIRTY=1`).
pub(super) fn state(m: &super::Memory) -> [u64; 12] {
    let s = &m.stats;
    let events = s.faults
        + s.unknown
        + s.back
        + s.looked
        + s.changed
        + s.packed
        + s.packed_bytes
        + s.gone
        + s.made
        + s.left.iter().sum::<u64>()
        + s.low
        + s.builders
        + s.given
        + s.again
        + s.dead
        + s.adopted;
    [
        m.pages.len() as u64,
        m.free.len() as u64,
        m.copies.len() as u64,
        m.arenas.len() as u64,
        m.open.len() as u64,
        m.refused.len() as u64,
        m.packed.len() as u64,
        m.windows as u64,
        m.arena_writes,
        m.holdings,
        events,
        super::ARENAS[0].load(Ordering::Relaxed) + super::ARENAS[2].load(Ordering::Relaxed),
    ]
}

/// The line, with the memory line: `uses` and `idle` are its calls that read
/// and that build, and those of them with nothing to do, over `frames`.
pub(super) fn line(frames: f64, uses: [u64; 2], idle: [u64; 2]) {
    if every() == 0 {
        return;
    }
    let n = SUMS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let calls = (uses[0] + uses[1]).max(1) as f64;
    tracing::info!(
        "title memory by address, its lock in memory::ready (VICTORY_LOCK_SAMPLE={}: one call in {} of each thread timed): \
         per frame {:.0} calls that read ({:.0} with nothing to do), {:.0} that build ({:.0} with nothing to do), \
         {:.1} % of all with nothing to do; per frame {:.2} ms waiting and {:.2} ms holding, summed over the threads; \
         {} calls timed since the last line, {} of them waited, the longest single wait {:.2} ms; \
         per frame {:.2} threads waited over 1 ms (by their timed calls), at most {} in one frame",
        every(),
        every(),
        uses[0] as f64 / frames,
        idle[0] as f64 / frames,
        uses[1] as f64 / frames,
        idle[1] as f64 / frames,
        100.0 * (idle[0] + idle[1]) as f64 / calls,
        n[0] as f64 / 1e6 / frames,
        n[1] as f64 / 1e6 / frames,
        n[2],
        n[3],
        n[4] as f64 / 1e6,
        n[5] as f64 / frames,
        n[6]
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_that_waited_long_in_a_frame_is_counted() {
        let before = SUMS[5].load(Ordering::Relaxed);
        // (A frame far past any another test's.)
        let frame = 1 << 40;
        flush(&Mine { frame, timed: 2, waited: 1, wait: 2 * LONG, raw: 2 * LONG, longest: LONG, ..NONE });
        flush(&Mine { frame, timed: 1, waited: 1, wait: 3 * LONG, raw: 3 * LONG, longest: LONG, ..NONE });
        assert!(SUMS[5].load(Ordering::Relaxed) >= before + 2);
        assert!(SUMS[6].load(Ordering::Relaxed) >= 2);
        assert_eq!(THIS_FRAME.load(Ordering::Relaxed) >> 8, frame);
    }

    /// Sampled, one short wait scaled past the mark does not count; waits
    /// timed past it do.
    #[test]
    fn a_long_wait_is_told_by_the_waits_timed() {
        assert!(!waited_long(&Mine { timed: 1, wait: 100 * (LONG / 90), raw: LONG / 90, ..NONE }));
        assert!(waited_long(&Mine { timed: 3, wait: 300 * (LONG / 2), raw: 3 * (LONG / 2), ..NONE }));
    }

    /// One call in N is timed (on a thread of its own: the count is the
    /// thread's), every one with 1, none with 0.
    #[test]
    fn one_call_in_n_is_timed() {
        std::thread::spawn(|| {
            assert_eq!((0..12).filter(|_| timed_now(4)).count(), 3);
            assert_eq!((0..12).filter(|_| timed_now(1)).count(), 12);
            assert_eq!((0..12).filter(|_| timed_now(0)).count(), 0);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_poisoned_lock_is_taken_as_ever() {
        let mutex = std::sync::Arc::new(Mutex::new(5));
        let other = mutex.clone();
        let _ = std::thread::spawn(move || {
            let _guard = other.lock().unwrap();
            panic!("poisons the lock");
        })
        .join();
        let (_probe, guard) = take(&mutex);
        assert_eq!(*guard, 5);
    }

    /// What a timed call costs over a plain one, on one thread with the lock
    /// free (run by hand: `cargo test -p victory-gpu --release -- --ignored
    /// what_a_timed_call_costs --nocapture`).
    #[test]
    #[ignore]
    fn what_a_timed_call_costs() {
        let mutex = Mutex::new(0u64);
        const N: u32 = 2_000_000;
        for _ in 0..3 {
            let started = Instant::now();
            for _ in 0..N {
                let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
                *guard = std::hint::black_box(*guard + 1);
            }
            let plain = started.elapsed().as_nanos() as f64 / f64::from(N);
            let started = Instant::now();
            for _ in 0..N {
                let (_probe, mut guard) = take(&mutex);
                *guard = std::hint::black_box(*guard + 1);
            }
            let timed = started.elapsed().as_nanos() as f64 / f64::from(N);
            let started = Instant::now();
            for _ in 0..N {
                std::hint::black_box(Instant::now());
            }
            let now = started.elapsed().as_nanos() as f64 / f64::from(N);
            println!("plain {plain:.1} ns, timed {timed:.1} ns a call; Instant::now {now:.1} ns");
        }
    }
}
