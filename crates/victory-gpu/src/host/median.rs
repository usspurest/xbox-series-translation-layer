//! `VICTORY_BUDGET_MEDIAN_S=<seconds>` (unset or 0: off): the budget of the
//! card's memory that [`super::Host::video_memory`] gives every rule that
//! weighs it (the texture keep line, `VICTORY_SMALL_HARD_STOP`, the block
//! room, the 97 % rule, their 100 ms caches) is the median of the budgets
//! seen over the last that many seconds, not the one the system says now.
//!
//! The system's figure swings by some 300 MB within a second while nothing
//! is reserved or made, and every rule read it as it stood: a rule could
//! say room and no room on alternate looks. The budget is sampled where it
//! is already asked for ([`steady`]), at most [`SLOTS`] samples over the
//! window and none within [`LEAST_GAP_MS`] of the last; the median is
//! worked out only when a sample is taken. A real drop is honoured at once:
//! while the budget now lies more than `VICTORY_BUDGET_MEDIAN_DROP_MB`
//! (default 512) under the median, the rules weigh the budget now. A budget
//! now above the median is not taken until the median comes to it.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

/// The samples kept.
const SLOTS: usize = 256;
/// The least time between two samples (ms).
const LEAST_GAP_MS: u64 = 50;

/// `VICTORY_BUDGET_MEDIAN_S`: the window in seconds; 0: off.
fn seconds() -> u64 {
    static S: OnceLock<u64> = OnceLock::new();
    *S.get_or_init(|| {
        let s = std::env::var("VICTORY_BUDGET_MEDIAN_S").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        if s > 0 {
            tracing::info!(
                "VICTORY_BUDGET_MEDIAN_S={s}: the rules weigh the median of the card's budget over the last {s} s \
                 (a sample every {} ms at most), or the budget now while it lies more than {} MB under the median \
                 (VICTORY_BUDGET_MEDIAN_DROP_MB)",
                gap_ms(s),
                drop_mb()
            );
        }
        s
    })
}

/// `VICTORY_BUDGET_MEDIAN_DROP_MB` (default 512).
fn drop_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_BUDGET_MEDIAN_DROP_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512)
    })
}

/// The time between two samples for a window of `s` seconds: the window
/// fits in the ring.
fn gap_ms(s: u64) -> u64 {
    s.saturating_mul(1000).div_ceil(SLOTS as u64).max(LEAST_GAP_MS)
}

/// When the next sample is due (`crate::host::coarse_ms`).
static DUE_MS: AtomicU64 = AtomicU64::new(0);
/// The median at the last sample; 0: none yet.
static MEDIAN: AtomicU64 = AtomicU64::new(0);
/// The budget at the last look.
static NOW: AtomicU64 = AtomicU64::new(0);
/// Samples taken, and of them those where the budget now was weighed for a
/// drop past the median.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The samples: when (ms) and the budget, oldest overwritten first.
struct Ring {
    at: [u64; SLOTS],
    budget: [u64; SLOTS],
    next: usize,
    len: usize,
}

impl Ring {
    const fn new() -> Self {
        Self { at: [0; SLOTS], budget: [0; SLOTS], next: 0, len: 0 }
    }

    fn push(&mut self, at: u64, budget: u64) {
        self.at[self.next] = at;
        self.budget[self.next] = budget;
        self.next = (self.next + 1) % SLOTS;
        self.len = (self.len + 1).min(SLOTS);
    }

    /// The median (the lower of the two middle ones) of the samples taken
    /// at `since` or later; 0: none.
    fn median(&self, since: u64) -> u64 {
        let mut all = [0u64; SLOTS];
        let mut n = 0;
        for i in 0..self.len {
            if self.at[i] >= since {
                all[n] = self.budget[i];
                n += 1;
            }
        }
        if n == 0 {
            return 0;
        }
        let mid = (n - 1) / 2;
        *all[..n].select_nth_unstable(mid).1
    }
}

static RING: Mutex<Ring> = Mutex::new(Ring::new());

/// What the rules weigh of a median `median` (0: none) and a budget now
/// `now`: the median, unless the budget now lies more than `drop` under it.
fn pick(median: u64, now: u64, drop: u64) -> u64 {
    if median == 0 || now.saturating_add(drop) < median { now } else { median }
}

/// The budget the rules weigh for the budget `now` the system gives (as is
/// with the switch off).
pub(crate) fn steady(now: u64) -> u64 {
    let s = seconds();
    if s == 0 {
        return now;
    }
    NOW.store(now, Relaxed);
    let at = super::coarse_ms();
    let due = DUE_MS.load(Relaxed);
    if at >= due && DUE_MS.compare_exchange(due, at + gap_ms(s), Relaxed, Relaxed).is_ok() {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        ring.push(at, now);
        let median = ring.median(at.saturating_sub(s.saturating_mul(1000)));
        drop(ring);
        MEDIAN.store(median, Relaxed);
        COUNTS[0].fetch_add(1, Relaxed);
        if pick(median, now, drop_mb() << 20) == now && median != now {
            COUNTS[1].fetch_add(1, Relaxed);
        }
    }
    pick(MEDIAN.load(Relaxed), now, drop_mb() << 20)
}

/// For the log lines that print the budget: the median and the budget now
/// side by side, and which the rules weigh; empty with the switch off.
pub(crate) fn said() -> String {
    let s = seconds();
    if s == 0 {
        return String::new();
    }
    let [median, now] = [MEDIAN.load(Relaxed), NOW.load(Relaxed)];
    let weighed = pick(median, now, drop_mb() << 20);
    format!(
        " (VICTORY_BUDGET_MEDIAN_S={s}: median {} MB, now {} MB, weighed {}; {} samples, {} with a drop past {} MB \
         weighed as now)",
        median >> 20,
        now >> 20,
        if weighed == median { "the median" } else { "now, a drop" },
        COUNTS[0].load(Relaxed),
        COUNTS[1].load(Relaxed),
        drop_mb()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn the_median_holds_through_a_swing_and_a_drop_past_the_line_is_honoured() {
        let median = 10_000 * MB;
        assert_eq!(pick(median, 10_300 * MB, 512 * MB), median);
        assert_eq!(pick(median, 9_700 * MB, 512 * MB), median);
        assert_eq!(pick(median, 9_488 * MB, 512 * MB), median);
        assert_eq!(pick(median, 9_487 * MB, 512 * MB), 9_487 * MB);
        assert_eq!(pick(0, 9_000 * MB, 512 * MB), 9_000 * MB);
    }

    #[test]
    fn the_ring_weighs_only_the_window_and_keeps_its_last_slots() {
        let mut ring = Ring::new();
        assert_eq!(ring.median(0), 0);
        for (i, b) in [100, 300, 200, 900, 50].into_iter().enumerate() {
            ring.push(i as u64 * 10, b);
        }
        assert_eq!(ring.median(0), 200);
        assert_eq!(ring.median(20), 200);
        assert_eq!(ring.median(30), 50);
        assert_eq!(ring.median(40), 50);
        assert_eq!(ring.median(41), 0);
        let mut ring = Ring::new();
        for i in 0..(SLOTS as u64 + 10) {
            ring.push(i, i);
        }
        assert_eq!(ring.len, SLOTS);
        assert_eq!(ring.median(0), 10 + (SLOTS as u64 - 1) / 2);
    }

    #[test]
    fn the_window_fits_in_the_ring() {
        assert_eq!(gap_ms(60), 235);
        assert_eq!(gap_ms(1), LEAST_GAP_MS);
        assert!(gap_ms(60) * SLOTS as u64 >= 60_000);
    }
}
