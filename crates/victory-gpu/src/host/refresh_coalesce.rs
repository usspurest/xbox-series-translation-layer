//! `VICTORY_REFRESH_COALESCE=1` (off by default): a buffer refresh asked
//! ([`super::HostList::defer_refresh`]) right after one of the same host copy
//! whose range it touches or overlaps widens that step instead of being a step
//! of its own, so the passes over the lists' steps at submission (what to ask
//! the write watch, the bytes under flights' writes, the front span, the
//! batch's adds, the fill gate) walk fewer of them.
//!
//! Ported from another project / ("REFRESH_COALESCE (off): a
//! buffer refresh touching or overlapping the previous one of the same copy
//! widens it instead of adding a step", another project, GPL-3.0; idea from
//! gleaf-6). Not set by any other switch.
//!
//! Why no refresh that is needed is left out:
//! - Only the list's last step is widened, and only when it is a refresh of
//!   the same copy (`Arc::ptr_eq`): no `Copy`, `Fill`, `Run`, `Host`,
//!   `GpuWrite`, `Texture` or `Placed` step stands between the two, so every
//!   pass that orders refreshes against those steps sees the two at the same
//!   place either way.
//! - Only ranges that touch or overlap are joined, so the widened range is
//!   exactly the bytes of the two, no more and no fewer; every pass over the
//!   steps takes a refresh by its bytes (unions per copy, overlap tests), and
//!   gives the same answer for one step of A and B as for the two.
//! - Refreshes are done at submission, not here, so the two read the same
//!   title bytes either way.
//! - The list's `refreshed` set keeps the exact ranges asked, so a repeat is
//!   left out exactly as before, and a title copy still empties it.
//! - The vector of steps is never shortened, so the place where refreshes
//!   still to come are put (`HostList::take_coming`) stays right; a range
//!   widened into the step just before them moves among refreshes only,
//!   whose order does not matter.
//! - Where a refresh is skipped for lying inside a range already brought up
//!   to date (`Batch::add`'s `ahead`, `last_ahead`, `VICTORY_REFRESH_ONCE`),
//!   the joined range is inside only if both were: at worst it is done whole
//!   when one of the two would have been skipped, more copying, never less.
//!
//! What it does shows in its own line, after the frame line's "preparing per
//! frame, the submitting thread" (whose "in the lists' steps", "finding what
//! to ask" and "putting the title's bytes under flights' writes" milliseconds
//! are the ones it shortens): steps pushed, widened, and how many would have
//! been widened, counted with the switch off as well.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Step;

/// `VICTORY_REFRESH_COALESCE=1`, read once.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_COALESCE").is_some_and(|v| v == "1"))
}

/// Since the last line: refresh steps pushed, widened, and the ones that
/// could have been (with the switch on or off).
static COUNTS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
const PUSHED: usize = 0;
const WIDENED: usize = 1;
const COULD: usize = 2;

thread_local! {
    /// This thread's counts not yet in [`COUNTS`]: 20,000 refreshes a frame
    /// are asked from several recording threads, which should not meet on
    /// one cache line for each.
    static LOCAL: Cell<(u32, [u32; 3])> = const { Cell::new((0, [0; 3])) };
}

fn count(what: usize) {
    LOCAL.with(|c| {
        let (mut n, mut each) = c.get();
        each[what] += 1;
        n += 1;
        if n < 256 {
            c.set((n, each));
            return;
        }
        for (total, &k) in COUNTS.iter().zip(&each) {
            total.fetch_add(u64::from(k), Ordering::Relaxed);
        }
        c.set((0, [0; 3]));
    });
}

/// The range (address, bytes) covering `last` and `new` if they touch or
/// overlap.
fn coalesced(last: (usize, usize), new: (usize, usize)) -> Option<(usize, usize)> {
    let (last_end, new_end) = (last.0 + last.1, new.0 + new.1);
    (new.0 <= last_end && last.0 <= new_end).then(|| {
        let from = last.0.min(new.0);
        (from, last_end.max(new_end) - from)
    })
}

/// What the list's last step becomes for a new refresh of `new`: `last` is
/// that step's range if it is a refresh, and whether it is of the same copy.
fn widened(last: Option<(bool, (usize, usize))>, new: (usize, usize)) -> Option<(usize, usize)> {
    match last {
        Some((true, range)) => coalesced(range, new),
        _ => None,
    }
}

/// A new refresh of `[address, address + len)` of `shadow`'s copy among a
/// list's `copies`: the last step widened to take it (with the switch), or a
/// step of its own as before.
pub(super) fn push(copies: &mut Vec<Step>, shadow: &Arc<crate::shadow::Shadow>, address: usize, len: usize) {
    if let Some(Step::Refresh(last, at, bytes)) = copies.last_mut()
        && let Some(wide) = widened(Some((Arc::ptr_eq(last, shadow), (*at, *bytes))), (address, len))
    {
        count(COULD);
        if on() {
            (*at, *bytes) = wide;
            count(WIDENED);
            return;
        }
    }
    count(PUSHED);
    copies.push(Step::Refresh(shadow.clone(), address, len));
}

/// Its line, per frame, beside the frame line's split of the preparing.
pub(super) fn log(frames: f64) {
    let n: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "refresh steps per frame: pushed {:.0}, widened {:.0}, {:.0} could have been widened (VICTORY_REFRESH_COALESCE is {})",
        n[PUSHED],
        n[WIDENED],
        n[COULD],
        if on() { "on" } else { "off" },
    );
}

#[cfg(test)]
mod tests {
    use super::{coalesced, widened};

    #[test]
    fn refreshes_coalesce_only_when_they_touch() {
        assert_eq!(coalesced((100, 50), (150, 10)), Some((100, 60)), "right after");
        assert_eq!(coalesced((100, 50), (80, 20)), Some((80, 70)), "right before");
        assert_eq!(coalesced((100, 50), (120, 10)), Some((100, 50)), "inside");
        assert_eq!(coalesced((100, 50), (90, 100)), Some((90, 100)), "around");
        assert_eq!(coalesced((100, 50), (100, 50)), Some((100, 50)), "the same");
        assert_eq!(coalesced((100, 50), (151, 10)), None, "a gap after");
        assert_eq!(coalesced((100, 50), (0, 99)), None, "a gap before");
        assert_eq!(coalesced((100, 50), (300, 10)), None, "far apart");
    }

    #[test]
    fn a_union_has_exactly_the_bytes_of_the_two() {
        for last in [(100usize, 50usize), (0, 1), (4096, 4096)] {
            for new in [(90usize, 15usize), (149, 2), (150, 1), (60, 40), (0, 2), (8191, 10)] {
                let Some((from, len)) = coalesced(last, new) else {
                    continue;
                };
                for b in from.saturating_sub(2)..from + len + 2 {
                    let in_two = (last.0..last.0 + last.1).contains(&b) || (new.0..new.0 + new.1).contains(&b);
                    assert_eq!((from..from + len).contains(&b), in_two, "byte {b} of {last:?} and {new:?}");
                }
            }
        }
    }

    #[test]
    fn only_a_refresh_of_the_same_copy_is_widened() {
        assert_eq!(widened(Some((true, (100, 50))), (150, 10)), Some((100, 60)));
        assert_eq!(widened(Some((false, (100, 50))), (150, 10)), None, "another copy");
        assert_eq!(widened(None, (150, 10)), None, "the last step is not a refresh");
        assert_eq!(widened(Some((true, (100, 50))), (151, 10)), None, "a gap");
    }
}
