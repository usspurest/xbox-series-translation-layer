//! Title lists executed again without a reset, counted for the log.
//!
//! D3D12 lets a closed list be executed any number of times until it is
//! reset. Ours run what was recorded once: the first execution takes the
//! list's host side (`super::detach`, `super::thin::submitted`) and leaves the
//! title's list an empty one, closed, for its next reset. A list executed again
//! without a reset therefore runs that empty host list (thin recordings: no
//! host list at all), and nothing it recorded runs a second time, its draws
//! and their table reads included. So the table read marks the draws set
//! while recording (`crate::descriptor::host::HostHeap::texture_slot_tabled`)
//! are never left standing for a draw that is replayed without being recorded
//! again: no such draw runs. This counts how often the title does it, to say
//! whether that matters (on the card: draws the title meant to run again do
//! not). Slots shaders pick by index are not marked by tables either way.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Since the start: executions of title lists that had been executed since
/// their last reset (or since they were made), and of those, executions of
/// thin recordings (`VICTORY_THIN=1`).
static AGAIN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What [`line`] last said, and how many lines it was called for.
static SAID: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A title list is executed; `before`: it was executed since its last reset.
/// `thin`: a thin recording's.
pub(crate) fn executed(before: bool, thin: bool) {
    if before {
        AGAIN[0].fetch_add(1, Relaxed);
        if thin {
            AGAIN[1].fetch_add(1, Relaxed);
        }
    }
}

/// What the line says for `total` executions again in all, `last` of them
/// said before, over `frames` frames: per frame since the last line and in
/// all; `None` to say nothing (none since the last line; none at all is said
/// once, at the twelfth line).
fn says(total: u64, last: u64, frames: f64, lines: u64) -> Option<(f64, u64)> {
    if total > last {
        return Some(((total - last) as f64 / frames.max(1.0), total));
    }
    // (Once, at the twelfth line: none at all so far.)
    (total == 0 && lines == 12).then_some((0.0, 0))
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    let total = AGAIN[0].load(Relaxed);
    let last = SAID[0].swap(total, Relaxed);
    let lines = SAID[1].fetch_add(1, Relaxed) + 1;
    if let Some((per_frame, total)) = says(total, last, frames, lines) {
        tracing::info!(
            per_frame = format_args!("{per_frame:.2}"),
            total,
            thin = AGAIN[1].load(Relaxed),
            "title lists executed again without a reset (each runs an empty host list: what it recorded ran once, and no \
             draw of it reads a table again, so no table read mark is left standing for it; slots picked by index are \
             unmarked either way)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_speaks_of_executions_again_since_the_last_one() {
        assert_eq!(says(0, 0, 60.0, 1), None);
        assert_eq!(says(30, 0, 60.0, 2), Some((0.5, 30)));
        assert_eq!(says(30, 30, 60.0, 3), None);
        // None at all is said once.
        assert_eq!(says(0, 0, 60.0, 12), Some((0.0, 0)));
        assert_eq!(says(0, 0, 60.0, 13), None);
        assert_eq!(says(5, 5, 60.0, 12), None);
    }
}
