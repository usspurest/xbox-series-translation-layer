//! `VICTORY_SWEEP_TRY_LOCK=1` (with `VICTORY_SWEEP_CLOCK=1`; off by
//! default): each chunk of the clock takes the table's lock with a try
//! (`super::super::super::textures_now`, upstream, another project,
//! GPL-3.0); while another thread holds it the sweep stops for this
//! submission where it is, and the next goes on from there.
//!
//! The clock held the table's lock up to 203 µs a chunk in the pass drive;
//! it took it with a wait, so the thread that submits stood behind any
//! thread that held it (making or dropping a texture). With the switch the
//! sweep never waits for the lock; its own hold of a chunk is as long as
//! before.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

/// `VICTORY_SWEEP_TRY_LOCK=1`, with `VICTORY_SWEEP_CLOCK=1` only.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("VICTORY_SWEEP_TRY_LOCK");
        let on = asked && super::on();
        if on {
            tracing::info!(
                "VICTORY_SWEEP_TRY_LOCK=1: each chunk of the clock sweep tries the texture table's lock; the sweep stops for the \
                 submission while it is busy"
            );
        } else if asked {
            tracing::warn!("VICTORY_SWEEP_TRY_LOCK=1 is off without VICTORY_SWEEP_CLOCK=1");
        }
        on
    })
}

/// Since the start: chunks skipped (the sweep stopped), the table's lock
/// busy; of them, before the sweep's first chunk.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A chunk found the table's lock busy (`first`: the sweep's first).
pub(super) fn busy(first: bool) {
    COUNTS[0].fetch_add(1, Relaxed);
    if first {
        COUNTS[1].fetch_add(1, Relaxed);
    }
}

/// The try's part of the live sweep's line: its counts since the line
/// before (`now`, `before` as [`COUNTS`]).
fn part(now: &[u64; 2], before: &[u64; 2]) -> String {
    let d = |i: usize| now[i].saturating_sub(before[i]);
    format!(
        "try-lock (VICTORY_SWEEP_TRY_LOCK=1): {} chunks skipped, the lock busy (the sweep stopped there), {} of them before the \
         sweep's first chunk",
        d(0),
        d(1)
    )
}

/// The try's part of the line now (with [`on`]), from the counts at the
/// line before (kept here).
pub(super) fn part_now() -> String {
    static BEFORE: std::sync::Mutex<[u64; 2]> = std::sync::Mutex::new([0; 2]);
    let now = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let text = part(&now, &before);
    *before = now;
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trys_part_says_what_it_skipped() {
        let s = part(&[7, 2], &[3, 1]);
        assert_eq!(
            s,
            "try-lock (VICTORY_SWEEP_TRY_LOCK=1): 4 chunks skipped, the lock busy (the sweep stopped there), 1 of them before \
             the sweep's first chunk"
        );
    }
}
