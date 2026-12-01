//! `VICTORY_SWEEP_URGENT=1` (off by default): a block of textures made
//! without room on the card (`crate::pool`'s `new_block` with `must`) asks
//! for the texture sweep (`super::let_go_idle`) at the next submission,
//! before its once-a-second turn, with a larger time budget
//! (`VICTORY_SWEEP_URGENT_MS`, default 6 ms) while the card is at or past
//! its keep line (`super::room_line`).
//!
//! Blocks without room (copy sources and destinations, draw views: textures
//! that cannot wait) came to 1.7-2.1 GB late in drives and took the card
//! past its budget while the sweep let go 2 ms a second. The block's maker
//! only notes the moment ([`note`]: one store, no sweep in place, whatever
//! locks it holds); `crate::host`'s sweep asks [`due`] before each
//! submission on the thread that submits, as it does today. One urgent
//! sweep takes the ask ([`take`]); none runs within [`EVERY_MS`] of the
//! last (the ask waits); the ask goes without a sweep once the card is
//! back under the line. The line is weighed with `VICTORY_TEXTURE_KEEP=0`
//! or `1` too; without a figure for the card's memory there is none: the
//! ask goes without a sweep, and asks bring no sweep forward until there is
//! one again ([`NO_LINE`]).

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64};

/// `VICTORY_SWEEP_URGENT=1`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_SWEEP_URGENT");
        if on {
            tracing::info!(
                "VICTORY_SWEEP_URGENT=1: a block of textures made without room asks for the texture sweep at the next \
                 submission, {} ms long while the card is at or past its keep line, at most one in {EVERY_MS} ms",
                budget_ms()
            );
        }
        on
    })
}

/// The urgent sweep's time (`VICTORY_SWEEP_URGENT_MS`, default 6; 0: no
/// limit, as `VICTORY_SWEEP_MS`).
pub(super) fn budget_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_SWEEP_URGENT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(6)
    })
}

/// The least time between two urgent sweeps (ms).
pub(super) const EVERY_MS: u64 = 250;

/// When a block without room last asked (`crate::host::now_ms`, at least
/// 1); 0: no ask.
static ASKED_AT: AtomicU64 = AtomicU64::new(0);
/// When the last urgent sweep ran (`crate::host::now_ms`); 0: none yet.
static LAST: AtomicU64 = AtomicU64::new(0);
/// The last sweep had no figure for the card's memory, so no line to weigh:
/// [`due`] brings no sweep forward.
static NO_LINE: AtomicBool = AtomicBool::new(false);
/// The counts in [`COUNTS`].
pub(super) const COUNTED: usize = 5;
/// Since the start: asks, urgent sweeps run, the bytes they let go, asks
/// let go without a sweep (the card under its line by then), and asks let
/// go without a sweep with no line to weigh (no figure for the card's
/// memory).
pub(super) static COUNTS: [AtomicU64; COUNTED] = [const { AtomicU64::new(0) }; COUNTED];

/// A block of textures was made without room (with [`on`]): one store.
pub(crate) fn note() {
    if on() {
        ASKED_AT.store(crate::host::now_ms().max(1), Relaxed);
        COUNTS[0].fetch_add(1, Relaxed);
    }
}

/// Whether an ask made at `asked` (0: none) may be swept at `now`, the last
/// urgent sweep at `last` (0: none): at most one in [`EVERY_MS`].
fn may_run(asked: u64, last: u64, now: u64) -> bool {
    asked != 0 && (last == 0 || now >= last.saturating_add(EVERY_MS))
}

/// Whether the sweep is to run at this submission for an ask, before its
/// once-a-second turn (`crate::host`'s sweep, with `now` its
/// `crate::host::now_ms`). At most once in [`EVERY_MS`] itself too: an ask
/// the sweep never takes (`VICTORY_TEXTURE_SWEEP=0`) does not run it at
/// every submission. Not without a line to weigh ([`NO_LINE`]): the ask
/// waits for the sweep's own turn.
pub(crate) fn due(now: u64) -> bool {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if !on() || NO_LINE.load(Relaxed) || !may_run(ASKED_AT.load(Relaxed), LAST.load(Relaxed), now) {
        return false;
    }
    let said = SAID.load(Relaxed);
    may_run(1, said, now) && SAID.compare_exchange(said, now.max(1), Relaxed, Relaxed).is_ok()
}

/// What [`take`] does with an ask: whether the sweep runs urgent, and
/// whether the ask goes.
#[derive(Debug, PartialEq, Eq)]
enum Take {
    /// No ask, or one within [`EVERY_MS`] of the last urgent sweep: it waits.
    No,
    /// The card is under its keep line: the ask goes, no urgent sweep.
    Under,
    /// No line to weigh: the ask goes, no urgent sweep.
    NoLine,
    /// An urgent sweep: the ask goes and the time is noted.
    Run,
}

fn take_for(asked: u64, last: u64, now: u64, past_line: Option<bool>) -> Take {
    if !may_run(asked, last, now) {
        return Take::No;
    }
    match past_line {
        Some(true) => Take::Run,
        Some(false) => Take::Under,
        None => Take::NoLine,
    }
}

/// For the sweep about to run (`super::let_go_idle`, `past_line`: the card
/// at or past its keep line; `None`: no figure for its memory, no line):
/// whether it is urgent ([`budget_ms`]). Takes the ask, unless it must wait
/// for [`EVERY_MS`].
pub(super) fn take(past_line: Option<bool>) -> bool {
    if !on() {
        return false;
    }
    NO_LINE.store(past_line.is_none(), Relaxed);
    let asked = ASKED_AT.load(Relaxed);
    let now = crate::host::now_ms();
    match take_for(asked, LAST.load(Relaxed), now, past_line) {
        Take::No => false,
        took @ (Take::Under | Take::NoLine) => {
            // (A newer ask stays.)
            if ASKED_AT.compare_exchange(asked, 0, Relaxed, Relaxed).is_ok() {
                COUNTS[if took == Take::Under { 3 } else { 4 }].fetch_add(1, Relaxed);
            }
            false
        }
        Take::Run => {
            let _ = ASKED_AT.compare_exchange(asked, 0, Relaxed, Relaxed);
            LAST.store(now.max(1), Relaxed);
            true
        }
    }
}

/// An urgent sweep ran and let go `bytes`.
pub(super) fn ran(bytes: u64) {
    COUNTS[1].fetch_add(1, Relaxed);
    COUNTS[2].fetch_add(bytes, Relaxed);
}

/// The urgent part of a sweep's line: the counts since the line before
/// (`now`, `before` as [`COUNTS`]).
pub(super) fn part(now: &[u64; COUNTED], before: &[u64; COUNTED]) -> String {
    let d = |i: usize| now[i].saturating_sub(before[i]);
    format!(
        "urgent (VICTORY_SWEEP_URGENT=1): {} asks by blocks without room, {} urgent sweeps run letting go {} MB, {} asks \
         let go with the card under its line, {} without a line to weigh (no figure for the card's memory)",
        d(0),
        d(1),
        d(2) >> 20,
        d(3),
        d(4)
    )
}

/// The urgent counts' own line, at most every five seconds (with [`on`] and
/// without the live sweep's line, which carries them).
pub(super) fn line_due() {
    static AT: AtomicU64 = AtomicU64::new(0);
    static BEFORE: std::sync::Mutex<[u64; COUNTED]> = std::sync::Mutex::new([0; COUNTED]);
    let now_ms = crate::host::now_ms();
    let at = AT.load(Relaxed);
    if now_ms.saturating_sub(at) < 5000 || AT.compare_exchange(at, now_ms, Relaxed, Relaxed).is_err() {
        return;
    }
    let now = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    tracing::info!("texture sweep, {}", part(&now, &before));
    *before = now;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ask_runs_at_most_one_urgent_sweep_a_quarter_second() {
        // No ask: nothing.
        assert_eq!(take_for(0, 0, 10_000, Some(true)), Take::No);
        // The first ask runs at once.
        assert_eq!(take_for(9_990, 0, 10_000, Some(true)), Take::Run);
        // Another within 250 ms of the last urgent sweep waits ...
        assert_eq!(take_for(10_050, 10_000, 10_100, Some(true)), Take::No);
        assert_eq!(take_for(10_050, 10_000, 10_249, Some(true)), Take::No);
        // ... and runs once they have passed.
        assert_eq!(take_for(10_050, 10_000, 10_250, Some(true)), Take::Run);
        // The submission's ask follows the same rule.
        assert!(!may_run(10_050, 10_000, 10_249));
        assert!(may_run(10_050, 10_000, 10_250));
        assert!(!may_run(0, 10_000, 20_000));
        // Its own once-a-quarter-second rule (the ask stands in as 1).
        assert!(may_run(1, 0, 5));
        assert!(!may_run(1, 5, 254));
        assert!(may_run(1, 5, 255));
    }

    #[test]
    fn an_ask_under_the_line_goes_without_a_sweep() {
        assert_eq!(take_for(9_990, 0, 10_000, Some(false)), Take::Under);
        // Within the quarter second it waits, under the line or not.
        assert_eq!(take_for(10_050, 10_000, 10_100, Some(false)), Take::No);
    }

    #[test]
    fn an_ask_without_a_line_goes_without_a_sweep() {
        assert_eq!(take_for(9_990, 0, 10_000, None), Take::NoLine);
        assert_eq!(take_for(10_050, 10_000, 10_100, None), Take::No);
        assert_eq!(take_for(0, 0, 10_000, None), Take::No);
    }

    #[test]
    fn the_urgent_part_counts_since_the_line_before() {
        let s = part(&[12, 5, 300 << 20, 2, 3], &[2, 1, 100 << 20, 0, 1]);
        assert_eq!(
            s,
            "urgent (VICTORY_SWEEP_URGENT=1): 10 asks by blocks without room, 4 urgent sweeps run letting go 200 MB, 2 asks let \
             go with the card under its line, 2 without a line to weigh (no figure for the card's memory)"
        );
    }
}
