//! `VICTORY_SWEEP_SLOT_SKIP=1` (with `VICTORY_SWEEP_CLOCK=1`; off by
//! default): a copy the clock found held by a descriptor slot is noted, and
//! the hand goes past it without asking again until its state can have
//! changed: something asked for the texture since (its `used` is another),
//! its copy went or was made anew, or the texture went (`super::super::gone`
//! forgets it), or [`laps`] laps were completed since
//! (`VICTORY_SWEEP_SLOT_SKIP_LAPS`, default 4). A slot the title rewrites
//! with another view lets go of the copy without a sign the sweep can read
//! cheaply: the laps bound how long such a copy stays.
//!
//! The pass drive's clock let go of 28,742 copies in a lap of 20 s and met
//! 29,015 held by a descriptor slot in the same lap: about one slot-held ask
//! per copy let go, each through the host-written set's lock, the copy's lock
//! and an add and release of its reference count. Skipping keeps a copy
//! longer, never lets one go that would have stayed.
//!
//! The notes are one table of [`ENTRIES`] made once (the address, its
//! `used` and the lap it was noted in; 1.5 MB), by a hash of the address: a
//! note another overwrites is asked again, as without the switch. Only the
//! sweep writes notes; [`forget`] clears one with a compare and swap.

use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

/// `VICTORY_SWEEP_SLOT_SKIP=1`, with `VICTORY_SWEEP_CLOCK=1` only.
pub(in super::super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("VICTORY_SWEEP_SLOT_SKIP");
        let on = asked && super::on();
        if on {
            tracing::info!(
                "VICTORY_SWEEP_SLOT_SKIP=1: the clock goes past copies it found held by a descriptor slot until the texture is \
                 asked for, its copy changes, or {} laps are completed (VICTORY_SWEEP_SLOT_SKIP_LAPS)",
                laps()
            );
        } else if asked {
            tracing::warn!("VICTORY_SWEEP_SLOT_SKIP=1 is off without VICTORY_SWEEP_CLOCK=1");
        }
        on
    })
}

/// Laps completed after a note before the copy is asked again
/// (`VICTORY_SWEEP_SLOT_SKIP_LAPS`, default 4; 0: none skipped).
fn laps() -> u64 {
    static LAPS: OnceLock<u64> = OnceLock::new();
    *LAPS.get_or_init(|| {
        std::env::var("VICTORY_SWEEP_SLOT_SKIP_LAPS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4)
    })
}

/// Notes in the table (a power of two).
const ENTRIES: usize = 1 << 16;

/// One note: the texture's table entry (0: none), its `used` then, and the
/// lap it was noted in (laps completed then).
struct Entry {
    at: AtomicU64,
    used: AtomicU64,
    lap: AtomicU64,
}

static TABLE: OnceLock<Box<[Entry]>> = OnceLock::new();

fn table() -> &'static [Entry] {
    TABLE.get_or_init(|| {
        (0..ENTRIES).map(|_| Entry { at: AtomicU64::new(0), used: AtomicU64::new(0), lap: AtomicU64::new(0) }).collect()
    })
}

/// Where the note of `at` goes.
fn slot_of(at: usize) -> usize {
    ((at as u64 >> 3).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - ENTRIES.trailing_zeros())) as usize
}

/// What the note says of a copy the cheap test found idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Look {
    /// No note of it: asked.
    New,
    /// Noted, and nothing can have changed: not asked.
    Skip,
    /// Noted, but asked for since or noted `laps` laps ago: asked again.
    Again,
}

/// [`Look`] for `at` with `used` in lap `lap`, of a note `(at, used, lap)`.
fn look_of(note: (u64, u64, u64), at: u64, used: u64, lap: u64, laps: u64) -> Look {
    let (noted_at, noted_used, noted_lap) = note;
    if noted_at != at {
        Look::New
    } else if noted_used == used && lap < noted_lap.saturating_add(laps) {
        Look::Skip
    } else {
        Look::Again
    }
}

/// Since the start: copies gone past (not asked), asked again, of them let
/// go, held by a descriptor slot again, kept for another reason; notes made
/// (an empty entry or another's taken), notes forgotten (their copy or
/// texture gone).
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// One sweep's counts, as [`COUNTS`], added there at its end ([`Walk::done`]).
pub(super) struct Walk {
    counts: [u64; 7],
    lap: u64,
}

impl Walk {
    /// A sweep that begins with `lap` laps completed.
    pub(super) fn new(lap: u64) -> Self {
        Walk { counts: [0; 7], lap }
    }

    /// The hand is now in lap `lap` (laps completed).
    pub(super) fn lap(&mut self, lap: u64) {
        self.lap = lap;
    }

    /// Whether the copy of `at`, idle with `used`, is gone past; else what
    /// its note says, for [`Walk::asked`].
    pub(super) fn look(&mut self, at: usize, used: u64) -> Look {
        let e = &table()[slot_of(at)];
        let note = (e.at.load(Relaxed), e.used.load(Relaxed), e.lap.load(Relaxed));
        let look = look_of(note, at as u64, used, self.lap, laps());
        if look == Look::Skip {
            self.counts[0] += 1;
        }
        look
    }

    /// The copy of `at` (idle with `used`, [`Walk::look`] `look`) was
    /// asked: `kept` is why it stays (None: let go). Held by a descriptor
    /// slot: noted; else its note goes.
    pub(super) fn asked(&mut self, at: usize, used: u64, look: Look, kept: Option<super::Why>) {
        let e = &table()[slot_of(at)];
        let held = kept == Some(super::Why::SlotHeld);
        if look == Look::Again {
            self.counts[1] += 1;
            self.counts[match kept {
                None => 2,
                Some(_) if held => 3,
                Some(_) => 4,
            }] += 1;
        }
        if held {
            if e.at.load(Relaxed) != at as u64 {
                self.counts[5] += 1;
            }
            // (The address last: a note is whole once it names the copy.)
            e.at.store(0, Relaxed);
            e.used.store(used, Relaxed);
            e.lap.store(self.lap, Relaxed);
            e.at.store(at as u64, Relaxed);
        } else if look != Look::New {
            let _ = e.at.compare_exchange(at as u64, 0, Relaxed, Relaxed);
        }
    }

    /// Adds the sweep's counts to [`COUNTS`].
    pub(super) fn done(self) {
        for (count, n) in COUNTS.iter().zip(self.counts) {
            if n > 0 {
                count.fetch_add(n, Relaxed);
            }
        }
    }
}

/// Texture `at` has no host copy any more, or is gone (`super::super::gone`):
/// its note goes, so a copy made anew or another texture at its address is
/// asked.
pub(in super::super) fn forget(at: usize) {
    if !on() {
        return;
    }
    let Some(table) = TABLE.get() else {
        return;
    };
    if table[slot_of(at)].at.compare_exchange(at as u64, 0, Relaxed, Relaxed).is_ok() {
        COUNTS[6].fetch_add(1, Relaxed);
    }
}

/// The skip's part of the live sweep's line: its counts since the line
/// before (`now`, `before` as [`COUNTS`]).
fn part(now: &[u64; 7], before: &[u64; 7], laps: u64) -> String {
    let d = |i: usize| now[i].saturating_sub(before[i]);
    format!(
        "slot skip (VICTORY_SWEEP_SLOT_SKIP=1, {laps} laps): gone past {} held by a descriptor slot when last asked; asked again \
         {} (asked for since or noted {laps} laps ago), of them let go {}, held by a descriptor slot again {}, kept for another \
         reason {}; {} noted, {} notes forgotten (the copy or texture gone)",
        d(0),
        d(1),
        d(2),
        d(3),
        d(4),
        d(5),
        d(6),
    )
}

/// The skip's part of the line now (with [`on`]), from the counts at the
/// line before (kept here).
pub(super) fn part_now() -> String {
    static BEFORE: std::sync::Mutex<[u64; 7]> = std::sync::Mutex::new([0; 7]);
    let now = COUNTS.each_ref().map(|c| c.load(Relaxed));
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let text = part(&now, &before, laps());
    *before = now;
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_note_skips_until_asked_for_or_its_laps_are_done() {
        let (at, used) = (0x1000, 77);
        // No note of it (none, or another's).
        assert_eq!(look_of((0, 0, 0), at, used, 5, 4), Look::New);
        assert_eq!(look_of((0x2000, used, 5), at, used, 5, 4), Look::New);
        // Noted in lap 5: skipped in laps 5 to 8, asked again in the 9th.
        for lap in 5..9 {
            assert_eq!(look_of((at, used, 5), at, used, lap, 4), Look::Skip, "{lap}");
        }
        assert_eq!(look_of((at, used, 5), at, used, 9, 4), Look::Again);
        // Asked for since: again at once.
        assert_eq!(look_of((at, used, 5), at, used + 1, 5, 4), Look::Again);
        // 0 laps: never skipped.
        assert_eq!(look_of((at, used, 5), at, used, 5, 0), Look::Again);
    }

    #[test]
    fn the_slot_of_an_address_is_in_the_table_and_spread() {
        let slots: std::collections::BTreeSet<usize> = (0..1024usize).map(|i| slot_of(0x1_0000_0000 + i * 400)).collect();
        assert!(slots.iter().all(|&s| s < ENTRIES));
        // Neighbouring entries of the texture table rarely share a note.
        assert!(slots.len() > 1000, "{}", slots.len());
    }

    #[test]
    fn a_slot_held_copy_is_noted_and_its_note_goes_once_it_is_let_go() {
        // (An address of its own: the table is shared by the tests.)
        let at = 0x7f00_dead_0008usize;
        let mut walk = Walk::new(3);
        assert_eq!(walk.look(at, 9), Look::New);
        walk.asked(at, 9, Look::New, Some(super::super::Why::SlotHeld));
        assert_eq!(walk.look(at, 9), Look::Skip);
        // Asked for since: asked again, and let go.
        assert_eq!(walk.look(at, 10), Look::Again);
        walk.asked(at, 10, Look::Again, None);
        assert_eq!(walk.look(at, 10), Look::New);
        assert_eq!(walk.counts, [1, 1, 1, 0, 0, 1, 0]);
        // Laps on: noted in lap 3, asked again once 4 more are done.
        walk.asked(at, 10, Look::New, Some(super::super::Why::SlotHeld));
        walk.lap(6);
        assert_eq!(walk.look(at, 10), Look::Skip);
        walk.lap(7);
        assert_eq!(walk.look(at, 10), Look::Again);
        walk.asked(at, 10, Look::Again, Some(super::super::Why::SlotHeld));
        assert_eq!(walk.counts, [2, 2, 1, 1, 0, 2, 0]);
        // Noted again in lap 7.
        assert_eq!(walk.look(at, 10), Look::Skip);
    }

    #[test]
    fn the_skips_part_says_what_it_went_past_and_freed() {
        let now = [500, 40, 12, 25, 3, 600, 9];
        let s = part(&now, &[0; 7], 4);
        assert!(s.starts_with("slot skip (VICTORY_SWEEP_SLOT_SKIP=1, 4 laps): gone past 500 held by a descriptor slot"), "{s}");
        assert!(s.contains("asked again 40 (asked for since or noted 4 laps ago), of them let go 12, held by a descriptor slot again 25, kept for another reason 3"), "{s}");
        assert!(s.ends_with("600 noted, 9 notes forgotten (the copy or texture gone)"), "{s}");
        assert!(part(&now, &now, 4).contains("gone past 0 held"));
    }
}
