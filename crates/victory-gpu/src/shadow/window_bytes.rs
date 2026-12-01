//! `VICTORY_WINDOW_BYTES_EXACT=1` (off by default): `super::WINDOW_CARD_BYTES`
//! counts windows' card sides in the card's own memory and nothing else.
//!
//! Without it two other things are counted there: every piece of title memory
//! by address (`super::by_address`, the arenas rays are traced through),
//! wherever it lies, and the shaders' side of a window with two sides that is
//! in the PC's memory (`VICTORY_WINDOWS_OWN=1`, `super::window_card_for`). Both
//! fill the windows' own cap (`VICTORY_CARD_WINDOWS_MB`) and the memory line's
//! "windows in the card's memory", so windows were turned away for bytes that
//! are not windows on the card. With the switch the pieces by address are
//! counted only where they are counted already (`super::by_address_counts`),
//! the windows in the PC's memory in [`WINDOW_SHARED_BYTES`], and a copy
//! takes off when it goes what it added (`Shadow`'s `counted`, [`Counted`]).
//!
//! Its own line beside the memory line ([`line`]) says what each holds, and
//! how many windows `VICTORY_RAYS_FIRST=1` kept off the card for the rays'
//! room (the third slot of `super::WINDOW_REFUSED`).

use std::sync::atomic::{AtomicU64, Ordering};

/// `VICTORY_WINDOW_BYTES_EXACT=1`, read once.
pub(super) fn exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_WINDOW_BYTES_EXACT"))
}

/// Bytes alive of windows with two sides whose shaders' side is in the PC's
/// memory (`VICTORY_WINDOWS_OWN=1`), under the switch.
pub(super) static WINDOW_SHARED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Where a copy's shaders' side was counted, to be taken off there when it
/// goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Counted {
    /// As always: a window's in `WINDOW_CARD_BYTES`, a title buffer's in
    /// `CARD_BYTES[0]`.
    #[default]
    AsBefore,
    /// In neither (title memory by address under the switch).
    Nowhere,
    /// In [`WINDOW_SHARED_BYTES`] (a window in the PC's memory under the
    /// switch).
    Shared,
}

/// The counters a copy's shaders' side may be counted in.
pub(super) struct Counters<'a> {
    pub(super) window_card: &'a AtomicU64,
    pub(super) card: &'a AtomicU64,
    pub(super) shared: &'a AtomicU64,
}

impl Counted {
    /// For a piece of title memory by address.
    pub(super) fn by_address() -> Counted {
        if exact() { Counted::Nowhere } else { Counted::AsBefore }
    }

    /// For a window with two sides whose shaders' side is in the PC's memory.
    pub(super) fn window_in_shared() -> Counted {
        if exact() { Counted::Shared } else { Counted::AsBefore }
    }

    /// The counter of `counters` this is, for a window or a title buffer.
    pub(super) fn counter<'a>(self, window: bool, counters: &Counters<'a>) -> Option<&'a AtomicU64> {
        match self {
            Counted::AsBefore if window => Some(counters.window_card),
            Counted::AsBefore => Some(counters.card),
            Counted::Nowhere => None,
            Counted::Shared => Some(counters.shared),
        }
    }

    /// Counts `bytes` in.
    pub(super) fn add(self, window: bool, counters: &Counters<'_>, bytes: u64) {
        if let Some(counter) = self.counter(window, counters) {
            counter.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    /// Takes `bytes` off again.
    pub(super) fn sub(self, window: bool, counters: &Counters<'_>, bytes: u64) {
        if let Some(counter) = self.counter(window, counters) {
            counter.fetch_sub(bytes, Ordering::Relaxed);
        }
    }
}

/// Which slot of `super::WINDOW_REFUSED` a window of `size` bytes is turned
/// away in, with `used` of the card in use, its `line`, and `kept` bytes of
/// the rays' room not taken yet counted as used (`VICTORY_RAYS_FIRST=1`; 0
/// without): 0 past the line by the card's use alone, 2 past it only with the
/// rays' room; `None` while it fits.
pub(super) fn refusal(used: u64, size: u64, line: u64, kept: u64) -> Option<usize> {
    if used + size > line {
        Some(0)
    } else if used + size + kept > line {
        Some(2)
    } else {
        None
    }
}

/// Beside the memory line, with either switch on: what windows' card sides
/// hold, what windows in the PC's memory hold (counted apart only under
/// `VICTORY_WINDOW_BYTES_EXACT=1`), and the windows kept off the card for the
/// rays' room since the start.
pub(crate) fn line() {
    let rays_first = crate::resource::rays_first::on();
    if !exact() && !rays_first {
        return;
    }
    tracing::info!(
        "window bytes: {} MB of windows' card sides{}; {} MB of windows with two sides whose shaders' side is in the PC's \
         memory (VICTORY_WINDOWS_OWN{}); {} windows left in the PC's memory for the rays' room since the start \
         (VICTORY_RAYS_FIRST{}, {} MB of it not taken yet)",
        super::WINDOW_CARD_BYTES.load(Ordering::Relaxed) >> 20,
        if exact() { " (VICTORY_WINDOW_BYTES_EXACT=1: windows on the card alone)" } else { ", with title memory by address" },
        WINDOW_SHARED_BYTES.load(Ordering::Relaxed) >> 20,
        if exact() { "" } else { ": counted with the card sides" },
        super::WINDOW_REFUSED[2].load(Ordering::Relaxed),
        if rays_first { "=1" } else { " off" },
        crate::guide::ray_room_kept() >> 20
    );
}

#[cfg(test)]
mod tests {
    use super::{Counted, Counters, refusal};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Every copy takes off when it goes what it added, from the counter it
    /// added it to, and the counters come back to 0.
    #[test]
    fn the_window_counters_come_back_to_nothing() {
        let (window_card, card, shared) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
        let counters = Counters { window_card: &window_card, card: &card, shared: &shared };
        let all = |c: &Counters<'_>| [c.window_card, c.card, c.shared].map(|n| n.load(Ordering::Relaxed));
        let copies = [
            (Counted::AsBefore, true, 1 << 20),
            (Counted::AsBefore, false, 3 << 20),
            (Counted::Nowhere, true, 64 << 20),
            (Counted::Shared, true, 5 << 20),
            (Counted::Nowhere, false, 7),
            (Counted::Shared, false, 11),
        ];
        for &(counted, window, bytes) in &copies {
            counted.add(window, &counters, bytes);
        }
        assert_eq!(all(&counters), [1 << 20, 3 << 20, (5 << 20) + 11]);
        for &(counted, window, bytes) in copies.iter().rev() {
            counted.sub(window, &counters, bytes);
        }
        assert_eq!(all(&counters), [0, 0, 0]);
        // By address under the switch: counted nowhere.
        assert!(Counted::Nowhere.counter(true, &counters).is_none());
        assert_eq!(Counted::default(), Counted::AsBefore);
    }

    /// A window past the line is refused in slot 0 as before; one that fits
    /// only without the rays' room in slot 2; without a room kept nothing
    /// changes.
    #[test]
    fn a_window_kept_off_for_the_rays_is_counted_apart() {
        const MB: u64 = 1 << 20;
        let line = 8000 * MB;
        assert_eq!(refusal(7000 * MB, 1000 * MB, line, 0), None);
        assert_eq!(refusal(7000 * MB, 1000 * MB + 1, line, 0), Some(0));
        assert_eq!(refusal(7000 * MB, 1000 * MB + 1, line, 3584 * MB), Some(0));
        assert_eq!(refusal(5000 * MB, 1000 * MB, line, 3584 * MB), Some(2));
        assert_eq!(refusal(4000 * MB, 400 * MB, line, 3584 * MB), None);
    }
}
