//! `VICTORY_STALE_FLIP=1` (off): a title slot the stale-texture detector
//! drops ([`super::Spans`], [`super::HostHeap::unmake_stale`]) is made null
//! only once every submission begun or queued when it was dropped has
//! finished, not at once in place.
//!
//! Lists one or two frames ahead (`VICTORY_SUBMIT_FRAMES=2`) read slots by
//! index while they run. A slot made null in place under them reads black,
//! and a slot changed in place under a running list is what the page faults
//! [`super::show_new_later`] records came from. Held back, the slot goes on
//! showing what it showed (the host copy it holds stays alive with it) until
//! the submissions in flight when it was dropped have run, as a flip waits
//! for its submissions ([`super::HostHeap::texture_slots_flip`], which also
//! makes these null). A slot written with another record meanwhile is left as
//! it is, as `unmake_stale` leaves it. `VICTORY_STALE_TEXTURES` still says
//! which slots are stale; this says only when they become null.
//!
//! What is covered: the submissions begun or queued when the slot is dropped.
//! Lists the title recorded before the drop but submits after it, and lists
//! recorded while the slot is held, get later numbers and are not waited for:
//! when the slot is made null they may be running, as before the switch.
//!
//! A slot asked for again from the same record while it is held (a copy or a
//! rewrite of that record by the title, a draw reading it through a table:
//! [`super::HostHeap::mirror`]) leaves the hold and is made again as a slot
//! made null at once would have been, back in the sets and the queue
//! ([`super::HostHeap::stale_asked_again`]). Holding takes its quick answer
//! away so that every such ask goes by its lock.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Whether stale slots wait for the submissions in flight
/// (`VICTORY_STALE_FLIP=1`; off: made null at once, as before).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = switched(std::env::var_os("VICTORY_STALE_FLIP").as_deref());
        if on {
            tracing::info!(
                "VICTORY_STALE_FLIP=1: stale texture slots are made null once the submissions begun or queued when they \
                 went stale have finished, not at once"
            );
        }
        on
    })
}

/// What the switch's value says: on unless unset or "0".
fn switched(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v != "0")
}

/// A stale slot held back: the submission to wait for, the heap (its
/// address), the slot and the record its host slot was made from then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    after: u64,
    heap: usize,
    slot: u32,
    key: u64,
}

static HELD: Mutex<Vec<Held>> = Mutex::new(Vec::new());

/// How many [`HELD`] holds: asks for a slot look at the list only when some
/// are held.
static HELD_COUNT: AtomicUsize = AtomicUsize::new(0);

fn held() -> std::sync::MutexGuard<'static, Vec<Held>> {
    HELD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the start: stale slots held back until the submissions in flight
/// had finished; of those, made null then; of those, left as they were (made
/// from another record by then); stale slots made null at once, none being in
/// flight; and held slots asked for again from the same record, made again.
pub(crate) static STALE_FLIPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The submission a slot dropped now waits for: the last of those begun or
/// queued now. Queued first, then begun, as `crate::host::retire` reads
/// them: the send thread counts a queued submission begun before it leaves
/// the queue, so read the other way round one handed over between the two
/// reads is in neither.
fn wait_point() -> u64 {
    let queued = crate::queue::queued();
    let (started, _) = crate::host::submissions();
    started + queued
}

/// [`super::HostHeap::hold_stale`]'s choice: the slots of `stale` that can
/// become null (none of them `index` itself, none made from no record), and
/// whether they wait (submissions up to `after` not finished by `finished`).
fn queue(index: u32, after: u64, finished: u64, stale: Vec<(u32, u64)>) -> (Vec<(u32, u64)>, bool) {
    let stale: Vec<_> = stale.into_iter().filter(|&(slot, key)| slot != index && key != 0).collect();
    (stale, after > finished)
}

/// The slots of heap `heap` held in `held` whose submission has finished
/// by `finished`, taken out.
fn due(held: &mut Vec<Held>, heap: usize, finished: u64) -> Vec<(u32, u64)> {
    let mut ready = Vec::new();
    held.retain(|h| {
        let due = h.heap == heap && h.after <= finished;
        if due {
            ready.push((h.slot, h.key));
        }
        !due
    });
    ready
}

/// Takes the hold of slot `slot` of heap `heap` made from `key` out of
/// `held`: whether there was one.
fn take(held: &mut Vec<Held>, heap: usize, slot: u32, key: u64) -> bool {
    match held.iter().position(|h| h.heap == heap && h.slot == slot && h.key == key) {
        Some(i) => {
            held.swap_remove(i);
            true
        }
        None => false,
    }
}

impl super::HostHeap {
    /// The slots [`super::HostHeap::note_buffer`] found stale for slot
    /// `index`, with the records they were made from: those to make null now.
    /// All of them when off; else none while a submission begun or queued
    /// now has not finished: each still made from its record is held until
    /// then ([`HostHeap::unmake_due`]), under its lock, its quick answer
    /// taken away. None of their locks is held by the caller.
    pub(super) fn hold_stale(&self, index: u32, stale: Vec<(u32, u64)>) -> Vec<(u32, u64)> {
        if stale.is_empty() || !on() {
            return stale;
        }
        let after = wait_point();
        let finished = crate::host::submissions().1;
        let (stale, wait) = queue(index, after, finished, stale);
        if !wait {
            STALE_FLIPS[3].fetch_add(stale.len() as u64, Relaxed);
            return stale;
        }
        let heap = std::ptr::from_ref(self) as usize;
        let mut waiting = 0u64;
        for (slot, key) in stale {
            let _made = self.made.lock(slot);
            // (Made from another record meanwhile: left as it is, as
            // `unmake_stale` leaves it.)
            if self.made.get(slot) != Some(key) {
                continue;
            }
            self.quick_is(slot, 0);
            held().push(Held { after, heap, slot, key });
            HELD_COUNT.fetch_add(1, Relaxed);
            waiting += 1;
        }
        STALE_FLIPS[0].fetch_add(waiting, Relaxed);
        Vec::new()
    }

    /// [`super::HostHeap::mirror`], under slot `index`'s lock, found it made
    /// from `key`, the record asked for: whether it is held as stale. If so
    /// its hold ends, and the caller makes it again as one made null at once
    /// would have been.
    pub(super) fn stale_asked_again(&self, index: u32, key: u64) -> bool {
        if !on() || HELD_COUNT.load(Relaxed) == 0 {
            return false;
        }
        let heap = std::ptr::from_ref(self) as usize;
        let again = take(&mut held(), heap, index, key);
        if again {
            HELD_COUNT.fetch_sub(1, Relaxed);
            STALE_FLIPS[4].fetch_add(1, Relaxed);
        }
        again
    }

    /// Makes null this heap's stale slots held back by
    /// [`HostHeap::hold_stale`] whose submissions have finished, each under
    /// its lock, if still made from the record they were made from then. No
    /// lock of a slot is held here.
    pub(super) fn unmake_due(&self) {
        if !on() || HELD_COUNT.load(Relaxed) == 0 {
            return;
        }
        let finished = crate::host::submissions().1;
        let own = std::ptr::from_ref(self) as usize;
        let ready = {
            let mut held = held();
            let ready = due(&mut held, own, finished);
            HELD_COUNT.fetch_sub(ready.len(), Relaxed);
            ready
        };
        if ready.is_empty() {
            return;
        }
        let mut made = 0u64;
        for &(slot, key) in &ready {
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
                made += 1;
            }
        }
        STALE_FLIPS[1].fetch_add(made, Relaxed);
        STALE_FLIPS[2].fetch_add(ready.len() as u64 - made, Relaxed);
    }

    /// The heap goes: its holds go with it (another heap made at its address
    /// would take them over).
    pub(super) fn forget_stale(&self) {
        if !on() || HELD_COUNT.load(Relaxed) == 0 {
            return;
        }
        let own = std::ptr::from_ref(self) as usize;
        let mut held = held();
        let before = held.len();
        held.retain(|h| h.heap != own);
        HELD_COUNT.fetch_sub(before - held.len(), Relaxed);
    }
}

/// For the frame-rate line (with the switch on).
pub(crate) fn line() {
    if !on() {
        return;
    }
    let [held_back, made, left, at_once, again] = [0, 1, 2, 3, 4].map(|i| STALE_FLIPS[i].load(Relaxed));
    let waiting = held().len();
    tracing::info!(
        held = held_back,
        made_null = made,
        left,
        at_once,
        asked_again = again,
        waiting,
        "stale texture slots (VICTORY_STALE_FLIP=1), since the start: held back until the submissions in flight had \
         finished, made null then, left as they were then (written again meanwhile), made null at once (none in \
         flight), asked for again from the same record while held (made again, the hold ended); held now"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_set_and_not_0() {
        assert!(!switched(None));
        assert!(!switched(Some(std::ffi::OsStr::new("0"))));
        assert!(switched(Some(std::ffi::OsStr::new("1"))));
    }

    /// With nothing in flight the stale slots are made null at once, as
    /// before; the slot written itself and slots made from no record never.
    #[test]
    fn with_nothing_in_flight_stale_slots_go_at_once() {
        let (now, wait) = queue(3, 10, 10, vec![(1, 0x11), (3, 0x33), (4, 0), (5, 0x55)]);
        assert_eq!(now, [(1, 0x11), (5, 0x55)]);
        assert!(!wait);
        let (later, wait) = queue(3, 12, 10, vec![(1, 0x11), (3, 0x33), (5, 0x55)]);
        assert_eq!(later, [(1, 0x11), (5, 0x55)]);
        assert!(wait);
    }

    /// Held slots wait for the submissions in flight, each heap's its own;
    /// one asked for again from the same record leaves the hold.
    #[test]
    fn stale_slots_wait_for_the_submissions_in_flight() {
        let mut held = vec![
            Held { after: 12, heap: 7, slot: 1, key: 0x11 },
            Held { after: 12, heap: 7, slot: 5, key: 0x55 },
            Held { after: 14, heap: 7, slot: 2, key: 0x22 },
            Held { after: 12, heap: 8, slot: 6, key: 0x66 },
        ];
        // Not yet.
        assert!(due(&mut held, 7, 11).is_empty());
        assert_eq!(held.len(), 4);
        // Asked again: from another record, or of another heap, no.
        assert!(!take(&mut held, 7, 2, 0x23));
        assert!(!take(&mut held, 8, 2, 0x22));
        assert!(take(&mut held, 7, 2, 0x22));
        assert_eq!(held.len(), 3);
        // The first drop's submissions have run: its slots, this heap's only.
        let mut ready = due(&mut held, 7, 12);
        ready.sort_unstable();
        assert_eq!(ready, [(1, 0x11), (5, 0x55)]);
        assert!(due(&mut held, 7, 20).is_empty());
        assert_eq!(held, [Held { after: 12, heap: 8, slot: 6, key: 0x66 }]);
        assert_eq!(due(&mut held, 8, 12), [(6, 0x66)]);
        assert!(held.is_empty());
    }
}
