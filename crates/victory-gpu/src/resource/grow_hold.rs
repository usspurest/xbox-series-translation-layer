//! Textures made small that wait to grow (`super::grow_small`): how long the
//! oldest has waited, for the small-levels line (always), and
//! `VICTORY_GROW_HOLD=1` (off by default), which holds the free pieces of
//! the blocks for one that keeps failing to grow.
//!
//! Past the room the textures made small grow into free pieces of the blocks
//! only (`VICTORY_SMALL_IN_FREE=1`), and a large one wants one unbroken range
//! of its whole layout (a 4096² BC7 texture with its levels, 22 MB). Each
//! call grows the ones that fit, small ones first in practice: the free
//! ranges they take are the ones the large one would need when its
//! neighbours come free, so it can wait for ever while the small ones come
//! and go. With the switch, a texture that failed to grow [`FAILS`] times is
//! held for: no other grows into free pieces until it fits or [`HOLD_MS`]
//! pass (the queue's new small copies, which keep slots from going black,
//! still go there). One at a time; one whose hold ran out begins its count
//! again.

use super::{Resource, SMALL, footprint, textures_now};
use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

/// Failures to grow (`super::grow_small` past the room: no free piece or
/// the floor) before a texture is held for.
pub(super) const FAILS: u32 = 8;
/// The longest the free pieces are held for one (ms).
pub(super) const HOLD_MS: u64 = 10_000;

/// `VICTORY_GROW_HOLD=1`.
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GROW_HOLD"))
}

/// Texture `r` was put on the list to grow: since now, unless it waits
/// already (made small again on its way to growing, `super::hosted`).
pub(super) fn waits_from(r: &Resource) {
    let _ = r.host.small_since.compare_exchange(0, crate::host::now_ms().max(1), Relaxed, Relaxed);
}

/// Texture `r` grew, or left the list: it waits no more.
pub(super) fn grown(r: &Resource) {
    r.host.small_since.store(0, Relaxed);
    r.host.grow_fails.store(0, Relaxed);
}

/// The hold: the texture held for (its table entry), since when (ms) and
/// its whole layout's bytes; and since the start, holds begun, ended by its
/// growing, by [`HOLD_MS`], by its leaving the list.
#[derive(Debug, Default)]
struct HoldState {
    held: Option<(usize, u64, u64)>,
    counts: [u64; 4],
    /// The texture whose hold ran out, named by a call that could not cool
    /// it ([`not_cooled`]): named again by the next.
    cooling: Option<usize>,
}

const BEGUN: usize = 0;
const FITTED: usize = 1;
const EXPIRED: usize = 2;
const LEFT: usize = 3;

impl HoldState {
    /// At the start of a call: the texture held for, and the one whose hold
    /// ran out just now (its count begins again).
    fn now(&mut self, now: u64) -> (Option<usize>, Option<usize>) {
        match self.held {
            Some((at, since, _)) if now.saturating_sub(since) >= HOLD_MS => {
                self.held = None;
                self.counts[EXPIRED] += 1;
                (None, Some(at))
            }
            Some((at, ..)) => (Some(at), self.cooling.take()),
            None => (None, self.cooling.take()),
        }
    }

    /// Texture `at` (`len` bytes whole) failed to grow, `fails` times now:
    /// held for if it is the [`FAILS`]th and none is. Whether it was.
    fn failed(&mut self, at: usize, fails: u32, len: u64, now: u64) -> bool {
        if self.held.is_none() && fails >= FAILS {
            self.held = Some((at, now, len));
            self.counts[BEGUN] += 1;
            return true;
        }
        false
    }

    /// Texture `at` grew: its hold ends.
    fn fitted(&mut self, at: usize) {
        if self.held.is_some_and(|(h, ..)| h == at) {
            self.held = None;
            self.counts[FITTED] += 1;
        }
    }

    /// Texture `at` left the list (gone, or no longer small): its hold ends.
    fn left(&mut self, at: usize) {
        if self.held.is_some_and(|(h, ..)| h == at) {
            self.held = None;
            self.counts[LEFT] += 1;
        }
    }
}

static HOLD: Mutex<HoldState> = Mutex::new(HoldState { held: None, counts: [0; 4], cooling: None });

fn hold() -> std::sync::MutexGuard<'static, HoldState> {
    HOLD.lock().unwrap_or_else(|e| e.into_inner())
}

/// At the start of a call of `super::grow_small` past the room: the
/// texture held for (no other grows), and the one whose hold ran out.
/// Nothing without the switch.
pub(super) fn begin() -> (Option<usize>, Option<usize>) {
    if !on() {
        return (None, None);
    }
    hold().now(crate::host::now_ms())
}

/// Texture `at` (`r`, `len` bytes whole) failed to grow past the room.
/// `could`: whether it could fit at all (its whole layout one the pool
/// places, `crate::pool::placeable`, and with the floor no more than the
/// blocks hold): one that never can is never counted nor held for, else it
/// would hold the free pieces for nothing, again and again.
pub(super) fn failed(at: usize, r: &Resource, len: u64, could: bool) {
    if !on() {
        return;
    }
    if !could {
        NEVER.fetch_add(1, Relaxed);
        return;
    }
    let fails = r.host.grow_fails.fetch_add(1, Relaxed).saturating_add(1);
    let began = {
        let mut h = hold();
        h.failed(at, fails, len, crate::host::now_ms()).then_some(h.counts[BEGUN])
    };
    if let Some(n) = began {
        if n.is_power_of_two() {
            tracing::info!(
                "free pieces held for a texture that failed to grow {fails} times (VICTORY_GROW_HOLD): {} KB whole; {n} \
                 holds since the start",
                len >> 10
            );
        }
    }
}

/// Texture `at` (`r`) grew past the room: its count and hold end.
pub(super) fn fitted(at: usize, r: &Resource) {
    if !on() {
        return;
    }
    r.host.grow_fails.store(0, Relaxed);
    hold().fitted(at);
}

/// Its hold ran out: texture `r` counts its failures from 0 again.
pub(super) fn cooled(r: &Resource) {
    r.host.grow_fails.store(0, Relaxed);
}

/// `super::grow_small` could not look at the list (the table was held) after
/// [`begin`] named `expired`, the texture whose hold ran out: the next call's
/// [`begin`] names it again, so that its count still begins again.
pub(super) fn not_cooled(expired: Option<usize>) {
    if let Some(at) = expired {
        hold().cooling = Some(at);
    }
}

/// Failures of textures that could never fit, not counted towards a hold.
static NEVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The texture held for left the list.
pub(super) fn left(at: usize) {
    if on() {
        hold().left(at);
    }
}

/// The oldest of `waiting` (when each began to wait, ms, and its whole
/// layout's bytes) at `now`: its age (ms) and bytes, and how many have
/// waited 30 s or more.
fn oldest_of(waiting: impl IntoIterator<Item = (u64, u64)>, now: u64) -> Option<(u64, u64, usize)> {
    let mut oldest: Option<(u64, u64)> = None;
    let mut long = 0;
    for (since, len) in waiting {
        if since == 0 {
            continue;
        }
        if now.saturating_sub(since) >= 30_000 {
            long += 1;
        }
        if oldest.is_none_or(|(s, _)| since < s) {
            oldest = Some((since, len));
        }
    }
    oldest.map(|(since, len)| (now.saturating_sub(since), len, long))
}

/// For the small-levels line: the age and whole size of the oldest texture
/// waiting to grow, looked at every 5 s (the last look said otherwise), and
/// with `VICTORY_GROW_HOLD=1` the hold.
pub(super) fn line() -> String {
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static SAID: Mutex<String> = Mutex::new(String::new());
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if (last == 0 || now.saturating_sub(last) >= 5_000)
        && LAST.compare_exchange(last, now.max(1), Relaxed, Relaxed).is_ok()
    {
        let list = SMALL.lock().unwrap_or_else(|e| e.into_inner()).clone();
        // (Not waited for: the sweep holds the table a while; looked at
        // again at the next line.)
        if let Some(all) = textures_now() {
            let waiting = list.iter().filter(|at| all.contains(at)).filter_map(|&at| {
                // SAFETY: in the table, under its lock: a texture leaves it
                // before it is freed.
                let r = unsafe { &*(at as *const Resource) };
                (r.host.small.load(Relaxed) != 0)
                    .then(|| (r.host.small_since.load(Relaxed), footprint(&r.desc).map_or(0, |f| f.size)))
            });
            let text = match oldest_of(waiting, now) {
                Some((age, len, long)) => format!(
                    "; oldest waiting to grow {:.1} s, {} KB whole; waiting 30 s or more {long}",
                    age as f64 / 1e3,
                    len >> 10
                ),
                None => "; oldest waiting to grow: none".to_owned(),
            };
            drop(all);
            *SAID.lock().unwrap_or_else(|e| e.into_inner()) = text;
        } else {
            LAST.store(last, Relaxed);
        }
    }
    let mut text = SAID.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if on() {
        let h = hold();
        let c = h.counts;
        text.push_str(&format!(
            "; free pieces held for one that failed to grow {FAILS} times (VICTORY_GROW_HOLD): {}, holds begun {}, ended by \
             its growing {}, by {} s passing {}, by its leaving {}; failures of textures that could never fit (not counted) {}",
            match h.held {
                Some((_, since, len)) => {
                    format!("for {} KB whole these {:.1} s", len >> 10, now.saturating_sub(since) as f64 / 1e3)
                }
                None => "none now".to_owned(),
            },
            c[BEGUN],
            c[FITTED],
            HOLD_MS / 1000,
            c[EXPIRED],
            c[LEFT],
            NEVER.load(Relaxed)
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A texture is held for at its [`FAILS`]th failure, one at a time; the
    /// hold ends when it grows, leaves, or [`HOLD_MS`] pass, and then the
    /// texture whose hold ran out is named once.
    #[test]
    fn a_texture_that_keeps_failing_to_grow_is_held_for_a_while() {
        let mut h = HoldState::default();
        assert_eq!(h.now(0), (None, None));
        for fails in 1..FAILS {
            assert!(!h.failed(1, fails, 22 << 20, 0));
        }
        assert_eq!(h.now(0), (None, None));
        assert!(h.failed(1, FAILS, 22 << 20, 100));
        assert_eq!(h.now(100), (Some(1), None));
        // One at a time.
        assert!(!h.failed(2, FAILS + 5, 1 << 20, 200));
        // Another growing or leaving does not end it.
        h.fitted(2);
        h.left(2);
        assert_eq!(h.now(100 + HOLD_MS - 1), (Some(1), None));
        // Its time: ended, named once.
        assert_eq!(h.now(100 + HOLD_MS), (None, Some(1)));
        assert_eq!(h.now(100 + HOLD_MS), (None, None));
        // The next to fail its count: held; it grows, the hold ends.
        assert!(h.failed(2, FAILS, 1 << 20, 20_000));
        h.fitted(2);
        assert_eq!(h.now(20_001), (None, None));
        assert!(h.failed(3, FAILS, 1 << 20, 20_002));
        h.left(3);
        assert_eq!(h.now(20_003), (None, None));
        assert_eq!(h.counts, [3, 1, 1, 1]);
    }

    /// A texture whose hold ran out, named by a call that could not cool it,
    /// is named again by the next call, once.
    #[test]
    fn an_expired_hold_not_cooled_is_named_again() {
        let mut h = HoldState::default();
        assert!(h.failed(1, FAILS, 22 << 20, 0));
        assert_eq!(h.now(HOLD_MS), (None, Some(1)));
        h.cooling = Some(1);
        assert_eq!(h.now(HOLD_MS + 1), (None, Some(1)));
        assert_eq!(h.now(HOLD_MS + 2), (None, None));
    }

    /// The oldest by when it began to wait, its age and size; those 30 s
    /// old or more counted; none marked 0 counts.
    #[test]
    fn the_oldest_waiting_to_grow_is_found_with_its_age_and_size() {
        assert_eq!(oldest_of([], 50_000), None);
        assert_eq!(oldest_of([(0, 5)], 50_000), None);
        let waiting = [(40_000, 1 << 20), (5_000, 22 << 20), (19_000, 64 << 10), (0, 1)];
        assert_eq!(oldest_of(waiting, 50_000), Some((45_000, 22 << 20, 2)));
    }
}
