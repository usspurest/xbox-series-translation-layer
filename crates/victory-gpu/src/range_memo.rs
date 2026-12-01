//! A copy's memo of the ranges it took whole (`VICTORY_RANGE_MEMO=1`; off by
//! default): more of them than the last one and the longest
//! (`CopiedPages::ranged` in `crate::shadow`), a slot each in a small table of
//! its own picked by the hash of the range's ends ([`slot`]), so that a range
//! asked for again in the next submission, or the next frame, is known as
//! taken whole although other ranges of the copy were taken in between.
//!
//! Ported from upstream another project ("Copies remember the ranges
//! they took whole in a memo of their own") and 7ada6b27 ("Range memo: its
//! saved count only in diagnostics builds"), both by another project;
//! GPL-3.0-or-later like the rest of this crate. Upstream has it on unless
//! `VICTORY_RANGE_MEMO=0`; here it is off unless the switch is set (and not
//! `0`), and with it off a copy's memo is empty and nothing changes.
//!
//! Why (upstream's drive of 2026-11-30): a page of 64 KiB that no refresh
//! holds whole is never noted in a copy's `copied` (a page held in part
//! "stays stale for the rest"), so a page of one of the title's big buffers
//! whose draws each read a few KB of it is copied again at every refresh,
//! written or not, unless the range is one of the two `ranged` slots; with
//! hundreds of ranges of a copy in a submission those two are taken by others
//! long before the same range is asked for again. Some 60 MB a frame were
//! read from title memory, compared, and found as they were.
//!
//! The memo says what the two slots say, with the same proof: the range was
//! taken whole after that asking, and a page of it written since (an asking's
//! note above it) is copied again as before. A slot taken by another range
//! only forgets, which copies as before. The longest-range slot already lives
//! for as long as no longer range comes, so a long-lived note is nothing new;
//! where this tree takes a copy's notes back (another copy's deferred pages
//! flushed over it, `Shadow::update_free`) the memo is emptied with the slots.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::watch::PAGE;

/// Whether new copies have a memo (`VICTORY_RANGE_MEMO=1`; off by default).
/// Read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_RANGE_MEMO"))
}

/// Slots of a copy's memo: 64 of 24 bytes (upstream: some 7 MB for the 4,565
/// host copies of its drive). Copies of one 4 KiB page or less have none.
pub(crate) const SLOTS: usize = 64;

/// The slots of a memo for a copy of `len` bytes: [`SLOTS`] with the switch
/// on and more than 4 KiB, none otherwise.
pub(crate) fn slots_for(len: u64) -> usize {
    if on() && len > 4096 { SLOTS } else { 0 }
}

/// The memo's slot of `[from, to)` among `slots` (a power of two, or 0).
pub(crate) fn slot(from: usize, to: usize, slots: usize) -> usize {
    if slots == 0 {
        return 0;
    }
    let h = (from as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (to as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((h ^ (h >> 29)) as usize) & (slots - 1)
}

/// Since the last frame-rate line, what the memo saved: looks found to need
/// nothing only by it (diagnostics builds only, and at least: those the two
/// slots knew nothing of), their bytes, and bytes of refreshes that did copy
/// something that it kept from being read again.
pub(crate) static SAVED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Bytes of `[from, to)` that a refresh keeps from copying with `ranged`
/// (the slots and the memo) and would have copied with `slots` (the two slots
/// alone): pages from `base` on noted in `at`, `written` the last writes by
/// page, in page order, as `CopiedPages::plan_stale_runs` takes them.
pub(crate) fn kept(at: &[u64], base: usize, from: usize, to: usize, slots: u64, ranged: u64, written: &[(usize, u64)]) -> usize {
    if ranged <= slots || from >= to {
        return 0;
    }
    let (first, last) = (from / PAGE, (to - 1) / PAGE);
    let mut w = written.partition_point(|&(p, _)| p < first);
    let mut bytes = 0;
    for page in first..=last {
        while w < written.len() && written[w].0 < page {
            w += 1;
        }
        let write = if w < written.len() && written[w].0 == page { written[w].1 } else { 0 };
        let Some(&cur) = page.checked_sub(base).and_then(|i| at.get(i)) else {
            continue;
        };
        let (taken, without) = (cur.max(ranged), cur.max(slots));
        if taken != 0 && write <= taken && (without == 0 || write > without) {
            bytes += ((page + 1) * PAGE).min(to) - (page * PAGE).max(from);
        }
    }
    bytes
}

/// Counts a refresh's [`kept`] bytes.
pub(crate) fn note_kept(bytes: usize) {
    if bytes != 0 {
        SAVED[2].fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

/// Counts a look that found `[from, to)` as it was only by the memo.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_look(from: usize, to: usize) {
    SAVED[0].fetch_add(1, Ordering::Relaxed);
    SAVED[1].fetch_add((to - from) as u64, Ordering::Relaxed);
}

/// The frame-rate line's companion: what the memo saved, per frame, since the
/// last one (nothing said while it saved nothing). The proof of its saving is
/// this line's MB beside the frame line's "copies ... MB".
pub(crate) fn say(frames: f64) {
    let [looks, look_bytes, kept] = [0, 1, 2].map(|i| SAVED[i].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    if looks != 0.0 || kept != 0.0 {
        tracing::info!(
            "ranges of copies known as taken whole by the memo alone, per frame (VICTORY_RANGE_MEMO=1): {looks:.0} \
             looks found to need nothing ({:.1} MB not read again; diagnostics builds only), {:.1} MB more left out \
             of refreshes that copied",
            look_bytes / 1e6,
            kept / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{PAGE, SLOTS, kept, slot};

    #[test]
    fn slots_lie_in_the_table() {
        assert_eq!(slot(5, 9, 0), 0);
        for (from, to) in [(0, 1), (PAGE, 3 * PAGE + 17), (usize::MAX - 1, usize::MAX)] {
            assert!(slot(from, to, SLOTS) < SLOTS);
        }
    }

    #[test]
    fn kept_counts_only_what_the_slots_alone_would_copy() {
        let base = 0x10;
        let from = base * PAGE + 100;
        let to = (base + 3) * PAGE - 50;
        // Page 0 never noted, page 1 noted at 4, page 2 noted at 9.
        let at = [0, 4, 9];
        // Nothing better than the slots: nothing kept.
        assert_eq!(kept(&at, base, from, to, 6, 6, &[]), 0);
        // Slots know nothing, the memo says 6, no writes: page 0 kept (pages
        // 1 and 2 were noted already, nothing to copy either way).
        assert_eq!(kept(&at, base, from, to, 0, 6, &[]), PAGE - 100);
        // A write at 7 on page 1 is above the memo: copied either way.
        assert_eq!(kept(&at, base, from, to, 0, 6, &[(base + 1, 7)]), PAGE - 100);
        // The slots say 3, a write at 5 on page 0: only the memo holds it.
        assert_eq!(kept(&at, base, from, to, 3, 6, &[(base, 5)]), PAGE - 100);
    }
}
