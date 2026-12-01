//! `VICTORY_HEAP_SKIP=1` (off by default): the pass over the heap's buffer
//! views (`crate::draw`'s `heap_buffer_pass`) keeps the range of a written
//! slot without finding its copy again (`descriptor::host::buffer_copy`) when
//! all of these hold, checked after the slot's host descriptor is made
//! (`HostHeap::mirror`, called for every slot as before):
//! - the slot still has a kept range: not forgotten for this pass's part of
//!   the round (`HeapRanges::forget_part`), not an all-slots pass (which
//!   clears the ranges and these records), not set to nothing by a draw's
//!   table (`copied_tabled`), a failed look or a view that went;
//! - the title's record in the slot (tag, entry, generation:
//!   `descriptor::record_at`) is the one that range was found from;
//! - the view `mirror` returned reads that very range (`buffer_range`, which
//!   is where `buffer_copy` takes its range from);
//! - the host slot shows the kept copy's buffer (`HostHeap::shows` is
//!   `Some(true)`): a slot remade onto another copy (made null and made
//!   again, a window cut again, a copy let go and made again, memory that
//!   only now has a copy) is looked at again.
//!
//! Whether the view is an unordered one is taken from the view `mirror`
//! returned, every time; it is never kept.
//!
//! VICTORY_HEAP_SKIP_VERIFY=1 (alone or with it): each slot that would be
//! kept is looked at anyway, what was found is used (the pass is as with both
//! off), and a found copy or range other than the kept one is counted and
//! logged. Keep `VICTORY_HEAP_SKIP` for play only after a verify drive shows
//! no mismatches.
//!
//! Why nothing that needs a refresh goes without: only the lookup is saved,
//! never a refresh. A kept slot gives exactly the (copy, from, to) the last
//! look found for the same record and range, shown by the same host buffer,
//! and the pass refreshes the kept ranges every frame as before. A kept copy
//! cannot be let go while it is kept (its `Arc` is held: `shadow::let_go_idle`
//! frees only copies held by the map alone). Textures are not touched: a
//! texture view has no buffer range, so its slot never has a kept range and is
//! never kept; the texture pass (`heap_textures`), slots held back or shown
//! as a small copy, the neutral stand-in, showing a new texture later and
//! eviction are as before, and every slot is still made by `mirror`.
//!
//! Its line follows the frame line's split of the preparing: slots looked at,
//! checked, mismatched and kept, the milliseconds looking (`mirror` and the
//! copies' lookups, on `victory-aside`) and of the whole pass, and those the
//! lists waited for it at their close. Counted with both switches off as well.
//!
//! Ported from another project / ("HEAP_SKIP (off): the
//! heap's buffer pass keeps a written slot's range when its record did not
//! change; HEAP_SKIP_VERIFY checks and logs mismatches", another project,
//! GPL-3.0; idea from Paradoxo321). The range and shown-buffer checks are
//! ours. Not set by any other switch.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// A title record's words: tag, entry, generation.
pub(crate) type Record = [u32; 3];

/// The records each slot's kept range was found from, by slot.
pub(crate) type Records = Vec<Option<Record>>;

fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `VICTORY_HEAP_SKIP=1`, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_HEAP_SKIP"))
}

/// `VICTORY_HEAP_SKIP_VERIFY=1`, read once.
pub(crate) fn verify() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_HEAP_SKIP_VERIFY"))
}

/// Whether the pass reads and keeps records at all.
pub(crate) fn checking() -> bool {
    on() || verify()
}

/// Whether a slot that may be kept is kept without a look.
pub(crate) fn skips() -> bool {
    on() && !verify()
}

/// What became of one slot of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// No look: a draw's table's, no record, no view.
    Nothing = 0,
    /// Its copy looked up, nothing kept to check against.
    Looked = 1,
    /// Kept without a look.
    Skipped = 2,
    /// Looked up anyway (verify), and the kept range was what was found.
    Checked = 3,
    /// Looked up anyway (verify), and something else was found.
    Mismatched = 4,
}

/// Since the last line: slots by [`Outcome`], then nanoseconds looking and
/// of the whole pass.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Per host heap (by its address, as the pass's ranges): the records.
static RECORDS: Mutex<Option<HashMap<usize, Records>>> = Mutex::new(None);

/// The records of heap `key` for a pass, out of the store; empty with both
/// switches off (nothing is locked). Put back with [`put`] while the pass
/// still holds its ranges.
pub(crate) fn take(key: usize) -> Records {
    if !checking() {
        return Records::new();
    }
    let mut all = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    all.get_or_insert_with(Default::default).remove(&key).unwrap_or_default()
}

pub(crate) fn put(key: usize, records: Records) {
    if !checking() {
        return;
    }
    let mut all = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    all.get_or_insert_with(Default::default).insert(key, records);
}

/// Heap `key` is gone (`draw::forget_heap_ranges`).
pub(crate) fn forget(key: usize) {
    let gone = RECORDS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|all| all.remove(&key));
    drop(gone);
}

/// Slot `slot` was looked at: the record its range was found from, if it has
/// one.
pub(crate) fn keep(records: &mut Records, slot: u32, record: Option<Record>) {
    let slot = slot as usize;
    if record.is_none() && slot >= records.len() {
        return;
    }
    if slot >= records.len() {
        records.resize(slot + 1, None);
    }
    records[slot] = record;
}

/// The record kept for `slot`.
pub(crate) fn kept_record(records: &Records, slot: u32) -> Option<Record> {
    records.get(slot as usize).copied().flatten()
}

/// The range a slot keeps without a look: `kept` (copy, from, to), if the
/// record it was found from (`stored`) is the one the slot holds now
/// (`record`), the view made now reads `range` (address, bytes) = from..to,
/// and the host slot shows the kept copy (`shows`, asked last, the dearest).
pub(crate) fn kept_if_same<'a, T>(
    stored: Option<Record>,
    record: Option<Record>,
    kept: Option<&'a (T, u64, u64)>,
    range: Option<(u64, u64)>,
    shows: impl FnOnce(&T) -> Option<bool>,
) -> Option<&'a (T, u64, u64)> {
    let (stored, record, kept, (address, len)) = (stored?, record?, kept?, range?);
    if stored != record || len == 0 || (address, address.checked_add(len)?) != (kept.1, kept.2) {
        return None;
    }
    (shows(&kept.0) == Some(true)).then_some(kept)
}

/// Whether a look found the very range that was kept.
pub(crate) fn same<T>(kept: &(Arc<T>, u64, u64), found: Option<&(Arc<T>, u64, u64)>) -> bool {
    found.is_some_and(|(copy, from, to)| Arc::ptr_eq(copy, &kept.0) && (*from, *to) == (kept.1, kept.2))
}

/// A verify look found something else for slot `index` (logged at the 1st,
/// 2nd, 4th, ... one): whether the host slot shows what was found.
pub(crate) fn mismatch(index: u32, shows_found: Option<bool>) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            n,
            index,
            ?shows_found,
            "VICTORY_HEAP_SKIP_VERIFY: a slot with the same record, range and shown copy would have kept a copy other than the one found"
        );
    }
}

/// One pass: its slots by [`Outcome`], and how long it looked and took.
pub(crate) fn count(outcomes: [u64; 5], looking: std::time::Duration, whole: std::time::Duration) {
    for (total, n) in COUNTS.iter().zip(outcomes) {
        if n > 0 {
            total.fetch_add(n, Ordering::Relaxed);
        }
    }
    COUNTS[5].fetch_add(looking.as_nanos() as u64, Ordering::Relaxed);
    COUNTS[6].fetch_add(whole.as_nanos() as u64, Ordering::Relaxed);
}

/// Its line, per frame, beside the frame line's split of the preparing.
pub(crate) fn line(frames: f64) {
    let n: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    // (With diagnostics their line takes these after this one.)
    #[cfg(feature = "diagnostics")]
    let waited = crate::host::aside::WAITED.load(Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let waited = crate::host::aside::WAITED.swap(0, Ordering::Relaxed);
    let state = |on: bool| if on { "on" } else { "off" };
    tracing::info!(
        "the heap's buffer pass per frame: slots looked {:.0} (checked against a kept range {:.0}, mismatches {:.0}), \
         skipped {:.0}, none {:.0}; {:.2} ms looking, {:.2} ms the whole pass, {:.2} ms waited for at the lists' close \
         (VICTORY_HEAP_SKIP is {}, VICTORY_HEAP_SKIP_VERIFY is {})",
        n[Outcome::Looked as usize] + n[Outcome::Checked as usize] + n[Outcome::Mismatched as usize],
        n[Outcome::Checked as usize] + n[Outcome::Mismatched as usize],
        n[Outcome::Mismatched as usize],
        n[Outcome::Skipped as usize],
        n[Outcome::Nothing as usize],
        n[5] / 1e6,
        n[6] / 1e6,
        waited as f64 / 1e3 / frames,
        state(on()),
        state(verify()),
    );
}

#[cfg(test)]
mod tests {
    use super::{Record, Records, keep, kept_if_same, kept_record, same};
    use std::sync::Arc;

    const R: Record = [7, 1, 2];
    /// A kept range of copy "S1": title bytes 16..48.
    const KEPT: (&str, u64, u64) = ("S1", 16, 48);
    const RANGE: Option<(u64, u64)> = Some((16, 32));

    fn shows_kept(copy: &&str) -> Option<bool> {
        Some(*copy == "S1")
    }

    #[test]
    fn the_same_record_range_and_shown_copy_is_kept() {
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), RANGE, shows_kept), Some(&KEPT));
    }

    #[test]
    fn a_changed_record_is_looked_at() {
        assert_eq!(kept_if_same(Some(R), Some([7, 1, 3]), Some(&KEPT), RANGE, shows_kept), None, "a new generation");
        assert_eq!(kept_if_same(Some(R), Some([7, 2, 2]), Some(&KEPT), RANGE, shows_kept), None, "another entry");
        assert_eq!(kept_if_same(Some(R), None, Some(&KEPT), RANGE, shows_kept), None, "no view any more");
        assert_eq!(kept_if_same(None, Some(R), Some(&KEPT), RANGE, shows_kept), None, "no record kept");
    }

    // (A range forgotten for the round, or by an all-slots pass: in
    // `draw::heap_range_tests`, which has the ranges.)

    #[test]
    fn a_slot_remade_onto_another_copy_or_null_is_looked_at() {
        let shows_s2 = |_: &&str| Some(false);
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), RANGE, shows_s2), None, "shows another copy");
        let null = |_: &&str| None;
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), RANGE, null), None, "the host slot shows nothing");
    }

    #[test]
    fn a_view_reading_another_range_is_looked_at() {
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), Some((16, 33)), shows_kept), None, "longer");
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), Some((0, 32)), shows_kept), None, "elsewhere");
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), Some((16, 0)), shows_kept), None, "empty");
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), None, shows_kept), None, "not a buffer view");
        assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), Some((u64::MAX, 2)), shows_kept), None, "past the end");
    }

    /// Texture slots are never kept, whatever their state (held for room or
    /// by the queue's backoff, a small copy under VICTORY_SMALL_WHEN_FULL,
    /// the neutral stand-in, waiting to show later, evicted): what keeps them
    /// out is that a texture view has no buffer range. The pass's kept range
    /// is what `buffer_copy` found, and `buffer_copy` takes its range from
    /// `buffer_range`; the skip asks `buffer_range` of the view `mirror` made
    /// again. So both must be `None` for every kind of texture view (the
    /// state lives in the resource and the host slot, never in the view),
    /// and with that `None` a slot is looked at even when something left a
    /// kept range in it, and its shown copy is not even asked. A buffer view
    /// beside them does have a range, so the test would notice
    /// `buffer_range` giving `None` for all views.
    #[test]
    fn a_texture_slot_is_never_skipped() {
        use crate::descriptor::View;
        use crate::descriptor::host::{buffer_copy, buffer_range};
        const TEXTURE_2D: u32 = 4;
        // 64x64 BC7 placed in memory no test and no title uses (a placed
        // texture's resource words: dimension 3, then width, height, ...).
        let at = 0x7fee_0000_0000u64;
        let mut placed_desc = [0u32; 16];
        (placed_desc[0], placed_desc[1], placed_desc[10], placed_desc[11]) = (98, TEXTURE_2D, at as u32, (at >> 32) as u32);
        let placed_texture = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        // A texture object (the title fills it: its host copy is not made).
        let texture = crate::resource::test_texture(4, 4, 42);
        let texture_view = Some([42, TEXTURE_2D, 5768, 0, 1, 0, 0, 0, 0, 0]);
        let views = [
            ("a placed texture", View::Placed(false, placed_texture, placed_desc)),
            ("a placed unordered texture", View::Placed(true, placed_texture, placed_desc)),
            ("a texture object with its own view", View::Shader(texture as usize, None)),
            ("a texture object's 2D view", View::Shader(texture as usize, texture_view)),
            ("a texture object's unordered view", View::Unordered(texture as usize, 0, texture_view)),
            ("no texture object", View::Shader(0, texture_view)),
        ];
        for (kind, view) in &views {
            assert_eq!(buffer_range(view), None, "{kind}: no buffer range");
            assert!(buffer_copy(view).is_none(), "{kind}: no buffer copy, so no kept range");
            for state in ["held for room", "a small copy (VICTORY_SMALL_WHEN_FULL)", "the neutral stand-in", "showing later", "evicted"] {
                let asked = std::cell::Cell::new(false);
                let shows = |_: &&str| {
                    asked.set(true);
                    Some(true)
                };
                // Even with a range left in the slot and the same record.
                assert_eq!(kept_if_same(Some(R), Some(R), Some(&KEPT), buffer_range(view), shows), None, "{kind}, {state}");
                assert!(!asked.get(), "{kind}, {state}: the shown copy is not even asked");
            }
        }
        crate::resource::test_release(texture);
        // A placed raw buffer view of 16 dwords at `at` does read a range.
        let mut buffer_desc = [0u32; 16];
        (buffer_desc[1], buffer_desc[6], buffer_desc[8]) = (1, 16, 1);
        (buffer_desc[10], buffer_desc[11]) = (at as u32, (at >> 32) as u32);
        let buffer = View::Placed(false, [1, 0, 0, 0, 64, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0], buffer_desc);
        assert_eq!(buffer_range(&buffer), Some((at, 64)), "a buffer view");
    }

    /// A draw's table's slot, or a look that found nothing, keeps no record:
    /// the next pass looks.
    #[test]
    fn a_slot_set_to_nothing_is_looked_at_next_time() {
        let mut records = Records::new();
        keep(&mut records, 4, Some(R));
        assert_eq!(kept_record(&records, 4), Some(R));
        keep(&mut records, 4, None);
        assert_eq!(kept_record(&records, 4), None);
        assert_eq!(kept_if_same(kept_record(&records, 4), Some(R), Some(&KEPT), RANGE, shows_kept), None);
        keep(&mut records, 99, None);
        assert_eq!(records.len(), 5, "nothing grows for nothing");
        assert_eq!(kept_record(&records, 1000), None, "past the end");
    }

    #[test]
    fn verify_tells_the_same_copy_from_another() {
        let s1 = Arc::new(1u8);
        let s2 = Arc::new(1u8);
        let kept = (s1.clone(), 16, 48);
        assert!(same(&kept, Some(&(s1.clone(), 16, 48))));
        assert!(!same(&kept, Some(&(s2, 16, 48))), "an equal but other copy");
        assert!(!same(&kept, Some(&(s1.clone(), 16, 49))), "another range");
        assert!(!same(&kept, None), "nothing found");
    }
}
