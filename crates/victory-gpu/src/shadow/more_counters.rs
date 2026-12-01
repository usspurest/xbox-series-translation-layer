//! `VICTORY_MORE_COUNTERS=1` (off by default): counters and log lines only.
//! Nothing they count behaves otherwise, and with the switch unset every hook
//! returns at its first test.
//!
//! Every five seconds, beside the texture lines (`crate::resource::card_breakdown`):
//!
//! - **refreshes by source**: the bytes buffer copies took from title memory
//!   ([`super::Shadow::update`]), split by what noted their pages written
//!   since the copy last took them: our own writes into title memory
//!   (`crate::watch::wrote`: the title's buffer copies done at submission),
//!   landings of shader writes (`crate::watch::landing`,
//!   `crate::watch::landed_beside`), the title (every other note: the write
//!   watch and the guards), pages the copy never took before, and memory
//!   that is not watched (copied whole). Of all of them, the bytes of pages
//!   another copy had taken already in the same frame (the same title
//!   memory in several copies: windows over the same pages, a buffer inside
//!   another);
//! - **a dry run of an exact per-page note table**: of the checks the
//!   4,096-bucket filter answers (`crate::watch::nothing_new_fast_in`), how
//!   many it answered clean, and how many a table of the last note of every
//!   page would have (no collisions, no 128-page limit);
//! - **the ray builder's buffers**: refreshes, bytes and milliseconds of the
//!   copies by address (`super::by_address`: the arenas and their directory)
//!   and of the title buffers numbered for shaders that read by address
//!   (`crate::memory`);
//! - **what holds windows and what was let go** (the diagnostics build's
//!   memory line, `crate::copystat`, which a release build has not), and
//!   **Ray Reconstruction's own estimate of its card memory**
//!   (`crate::streamline::rr_vram`).
//!
//! What the counters cost: the split by source is kept on every call, in
//! tables of atomics by 64 KiB page with no lock (a few atomic operations a
//! page: no map, nothing the recording threads and the submit thread queue
//! on). The timing and the exact table's scans are done on one call in
//! `VICTORY_MORE_COUNTERS_EVERY` (default 100) of each thread, and scaled;
//! the line says how long the counters' own work took a frame, by the same
//! sampling, so the cost can be read against the frame lines of a run
//! without the switch. The knob changes how often that work is measured and
//! how often the exact table is scanned, not the split's own work.
//!
//! shortcut: a page counts by the last note of each source; a page our own
//! write and the title both wrote between two takes counts as ours.
//! shortcut: the tables hold [`TAG_PAGES`] pages; pages 128 GiB apart share
//! an entry, and copies whose numbers are 2^24 apart are told as one.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use super::{PAGE, Shadow};

/// `VICTORY_MORE_COUNTERS=1`, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_MORE_COUNTERS"))
}

/// One call in so many of each thread is timed (and the table scanned):
/// `VICTORY_MORE_COUNTERS_EVERY`, default 100, at least 1.
fn every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_MORE_COUNTERS_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(100)
            .max(1)
    })
}

thread_local! {
    /// This thread's calls of the hooks, for the sampling.
    static TICK: Cell<u64> = const { Cell::new(0) };
}

/// Whether this call is the sampled one of its thread.
fn sampled() -> bool {
    TICK.with(|t| {
        let n = t.get().wrapping_add(1);
        t.set(n);
        n % every() == 0
    })
}

/// The counters' own work, measured on sampled calls and scaled: nanoseconds,
/// and calls (sampled ones times the sampling).
static OWN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A sampled call's time, begun.
fn begin() -> Option<Instant> {
    sampled().then(Instant::now)
}

/// A sampled call's time, ended and counted.
fn end(began: Option<Instant>) {
    if let Some(began) = began {
        let every = every();
        OWN[0].fetch_add((began.elapsed().as_nanos() as u64).saturating_mul(every), Relaxed);
        OWN[1].fetch_add(every, Relaxed);
    }
}

/// What noted a page a refresh took.
#[derive(Clone, Copy)]
enum Source {
    Title = 0,
    Own = 1,
    Landing = 2,
    First = 3,
    Unwatched = 4,
}

/// Since the last line: bytes taken by source ([`Source`]); then of all of
/// them the bytes and the pages another copy had taken in the same frame.
static BYTES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Pages the tables of notes and takes hold (a power of two).
const TAG_PAGES: usize = 1 << 21;

/// A table of [`TAG_PAGES`] atomics, made at its first use (with the switch).
fn table(cell: &'static OnceLock<Box<[AtomicU64]>>) -> &'static [AtomicU64] {
    cell.get_or_init(|| (0..TAG_PAGES).map(|_| AtomicU64::new(0)).collect())
}

/// By 64 KiB page, the asking number of its last note by our own writes
/// (kind 0) and by a landing (kind 1).
fn tags(kind: usize) -> &'static [AtomicU64] {
    static TAGS: [OnceLock<Box<[AtomicU64]>>; 2] = [OnceLock::new(), OnceLock::new()];
    table(&TAGS[kind])
}

/// By 64 KiB page, the copy that took it last and in what frame: the frame
/// above the low 24 bits, the copy's number in them.
fn seen() -> &'static [AtomicU64] {
    static SEEN: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    table(&SEEN)
}

/// `[at, at + len)` of title memory was noted written by `kind` (0: our own
/// write, 1: a landing) with asking number `number`.
fn tag(at: usize, len: usize, kind: usize, number: u64) {
    if len == 0 {
        return;
    }
    let began = begin();
    let table = tags(kind);
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        table[page & (TAG_PAGES - 1)].fetch_max(number, Relaxed);
    }
    end(began);
}

/// `crate::watch::wrote`: our own write of `[at, at + len)`, noted with
/// asking `number`.
pub(crate) fn own_wrote(at: usize, len: usize, number: u64) {
    if on() {
        tag(at, len, 0, number);
    }
}

/// `crate::watch::landing`, `crate::watch::landed_beside`: shader writes
/// went into `[at, at + len)`; a copy that took it before asking `number`
/// takes it again for them.
pub(crate) fn landed(at: usize, len: usize, number: u64) {
    if on() {
        tag(at, len, 1, number);
    }
}

/// What [`seen`] holds for copy `id` taking a page in frame `frame`.
fn seen_mark(frame: u64, id: u64) -> u64 {
    frame << 24 | (id & 0xFF_FFFF)
}

/// Whether a page whose [`seen`] entry was `was` had been taken in frame
/// `frame` by a copy other than `id`.
fn taken_by_another(was: u64, frame: u64, id: u64) -> bool {
    was != 0 && was >> 24 == frame & ((1 << 40) - 1) && was & 0xFF_FFFF != id & 0xFF_FFFF
}

/// Adds `bytes` of page `page` to `source`, and to the aliases if another
/// copy took the page this frame (`frame`).
fn count_page(frame: u64, id: u64, page: usize, bytes: u64, source: Source) {
    BYTES[source as usize].fetch_add(bytes, Relaxed);
    let was = seen()[page & (TAG_PAGES - 1)].swap(seen_mark(frame, id), Relaxed);
    if taken_by_another(was, frame, id) {
        BYTES[5].fetch_add(bytes, Relaxed);
        BYTES[6].fetch_add(1, Relaxed);
    }
}

/// [`Shadow::copy_stale`]'s runs (`from`, `to`, taken before), as they are
/// taken (narrowed to the parts of pages written, `super::by_parts`);
/// `again_at`: by page in page order, the asking that last took each page
/// taken before.
pub(super) fn taken(shadow: &Shadow, runs: &[(usize, usize, bool)], again_at: &[(usize, u64)]) {
    if !on() || runs.is_empty() {
        return;
    }
    let began = begin();
    let frame = crate::frame::current();
    let [own, landings] = [tags(0), tags(1)];
    for &(from, to, known) in runs {
        let mut at = from;
        while at < to {
            let page = at / PAGE;
            let next = ((page + 1) * PAGE).min(to);
            let bytes = (next - at) as u64;
            let taken = if known {
                again_at.binary_search_by_key(&page, |a| a.0).map_or(0, |i| again_at[i].1)
            } else {
                0
            };
            let source = if !known || taken == 0 {
                Source::First
            } else if landings[page & (TAG_PAGES - 1)].load(Relaxed) > taken {
                Source::Landing
            } else if own[page & (TAG_PAGES - 1)].load(Relaxed) > taken {
                Source::Own
            } else {
                Source::Title
            };
            count_page(frame, shadow.id, page, bytes, source);
            at = next;
        }
    }
    end(began);
}

/// [`Shadow::update_free`] copied `[from, to)` whole (the memory is not
/// watched): the part within the copy, less the pages it left deferred
/// (`super::lazy`'s `copy_unwatched_skipping_deferred`), as it copied them.
pub(super) fn whole(shadow: &Shadow, from: usize, to: usize) {
    if !on() {
        return;
    }
    let (start, end_at) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
    let (from, to) = (from.max(start), to.min(end_at));
    if from >= to {
        return;
    }
    let began = begin();
    let frame = crate::frame::current();
    let deferred = shadow.deferred_count.load(std::sync::atomic::Ordering::Acquire) > 0;
    let base = start / PAGE;
    let mut at = from;
    while at < to {
        let page = at / PAGE;
        let next = ((page + 1) * PAGE).min(to);
        let idx = page - base;
        let skipped = deferred
            && idx < shadow.lazy_state.len()
            && super::is_lazy_held(shadow.lazy_state[idx].load(std::sync::atomic::Ordering::Acquire));
        if !skipped {
            count_page(frame, shadow.id, page, (next - at) as u64, Source::Unwatched);
        }
        at = next;
    }
    end(began);
}

/// The ray builder's copies, by kind: 1 by address (`super::by_address`),
/// 2 a title buffer numbered for shaders that read by address.
pub(super) const BY_ADDRESS: u8 = 1;
const NUMBERED: u8 = 2;

/// `crate::memory`: `shadow` was given a number for shaders that read by
/// address (a copy by address keeps its kind).
pub(crate) fn numbered(shadow: &Shadow) {
    if on() {
        let _ = shadow.bvh.compare_exchange(0, NUMBERED, Relaxed, Relaxed);
    }
}

/// Since the last line, by kind less one: refreshes, bytes taken, microseconds.
static BVH: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

/// `crate::host`'s timed refresh of `shadow`: `copied` bytes taken in `us`.
pub(crate) fn refreshed(shadow: &Shadow, copied: usize, us: u64) {
    if !on() {
        return;
    }
    let kind = shadow.bvh.load(Relaxed);
    if kind == 0 {
        return;
    }
    let n = &BVH[usize::from(kind - 1)];
    n[0].fetch_add(1, Relaxed);
    n[1].fetch_add(copied as u64, Relaxed);
    n[2].fetch_add(us, Relaxed);
}

/// Pages the exact table holds (a power of two; pages 256 GiB apart share
/// an entry).
const EXACT_PAGES: usize = 1 << 22;

/// The exact table: by page, the sequence number of its last note.
fn exact() -> &'static [AtomicU64] {
    static TABLE: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    TABLE.get_or_init(|| (0..EXACT_PAGES).map(|_| AtomicU64::new(0)).collect())
}

/// `crate::watch`'s note of page `page` (64 KiB) with sequence number `seq`.
pub(crate) fn noted(page: usize, seq: u64) {
    if on() {
        exact()[page & (EXACT_PAGES - 1)].fetch_max(seq, Relaxed);
    }
}

/// Since the last line: checks the bucket filter was asked with a verified
/// span, those it answered clean, the checks the exact table was scanned for,
/// those it found clean, and of those the ones the buckets did not answer.
static CHECKS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `crate::watch::nothing_new_fast_in`: pages `[first, last)`, verified as of
/// `verified_seq`; `clean`: what the buckets answered.
pub(crate) fn checked(first: usize, last: usize, verified_seq: u64, clean: bool) {
    if !on() {
        return;
    }
    CHECKS[0].fetch_add(1, Relaxed);
    if clean {
        CHECKS[1].fetch_add(1, Relaxed);
    }
    let began = begin();
    if began.is_none() {
        return;
    }
    let table = exact();
    let exact_clean = (first..last).all(|page| table[page & (EXACT_PAGES - 1)].load(Relaxed) <= verified_seq);
    CHECKS[2].fetch_add(1, Relaxed);
    if exact_clean {
        CHECKS[3].fetch_add(1, Relaxed);
        if !clean {
            CHECKS[4].fetch_add(1, Relaxed);
        }
    }
    end(began);
}

/// The frame the last line was at.
static LINE_FRAME: AtomicU64 = AtomicU64::new(0);

/// The lines, every five seconds with the switch.
pub(crate) fn line() {
    if !on() {
        return;
    }
    let mb = |v: u64, frames: f64| v as f64 / frames / 1048576.0;
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(LINE_FRAME.swap(frame, Relaxed)).max(1) as f64;
    let b = BYTES.each_ref().map(|n| n.swap(0, Relaxed));
    let c = CHECKS.each_ref().map(|n| n.swap(0, Relaxed));
    let bvh = BVH.each_ref().map(|k| k.each_ref().map(|n| n.swap(0, Relaxed)));
    let own = OWN.each_ref().map(|n| n.swap(0, Relaxed));
    // The exact table's clean answers, from the sampled scans.
    let exact_clean = if c[2] > 0 { c[0] as f64 * c[3] as f64 / c[2] as f64 } else { 0.0 };
    let exact_more = if c[2] > 0 { c[0] as f64 * c[4] as f64 / c[2] as f64 } else { 0.0 };
    tracing::info!(
        "refreshes of buffer copies per frame, by what noted the pages (VICTORY_MORE_COUNTERS=1): {:.1} MB taken from title \
         memory; the title's writes (the write watch and the guards) {:.1} MB, our own writes into title memory {:.1} MB, \
         landings of shader writes {:.1} MB, pages the copy never took before {:.1} MB, memory not watched (copied whole) \
         {:.1} MB; of all of it {:.1} MB ({:.0} pages of 64 KiB) another copy had taken already in the frame (the same title \
         memory in several copies)",
        mb(b[..5].iter().sum(), frames),
        mb(b[0], frames),
        mb(b[1], frames),
        mb(b[2], frames),
        mb(b[3], frames),
        mb(b[4], frames),
        mb(b[5], frames),
        b[6] as f64 / frames,
    );
    tracing::info!(
        "note table (dry run, VICTORY_MORE_COUNTERS=1), per frame: the bucket filter was asked {:.0} checks with a verified span \
         and answered {:.0} of them clean; an exact per-page table would answer {:.0} of them clean ({:.0} more than the buckets; \
         from {} scans, 1 in {} of each thread's calls). The ray builder's buffers per frame: copies by address (arenas and \
         their directory) {:.1} refreshes, {:.1} MB taken, {:.2} ms; title buffers numbered for shaders that read by address \
         {:.1} refreshes, {:.1} MB taken, {:.2} ms. The counters' own work: {:.3} ms a frame in {:.0} calls (timed in 1 of {})",
        c[0] as f64 / frames,
        c[1] as f64 / frames,
        exact_clean / frames,
        exact_more / frames,
        c[2],
        every(),
        bvh[0][0] as f64 / frames,
        mb(bvh[0][1], frames),
        bvh[0][2] as f64 / frames / 1000.0,
        bvh[1][0] as f64 / frames,
        mb(bvh[1][1], frames),
        bvh[1][2] as f64 / frames / 1000.0,
        own[0] as f64 / frames / 1e6,
        own[1] as f64 / frames,
        every(),
    );
    let window = super::window_use();
    let windows = super::windows();
    let stagings = crate::texture::let_go();
    let whole = |v: u64| v >> 20;
    tracing::info!(
        "memory, what holds it (VICTORY_MORE_COUNTERS=1): windows outside buffers (grid {} KiB): {} MB of their pages ever \
         copied, {} shown by descriptor slots {} MB, {} held by lists or the pass over the heap {} MB, {} asked for without a \
         length {} MB; memory let go since the start: {} windows outside buffers {} MB, {} staging buffers {} MB; of the \
         windows alive, {} MB lie between the lowest and highest address asked for in each; Ray Reconstruction's own \
         estimate of its card memory: {}",
        window[7] >> 10,
        whole(window[0]),
        window[1],
        whole(window[2]),
        window[3],
        whole(window[4]),
        window[5],
        whole(window[6]),
        windows[0],
        whole(windows[1]),
        stagings[0],
        whole(stagings[1]),
        whole(windows[2]),
        crate::streamline::rr_vram().map_or_else(|| "not known (not running)".to_string(), |b| format!("{} MB", b >> 20)),
    );
}

/// For the card breakdown line: what the layer counts of its own in the
/// card's memory besides host textures and their blocks: title buffers'
/// copies on the card with their twins and hashes, windows on the card
/// (card sides and mapped ones, less title memory by address where they
/// count it), mapped small buffers, title memory by address on the card,
/// and the pool of host bottom levels; in bytes.
pub(crate) fn card_counted() -> [u64; 5] {
    let by_address = super::by_address_counts();
    let mut windows = super::WINDOW_CARD_BYTES.load(Relaxed) + super::WINDOW_MAPPED_BYTES.load(Relaxed);
    if !super::window_bytes::exact() {
        windows = windows.saturating_sub(by_address[1] + by_address[3]);
    }
    [
        super::CARD_BYTES[0].load(Relaxed) + super::CARD_BYTES[1].load(Relaxed),
        windows,
        super::BUFFER_MAPPED_BYTES.load(Relaxed),
        by_address[1],
        crate::guide::bottom_pool_bytes(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page taken by another copy in the same frame is an alias; by the
    /// same copy, in another frame, or never before, not.
    #[test]
    fn a_page_another_copy_took_this_frame_is_told() {
        let mark = seen_mark(500, 7);
        assert!(taken_by_another(mark, 500, 8));
        assert!(!taken_by_another(mark, 500, 7));
        assert!(!taken_by_another(mark, 501, 8));
        assert!(!taken_by_another(0, 0, 8));
    }
}
