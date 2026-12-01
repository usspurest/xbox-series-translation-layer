//! `VICTORY_NOTE_TABLE=1|check` (off by default): an exact table of the last
//! write noted on every 64 KiB page of title memory, asked where the
//! 4,096-bucket filter (`crate::watch::nothing_new_fast_in`) cannot answer.
//!
//! A copy's refresh check first asks whether anything was noted on the pages
//! of its span since the copy last proved the span unchanged (the copy's
//! verified span and its sequence number, `Shadow::nothing_new_in`). The
//! buckets answer that for spans of up to 128 pages, and pages 256 MiB apart
//! share a bucket: with some 7,000 pages noted a frame nearly every bucket is
//! bumped, and the check falls to the journal's walk under the copy's lock
//! and the journal's. The dry run of this table (`VICTORY_MORE_COUNTERS=1`,
//! its "note table (dry run)" line, run kf4 hybrid-20261201-004248, 12-01)
//! would have answered 29-33 % more of those checks clean in steady play and
//! 40-44 % late, when the refreshes grew from 8.2 to 23.3 ms a frame.
//!
//! With `=1` a check the table proves clean (no page of the span noted since
//! the copy's verified number) is answered "nothing new" there: no journal
//! walk, no lock, and no read or compare of the span's bytes. With `=check`
//! the answer is not taken: the normal check runs, and where it would go on
//! to read and compare the span, the span's bytes in title memory are
//! compared with the copy's; a span the table called clean whose bytes differ
//! is a mismatch, counted, the first 20 told (`crate::shadow`'s note check).
//!
//! What marks a page written (every path that changes title memory under a
//! copy, so far as this layer is told of it):
//!
//! - every note of the journal (`crate::watch`'s `Shard::note`, the one place
//!   the journal is written, beside the buckets' bump and before the entry):
//!   the title's writes found by the write watch or the guards at every
//!   asking, our own writes while a submission's asking stands
//!   (`crate::watch::wrote`), shader writes put in beside the guards
//!   (`crate::watch::landed_beside`), and the other addresses of the same
//!   pages;
//! - our own writes into title memory at their start and, for copies, at
//!   their end: the guards opened for a write (`crate::watch::writing`, its
//!   landings of shader writes, the runtime's kernel reads and DirectStorage
//!   requests, views written by the runtime), a copy of ours into title
//!   memory (`crate::watch::copying_to_title`) when it is done, and
//!   `crate::watch::wrote` also when no asking stands;
//! - the kernel's writes the runtime holds open (`crate::watch::kernel_writing`)
//!   when they end, and the writes the guards do not see once their bytes are
//!   there (`crate::watch::title_memory_written`: DirectStorage into physical
//!   pages, reads to plain addresses), whatever `VICTORY_PAGE_WRITES` says.
//!
//! The title's own writes (and those of the decompression and DMA the
//! runtime does on the CPU in its memory) are known only at the next asking,
//! as for the journal: the table claims clean only where the journal's own
//! walk would answer the same (the check asks it only for spans the
//! submission's asking covers, or blocks known by their guards), and never
//! where one of the marks above came after the copy's verified number.
//!
//! The table is fed only with the switch on. It answers only for verified
//! numbers taken after its feeding began, so a switch turned on later (no
//! toggle is built) cannot find a page clean that was written before.
//!
//! What it costs, on: two atomic maxima for each page noted or marked, and
//! for a check a load per page at the span's ends and per 64 pages (4 MiB)
//! between. The table is 16 MiB (pages 128 GiB apart share an entry, which
//! only makes the answer "written" more often). Off: one load of the mode
//! per note and per check that the buckets could not answer; no table.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

const PAGE: usize = crate::watch::PAGE;

/// Off (the default).
const OFF: u8 = 0;
/// `=1`: a span the table proves clean is not checked further.
const SKIP: u8 = 1;
/// `=check`: proved clean, checked as before, and the answers compared.
const CHECK: u8 = 2;
/// Not read yet.
const UNREAD: u8 = u8::MAX;

/// The mode, read once from `VICTORY_NOTE_TABLE`; kept in an atomic so that
/// a later toggle could change it.
static MODE: AtomicU8 = AtomicU8::new(UNREAD);

/// The first sequence number the table was fed for: verified numbers below
/// it are not answered (`u64::MAX`: not fed).
static FED_SINCE: AtomicU64 = AtomicU64::new(u64::MAX);

/// What `VICTORY_NOTE_TABLE`'s value asks for: unset or `0` off, `check`
/// compared, anything else on.
fn parse(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        None | Some("0") => OFF,
        Some(v) if v.eq_ignore_ascii_case("check") => CHECK,
        Some(_) => SKIP,
    }
}

#[cold]
fn read_mode() -> u8 {
    let mode = parse(std::env::var("VICTORY_NOTE_TABLE").ok().as_deref());
    match MODE.compare_exchange(UNREAD, mode, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            if mode != OFF {
                // After the mode: a note numbered past this one finds it on.
                FED_SINCE.store(crate::watch::take_note_seq(), Ordering::Release);
                tracing::info!(
                    "note table: an exact table of the last note of every 64 KiB page answers the refresh checks the \
                     buckets cannot (VICTORY_NOTE_TABLE={})",
                    if mode == CHECK { "check: nothing skipped, its answers compared" } else { "1" }
                );
            }
            mode
        }
        Err(now) => now,
    }
}

#[inline]
fn mode() -> u8 {
    match MODE.load(Ordering::Relaxed) {
        UNREAD => read_mode(),
        mode => mode,
    }
}

/// Whether the table answers checks with "nothing new" (`=1`).
#[inline]
pub(crate) fn skips() -> bool {
    mode() == SKIP
}

/// Pages a group of the table's second level spans (4 MiB).
const GROUP: usize = 64;

/// By page, the highest sequence number noted on it; by group of
/// [`GROUP`] pages, the highest of theirs. Entries are taken by the page's
/// number masked to the table's size: pages that share one only make it
/// answer "written" more often.
struct Table {
    pages: Box<[AtomicU64]>,
    groups: Box<[AtomicU64]>,
}

impl Table {
    /// A table of `pages` entries (a power of two, at least [`GROUP`]).
    fn new(pages: usize) -> Table {
        debug_assert!(pages.is_power_of_two() && pages >= GROUP);
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect::<Box<[AtomicU64]>>();
        Table { pages: zeros(pages), groups: zeros(pages / GROUP) }
    }

    fn page(&self, page: usize) -> &AtomicU64 {
        &self.pages[page & (self.pages.len() - 1)]
    }

    fn group(&self, page: usize) -> &AtomicU64 {
        &self.groups[(page / GROUP) & (self.groups.len() - 1)]
    }

    /// Page `page` noted with number `seq`.
    fn note(&self, page: usize, seq: u64) {
        self.page(page).fetch_max(seq, Ordering::Release);
        self.group(page).fetch_max(seq, Ordering::Release);
    }

    /// Whether no page of `[first, last)` was noted after `seq`.
    fn clean_since(&self, first: usize, last: usize, seq: u64) -> bool {
        let mut page = first;
        while page < last {
            if page.is_multiple_of(GROUP) && last - page >= GROUP {
                if self.group(page).load(Ordering::Acquire) > seq {
                    return false;
                }
                page += GROUP;
                continue;
            }
            if self.page(page).load(Ordering::Acquire) > seq {
                return false;
            }
            page += 1;
        }
        true
    }
}

/// Entries of the table (pages 128 GiB apart share one).
const PAGES: usize = 1 << 21;

/// The table, made at its first use (with the switch on).
fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| Table::new(PAGES))
}

/// `crate::watch`'s `Shard::note`: page `page` noted with sequence number
/// `seq` (before the journal's entry is made).
#[inline]
pub(crate) fn noted(page: usize, seq: u64) {
    if mode() != OFF {
        table().note(page, seq);
    }
}

/// Title memory `[at, at + len)` written, or about to be, where the journal
/// is not told at once: its pages are marked under a number of their own.
#[inline]
pub(crate) fn written(at: usize, len: usize) {
    if mode() != OFF && len > 0 {
        mark(at, len);
    }
}

/// Whether [`written`] marks anything (the switch is on).
#[inline]
pub(crate) fn on() -> bool {
    mode() != OFF
}

fn mark(at: usize, len: usize) {
    let seq = crate::watch::take_note_seq();
    let table = table();
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        table.note(page, seq);
    }
    COUNTS[MARKED].fetch_add(1, Ordering::Relaxed);
}

/// Since the last line: checks asked, answered clean, their bytes; with
/// `=check`, those the normal check also answered unchanged, those it went
/// on to read and compare (and their bytes), of them the ones whose bytes
/// were as the copy held them, the mismatches, and those not compared (pages
/// held on the card); marks of writes outside the journal.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const ASKED: usize = 0;
const CLEAN: usize = 1;
const CLEAN_BYTES: usize = 2;
const AGREED: usize = 3;
const COMPARED: usize = 4;
const COMPARED_BYTES: usize = 5;
const SAME_BYTES: usize = 6;
const MISMATCHES: usize = 7;
const NOT_COMPARED: usize = 8;
const MARKED: usize = 9;

/// Mismatches since the start (`=check`).
static MISMATCHES_ALL: AtomicU64 = AtomicU64::new(0);

/// A refresh check of pages `[first, last)` (`bytes` of the span) that the
/// buckets could not answer, the copy verified as of `seq`: whether the
/// table proves no page of it written since. `false` with the switch off.
#[inline]
pub(crate) fn clean_since(first: usize, last: usize, seq: u64, bytes: usize) -> bool {
    if mode() == OFF {
        return false;
    }
    answer(first, last, seq, bytes)
}

fn answer(first: usize, last: usize, seq: u64, bytes: usize) -> bool {
    COUNTS[ASKED].fetch_add(1, Ordering::Relaxed);
    if seq == 0 || seq < FED_SINCE.load(Ordering::Acquire) || !table().clean_since(first, last, seq) {
        return false;
    }
    COUNTS[CLEAN].fetch_add(1, Ordering::Relaxed);
    COUNTS[CLEAN_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
    true
}

/// `=check`: what the normal check found of a span the table called clean.
pub(crate) enum Found {
    /// Nothing new, without reading the span.
    Unchanged,
    /// It went on to read the span (`bytes`): the bytes were as the copy
    /// held them (`differing` none), or differed first at the title address
    /// `differing`.
    Read { bytes: usize, differing: Option<usize> },
    /// It went on to read the span, and pages of it were held on the card:
    /// not compared.
    NotCompared,
}

/// Counts what [`Found`] says of a span the table called clean; a mismatch
/// is told (the first 20): the copy `copy` (starting at `copy_start`), the
/// span `[from, to)`, its verified number `seq`.
pub(crate) fn found(found: Found, copy: u64, copy_start: u64, from: usize, to: usize, seq: u64) {
    match found {
        Found::Unchanged => {
            COUNTS[AGREED].fetch_add(1, Ordering::Relaxed);
        }
        Found::NotCompared => {
            COUNTS[NOT_COMPARED].fetch_add(1, Ordering::Relaxed);
        }
        Found::Read { bytes, differing } => {
            COUNTS[COMPARED].fetch_add(1, Ordering::Relaxed);
            COUNTS[COMPARED_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
            let Some(address) = differing else {
                COUNTS[SAME_BYTES].fetch_add(1, Ordering::Relaxed);
                return;
            };
            COUNTS[MISMATCHES].fetch_add(1, Ordering::Relaxed);
            let n = MISMATCHES_ALL.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 20 {
                tracing::warn!(
                    mismatch = n,
                    address = format_args!("{address:#x}"),
                    span = format_args!("{from:#x}..{to:#x}"),
                    copy,
                    copy_start = format_args!("{copy_start:#x}"),
                    verified = seq,
                    "note table MISMATCH: the table said the span was not written since the copy's verified number, and \
                     its bytes in title memory differ from the copy's (VICTORY_NOTE_TABLE=check)"
                );
            }
        }
    }
}

/// The first offset at which `title` and `held` differ.
pub(crate) fn first_difference(title: &[u8], held: &[u8]) -> Option<usize> {
    title.iter().zip(held).position(|(a, b)| a != b)
}

/// The frame the last line was at.
static LINE_FRAME: AtomicU64 = AtomicU64::new(0);

/// The line, every five seconds with the switch on.
pub(crate) fn line() {
    let mode = MODE.load(Ordering::Relaxed);
    if mode == OFF || mode == UNREAD {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(LINE_FRAME.swap(frame, Ordering::Relaxed)).max(1) as f64;
    let c = COUNTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let mb = |v: u64| v as f64 / 1048576.0;
    if mode == SKIP {
        tracing::info!(
            "note table (VICTORY_NOTE_TABLE=1), since the last line: {} checks the buckets could not answer, {} of them \
             answered clean by the table ({:.1} a frame), {:.1} MB of spans not walked, read or compared ({:.2} MB a frame); \
             {} writes marked outside the journal; mismatches not looked for (=check looks)",
            c[ASKED],
            c[CLEAN],
            c[CLEAN] as f64 / frames,
            mb(c[CLEAN_BYTES]),
            mb(c[CLEAN_BYTES]) / frames,
            c[MARKED],
        );
    } else {
        tracing::info!(
            "note table (VICTORY_NOTE_TABLE=check), since the last line: {} checks the buckets could not answer, {} of them \
             answered clean by the table ({:.1} a frame, {:.1} MB of spans the table would not walk, read or compare); of \
             those the normal check found {} unchanged without reading, read and compared {} ({:.1} MB the table would not \
             have compared): {} with the bytes as the copy held them, {} MISMATCHES ({} since the start); {} not compared \
             (pages held on the card); {} writes marked outside the journal",
            c[ASKED],
            c[CLEAN],
            c[CLEAN] as f64 / frames,
            mb(c[CLEAN_BYTES]),
            c[AGREED],
            c[COMPARED],
            mb(c[COMPARED_BYTES]),
            c[SAME_BYTES],
            c[MISMATCHES],
            MISMATCHES_ALL.load(Ordering::Relaxed),
            c[NOT_COMPARED],
            c[MARKED],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_value_picks_the_mode() {
        assert_eq!(parse(None), OFF);
        assert_eq!(parse(Some("0")), OFF);
        assert_eq!(parse(Some("1")), SKIP);
        assert_eq!(parse(Some("check")), CHECK);
        assert_eq!(parse(Some(" Check ")), CHECK);
    }

    /// A page noted after the number makes the span written; at or before,
    /// not; pages outside the span do not count.
    #[test]
    fn a_page_noted_after_the_number_makes_the_span_written() {
        let t = Table::new(1 << 12);
        t.note(10, 5);
        assert!(t.clean_since(8, 12, 5));
        assert!(!t.clean_since(8, 12, 4));
        assert!(t.clean_since(11, 20, 0));
        assert!(t.clean_since(0, 10, 0));
        assert!(!t.clean_since(10, 11, 0));
    }

    /// A long span is asked by groups in the middle and by pages at the ends,
    /// and a note anywhere in it is found.
    #[test]
    fn a_note_anywhere_in_a_long_span_is_found() {
        let t = Table::new(1 << 12);
        let (first, last) = (37, 37 + 5 * GROUP + 11);
        assert!(t.clean_since(first, last, 0));
        for page in [first, first + 26, 64, 64 + GROUP, 3 * GROUP + 5, last - 1] {
            let t = Table::new(1 << 12);
            t.note(page, 9);
            assert!(!t.clean_since(first, last, 8), "page {page}");
            assert!(t.clean_since(first, last, 9), "page {page}");
        }
        // Next to the span, in a group it shares: whole groups only are
        // asked by group, so the span stays clean.
        let t = Table::new(1 << 12);
        t.note(first - 1, 9);
        t.note(last, 9);
        assert!(t.clean_since(first, last, 8));
    }

    /// Pages that share an entry make each other written, never clean.
    #[test]
    fn pages_that_share_an_entry_only_make_it_written() {
        let t = Table::new(1 << 12);
        t.note(5 + (1 << 12), 7);
        assert!(!t.clean_since(5, 6, 6));
        t.note(5, 3);
        assert!(!t.clean_since(5, 6, 6));
    }

    #[test]
    fn the_first_difference_is_found() {
        assert_eq!(first_difference(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(first_difference(&[1, 2, 3], &[1, 9, 3]), Some(1));
    }
}
