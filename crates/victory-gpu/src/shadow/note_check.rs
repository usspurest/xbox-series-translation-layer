//! `VICTORY_NOTE_TABLE=check` (off by default): a refresh check the exact
//! note table (`crate::note_table`) called clean is not answered by it; the
//! normal check runs ([`Shadow::nothing_new_in`]) and what it found is
//! compared with the table's answer. Where the normal check answers
//! "nothing new" the two agree, and nothing is read. Where it would go on
//! to read and compare the span, the span's bytes in title memory are
//! compared here with the copy's CPU side, before the refresh: bytes that
//! differ are a mismatch (the table would have kept the copy stale).
//!
//! Pages the copy holds on the card (`VICTORY_LAZY_COPYBACK`) are not
//! compared: the check of such a span is counted apart. Nothing here
//! changes what the copy holds or what the check answers.

use std::sync::atomic::Ordering;

use super::{PAGE, Shadow, is_lazy_held};
use crate::note_table::{Found, first_difference, found};

impl Shadow {
    /// The normal check of `[from, to)` (title addresses inside the copy)
    /// answered `same`; the table had called the span clean as of the
    /// copy's verified number `seq`.
    pub(super) fn note_table_checked(&self, from: usize, to: usize, same: bool, seq: u64) {
        let what = if same { Found::Unchanged } else { self.note_table_compare(from, to) };
        found(what, self.id, self.start, from, to, seq);
    }

    /// The span's bytes in title memory against the copy's CPU side.
    fn note_table_compare(&self, from: usize, to: usize) -> Found {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        if self.data.is_null() {
            return Found::NotCompared;
        }
        let start = self.start as usize;
        let base = start / PAGE;
        let has_deferred = self.deferred_count.load(Ordering::Acquire) > 0;
        TITLE.with_borrow_mut(|title| {
            let mut at = from;
            while at < to {
                let next = ((at / PAGE + 1) * PAGE).min(to);
                let idx = at / PAGE - base;
                if has_deferred && idx < self.lazy_state.len() && is_lazy_held(self.lazy_state[idx].load(Ordering::Acquire)) {
                    return Found::NotCompared;
                }
                title.resize(next - at, 0);
                // (Pages that are not there read as zeros, as a refresh reads them.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, next - at, false);
                // SAFETY: `[from, to)` lies inside the copy (`nothing_new_in`
                // cut it to the buffer), so these bytes are inside the
                // mapping of its CPU side; read only.
                let held = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), next - at) };
                if let Some(i) = first_difference(title, held) {
                    return Found::Read { bytes: to - from, differing: Some(at + i) };
                }
                at = next;
            }
            Found::Read { bytes: to - from, differing: None }
        })
    }
}
