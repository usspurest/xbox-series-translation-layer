//! `VICTORY_MEMORY_OURS_CACHE=1` (read once; off by default): the pages
//! [`super::Memory::possible`] found to be the title's GPU memory are kept
//! for the rest of the frame, beside those it turned down (`refused`), and
//! cleared with them at the frame's first call of [`super::ready`]. A page
//! is then put to the write watch at most once a frame.
//!
//! Each question to the watch takes `Asking::hold` on the page, which waits
//! while the submitting thread holds them all for its submission's asking;
//! it is asked under `MEMORY`, so the other recording threads wait behind
//! it. In the city's builder surge (450 to 580 builder dispatches a frame,
//! 8 recording threads) they wait up to 23 ms a frame for `MEMORY` and hold
//! it 26 to 27 ms summed, 16 to 25 ms of it page work; the builder names
//! the same pages list after list, and only the pages turned down were
//! kept.
//!
//! What is kept is what was answered: the page is committed and watched.
//! Title memory let go within the frame is found as before, when the page is
//! brought (it reads as zeros) and at the next frame's look.
//!
//! At most [`KEEP`] pages a frame are kept (about 1 MB of set); past that a
//! page is asked as before. The set keeps its room from frame to frame: no
//! allocation once it has grown.
//!
//! Off: nothing kept, nothing counted, no line.

use std::collections::HashSet;
use std::sync::OnceLock;

/// `VICTORY_MEMORY_OURS_CACHE`, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_MEMORY_OURS_CACHE");
        if on {
            tracing::info!(
                "title memory by address: the pages found to be the title's are kept for the frame, asked of the write watch once \
                 (VICTORY_MEMORY_OURS_CACHE=1)"
            );
        }
        on
    })
}

/// The most pages kept in a frame.
const KEEP: usize = 1 << 16;

/// The pages found to be the title's this frame, under `MEMORY`.
#[derive(Default)]
pub(super) struct Ours {
    pages: HashSet<u64>,
    /// Since the line: questions answered from the set; pages asked and
    /// kept; pages asked and not kept for want of room; the most pages kept
    /// in a frame.
    counts: [u64; 4],
}

impl Ours {
    /// Whether `page` was found to be the title's this frame (always false
    /// off).
    pub(super) fn knows(&mut self, page: u64) -> bool {
        on() && self.known(page)
    }

    /// `page` was asked and found to be the title's.
    pub(super) fn found(&mut self, page: u64) {
        if on() {
            self.keep(page);
        }
    }

    /// A new frame.
    pub(super) fn clear(&mut self) {
        if on() {
            self.turn();
        }
    }

    /// With the memory line, if on: what the set answered, over `frames`.
    pub(super) fn line(&mut self, frames: f64) {
        if !on() {
            return;
        }
        let n = std::mem::take(&mut self.counts);
        tracing::info!(
            "title memory by address, pages found to be the title's kept for the frame (VICTORY_MEMORY_OURS_CACHE=1): per frame              {:.1} questions answered from them, {:.1} pages asked of the write watch and kept, {:.1} asked and not kept (over {KEEP});              at most {} kept in a frame",
            n[0] as f64 / frames,
            n[1] as f64 / frames,
            n[2] as f64 / frames,
            n[3]
        );
    }

    fn known(&mut self, page: u64) -> bool {
        let known = self.pages.contains(&page);
        if known {
            self.counts[0] += 1;
        }
        known
    }

    fn keep(&mut self, page: u64) {
        if self.pages.len() < KEEP {
            self.pages.insert(page);
            self.counts[1] += 1;
        } else {
            self.counts[2] += 1;
        }
    }

    fn turn(&mut self) {
        self.counts[3] = self.counts[3].max(self.pages.len() as u64);
        self.pages.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_found_is_known_until_the_frame_turns() {
        let mut ours = Ours::default();
        assert!(!ours.known(0x2_0000));
        ours.keep(0x2_0000);
        assert!(ours.known(0x2_0000));
        assert!(!ours.known(0x2_0001));
        ours.turn();
        assert!(!ours.known(0x2_0000));
        assert_eq!(ours.counts, [1, 1, 0, 1]);
    }

    #[test]
    fn no_more_than_keep_pages_are_kept_and_the_room_stays() {
        let mut ours = Ours::default();
        for page in 0..KEEP as u64 + 3 {
            ours.keep(page);
        }
        assert_eq!(ours.pages.len(), KEEP);
        assert_eq!(ours.counts[1..3], [KEEP as u64, 3]);
        let room = ours.pages.capacity();
        ours.turn();
        assert_eq!(ours.pages.capacity(), room);
        assert_eq!(ours.counts[3], KEEP as u64);
    }

    #[test]
    fn off_keeps_nothing() {
        if on() {
            return;
        }
        let mut ours = Ours::default();
        ours.found(0x2_0000);
        assert!(!ours.knows(0x2_0000));
        assert!(ours.pages.is_empty() && ours.pages.capacity() == 0);
        ours.clear();
        assert_eq!(ours.counts, [0; 4]);
    }
}
