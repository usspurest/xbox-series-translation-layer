//! `VICTORY_MEMORY_ROLL_THREAD=1` (read once; off by default): the frame's
//! look again at the pages and packed structures ([`Memory::look_again`])
//! and the report are taken by a thread of ours, in pieces of [`PIECE`]
//! steps under `MEMORY` each, not by the recording thread whose call of
//! [`super::ready`] comes first in a frame, under `MEMORY` for the whole
//! sweep. The sweep takes `order.len() / 128` pages a frame, about 384 at
//! the cap of 49,152 pages, each asked of the write watch and brought when
//! the title wrote it; the other recording threads waited behind it (in the
//! city's builder surge up to 23 ms a frame for `MEMORY`, 16 to 25 ms of the
//! 26 to 27 held page work).
//!
//! The turn of the frame itself (what was kept for the frame before goes,
//! and the pages shaders found empty since are taken: [`Memory::turn`]) stays
//! where it was: a call of [`super::ready`] in the new frame needs those
//! pages before it goes on (the faults' one frame of delay). The thread wakes
//! when the title begins a frame ([`super::frame_begun`]) and makes the turn
//! itself if no recording thread made it yet; else a recording thread makes
//! it as before and leaves the look to the thread.
//!
//! The steps are owed per turn as before (a frame's portion of the pages,
//! one of the packed structures), at most a whole sweep when the thread is
//! behind. The look moves later in the frame: a page it brings is known to
//! be up to date from then on, not from the frame's first call (a list that
//! names a page brings it itself, once a frame, as before). Every piece
//! publishes what it changed the way past the lock (`VICTORY_MEMORY_FAST`).
//!
//! Off: no thread, nothing owed, the look and the report at the turn as
//! before; no line.

use std::sync::OnceLock;
use std::thread::Thread;
use std::time::{Duration, Instant};

use super::{MEMORY, Memory, SWEEP, fast};

/// `VICTORY_MEMORY_ROLL_THREAD`, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_MEMORY_ROLL_THREAD");
        if on {
            tracing::info!(
                "title memory by address: the frame's look again at the pages and the report on a thread of ours, {PIECE} steps \
                 under the lock at a time (VICTORY_MEMORY_ROLL_THREAD=1)"
            );
        }
        on
    })
}

/// Steps of the look taken under one hold of `MEMORY`.
const PIECE: usize = 32;

/// The longest the thread sleeps before it asks the frame again (it is woken
/// when the title begins one).
const NAP: Duration = Duration::from_millis(2);

/// The thread, once begun (None: it could not be).
static THREAD: OnceLock<Option<Thread>> = OnceLock::new();

/// The look still owed, under `MEMORY`.
#[derive(Default)]
pub(super) struct Roll {
    /// Steps over the pages, over the packed structures.
    pages: usize,
    packed: usize,
    /// A frame turned since the last report.
    report: bool,
    /// Since the line: turns made by the thread, by a recording thread; steps
    /// taken; pieces; nanoseconds the thread held `MEMORY`; its longest hold;
    /// the most steps still owed at a turn.
    counts: [u64; 7],
}

impl Roll {
    /// A turn (`by_thread`), with `pages` and `packed` in the sweeps: their
    /// portions are owed, at most a whole sweep.
    fn owe(&mut self, pages: usize, packed: usize, by_thread: bool) {
        self.counts[usize::from(!by_thread)] += 1;
        self.counts[6] = self.counts[6].max((self.pages + self.packed) as u64);
        self.pages = (self.pages + pages.div_ceil(SWEEP)).min(pages);
        self.packed = (self.packed + packed.div_ceil(SWEEP)).min(packed);
        self.report = true;
    }

    /// The next piece: steps over the pages, then over the packed structures,
    /// [`PIECE`] at most in all.
    fn take(&mut self) -> (usize, usize) {
        let pages = self.pages.min(PIECE);
        let packed = self.packed.min(PIECE - pages);
        self.pages -= pages;
        self.packed -= packed;
        self.counts[2] += (pages + packed) as u64;
        (pages, packed)
    }

    /// The thread held `MEMORY` this long.
    fn held(&mut self, time: Duration, piece: bool) {
        let ns = time.as_nanos() as u64;
        self.counts[3] += u64::from(piece);
        self.counts[4] += ns;
        self.counts[5] = self.counts[5].max(ns);
    }

    /// With the memory line, if on: over `frames`.
    pub(super) fn line(&mut self, frames: f64) {
        if !on() {
            return;
        }
        let n = std::mem::take(&mut self.counts);
        tracing::info!(
            "title memory by address, the frame's look on a thread of ours (VICTORY_MEMORY_ROLL_THREAD=1): per frame {:.2} turns \
             made by the thread and {:.2} by a recording thread (the faults taken there), {:.1} steps of the look in {:.1} pieces of \
             at most {PIECE}, {:.2} ms holding the lock by the thread (its turns, pieces and reports), the longest hold {:.2} ms; at \
             most {} steps still owed at a turn",
            n[0] as f64 / frames,
            n[1] as f64 / frames,
            n[2] as f64 / frames,
            n[3] as f64 / frames,
            n[4] as f64 / 1e6 / frames,
            n[5] as f64 / 1e6,
            n[6]
        );
    }
}

/// Under `MEMORY`, at a turn of the frame (on): the frame's look is owed to
/// the thread, begun now if it was not. If it cannot be begun, the look and
/// the report are taken here, as off.
pub(super) fn due(m: &mut Memory, by_thread: bool) {
    if !start() {
        m.look_again();
        m.report();
        return;
    }
    let (pages, packed) = (m.order.len(), m.packed_order.len());
    m.roll.owe(pages, packed, by_thread);
    if !by_thread {
        wake();
    }
}

/// The title began a frame: the thread, if there is one, wakes.
pub(super) fn wake() {
    if let Some(Some(thread)) = THREAD.get() {
        thread.unpark();
    }
}

/// Whether there is a thread (begun at the first call).
fn start() -> bool {
    THREAD
        .get_or_init(|| match std::thread::Builder::new().name("victory-memory-roll".into()).spawn(run) {
            Ok(made) => Some(made.thread().clone()),
            Err(error) => {
                tracing::warn!(%error, "VICTORY_MEMORY_ROLL_THREAD: no thread; the frame's look stays where it was");
                None
            }
        })
        .is_some()
}

fn run() {
    let mut seen = u64::MAX;
    loop {
        let now = crate::frame::current();
        if now == seen {
            std::thread::park_timeout(NAP);
            continue;
        }
        seen = now;
        look();
    }
}

/// The turn of the frame if no recording thread made it yet, then what is
/// owed, a piece under the lock at a time, then the report.
fn look() {
    let fast = fast::mode() != fast::Mode::Off;
    {
        let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = guard.as_mut() else { return };
        let started = Instant::now();
        // (Asked under the lock, as the recording threads do: never a turn
        // back to a frame one of them has passed.)
        let frame = crate::frame::current();
        if m.frame != frame {
            let _unwind = fast.then_some(fast::Unwind);
            m.turn(frame, true);
            if fast {
                fast::publish(m);
            }
            m.roll.held(started.elapsed(), false);
        }
    }
    loop {
        // (The recording threads waiting get the lock between pieces.)
        std::thread::yield_now();
        let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = guard.as_mut() else { return };
        let started = Instant::now();
        let _unwind = fast.then_some(fast::Unwind);
        let (pages, packed) = m.roll.take();
        let piece = pages + packed > 0;
        if piece {
            m.look_pages(pages);
            m.look_packed(packed);
        } else if std::mem::take(&mut m.roll.report) {
            m.report();
        }
        if fast {
            fast::publish(m);
        }
        m.roll.held(started.elapsed(), piece);
        if !piece {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_owes_its_portion_and_pieces_take_it() {
        let mut roll = Roll::default();
        // 100 steps over the pages, 3 over the packed structures.
        roll.owe(100 * SWEEP, 300, false);
        assert_eq!((roll.pages, roll.packed), (100, 3));
        assert_eq!([roll.take(), roll.take(), roll.take()], [(32, 0); 3]);
        assert_eq!(roll.take(), (4, 3));
        assert_eq!(roll.take(), (0, 0));
        assert_eq!(roll.counts[..3], [0, 1, 103]);
        assert!(roll.report);
    }

    #[test]
    fn a_thread_behind_owes_a_whole_sweep_at_most() {
        let mut roll = Roll::default();
        for _ in 0..5 {
            roll.owe(300, 2, true);
        }
        // Each turn owes 3 and 1: 15 and 5, held to the sweeps' 300 and 2.
        assert_eq!((roll.pages, roll.packed), (15, 2));
        roll.owe(10, 0, true);
        assert_eq!((roll.pages, roll.packed), (10, 0));
        assert_eq!(roll.counts[0], 6);
        assert_eq!(roll.counts[6], 17);
        // Nothing to look at: nothing owed.
        let mut empty = Roll::default();
        empty.owe(0, 0, true);
        assert_eq!(empty.take(), (0, 0));
    }

    #[test]
    fn the_holds_are_summed_and_the_longest_kept() {
        let mut roll = Roll::default();
        roll.held(Duration::from_micros(300), true);
        roll.held(Duration::from_micros(900), false);
        roll.held(Duration::from_micros(100), true);
        assert_eq!(roll.counts[3..6], [2, 1_300_000, 900_000]);
    }

    #[test]
    fn off_begins_no_thread() {
        if on() {
            return;
        }
        wake();
        assert!(THREAD.get().is_none());
    }
}
