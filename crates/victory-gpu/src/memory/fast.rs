//! `VICTORY_MEMORY_FAST=1|check` (read once; off by default): a way past
//! `MEMORY` for the calls of [`super::ready`] that have nothing to do. In a
//! drive 30 to 38 % of the calls had nothing to do (the lock line's "% of
//! all with nothing to do"): every page they name is there, every key of
//! the list they would set is set. They waited for the lock all the same.
//!
//! Every call that holds `MEMORY` and may change what a call finds (the end
//! of [`super::ready`], a packed structure's landing at submission) publishes
//! a copy of it, whole ([`Snap`]): the frame, the directory's and the fault
//! notes' addresses on the card, how many copies are numbered, whether a
//! building call would take another arena, whether a walking call would be
//! counted ([`crate::raycounts`]), each view heap's run, and with
//! `VICTORY_ARENA_DIRTY=1` each arena's write count. (The ray guide's
//! `guide_tops` publishes nothing: all it changes is a heap's run, brought up
//! to the copies there are, and a run the copy has short sends a call to the
//! lock.)
//!
//! Before it takes the lock a call asks the copy ([`past`]): the same frame,
//! and every key the locked call would set in the list already set (asked
//! with [`HostList::used`], which sets nothing), its heap's run with a view of
//! every copy, no arena to take, no tables of geometries to read
//! (`VICTORY_BVH_SOURCES=1`: their keys set), no geometry formats to log
//! (`VICTORY_BVH_FORMATS_LOG=1`: never past), no diagnostics build. Then it
//! returns what the locked call would have (the same addresses and slot) and
//! is counted. Anything else: the lock, as before.
//!
//! `=check`: the lock is taken all the same, and a call the copy would have
//! let past is compared with what the locked call did: nothing (as the lock
//! line counts it: no work, nothing in `Memory` changed) and the same answer,
//! or it is a mismatch, counted and told (the first 20).
//!
//! Off: nothing published, nothing asked; the lines as before.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use victory_shader::emit::MEMORY_FAULTS;

use super::{Memory, Ready, Use};
use crate::descriptor::host::HostHeap;
use crate::host::HostList;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    On,
    Check,
}

/// `VICTORY_MEMORY_FAST`, read once.
pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = if crate::switch::on("VICTORY_MEMORY_FAST") {
            parse(&std::env::var("VICTORY_MEMORY_FAST").unwrap_or_default())
        } else {
            Mode::Off
        };
        if mode != Mode::Off {
            tracing::info!(
                ?mode,
                "VICTORY_MEMORY_FAST: calls of title memory by address with nothing to do go past its lock \
                 (check: compared under it)"
            );
        }
        mode
    })
}

/// A value that is on: `check`, or anything else for on.
fn parse(value: &str) -> Mode {
    if value.trim().eq_ignore_ascii_case("check") { Mode::Check } else { Mode::On }
}

/// What a call finds in [`Memory`], as the last call that held the lock left
/// it.
pub(super) struct Snap {
    frame: u64,
    directory: u64,
    faults: u64,
    copies: usize,
    /// A building call takes no other arena (free pages enough, or all
    /// there may be).
    spare: bool,
    /// A walking call is counted ([`crate::raycounts`]).
    walk: bool,
    arena_writes: u64,
    /// Per view heap: its key, the first slot of its run, the copies that
    /// have a view there.
    heaps: Vec<(usize, u32, u32)>,
    /// `VICTORY_ARENA_DIRTY=1`: per arena its copy's number, its write count,
    /// the count a submission brought up.
    arenas: Vec<(usize, u64, Arc<AtomicU64>)>,
}

static SNAP: RwLock<Option<Arc<Snap>>> = RwLock::new(None);

/// Calls that went past the lock (that read, that build), since the line.
static PAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `=check`, since the line: calls compared, mismatches, calls not compared
/// (the frame turned between the copy's answer and the locked call's); and
/// mismatches in all.
static CHECKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static MISMATCHES: AtomicU64 = AtomicU64::new(0);

fn snapshot() -> Option<Arc<Snap>> {
    SNAP.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Under `MEMORY`: what `m` holds goes to the copy (only when it changed).
pub(super) fn publish(m: &Memory) {
    let directory = m.directory.1.gpu(m.directory.1.span().0);
    let spare = m.free.len() >= super::SPARE || m.pages.len() + m.free.len() >= super::MOST;
    let walk = crate::raycounts::on() && m.counts.wants_walked(m.frame);
    let same = |s: &Snap| {
        s.frame == m.frame
            && s.directory == directory
            && s.faults == m.faults.2
            && s.copies == m.copies.len()
            && s.spare == spare
            && s.walk == walk
            && s.arena_writes == m.arena_writes
            && s.heaps.len() == m.heaps.len()
            && m.heaps.iter().all(|(&key, &(base, made))| s.heaps.contains(&(key, base, made)))
    };
    if SNAP.read().unwrap_or_else(|e| e.into_inner()).as_deref().is_some_and(same) {
        return;
    }
    let arenas = if super::arena_dirty() {
        m.arena_marks.iter().map(|(&n, (written, up))| (n, *written, up.clone())).collect()
    } else {
        Vec::new()
    };
    let snap = Snap {
        frame: m.frame,
        directory,
        faults: m.faults.2,
        copies: m.copies.len(),
        spare,
        walk,
        arena_writes: m.arena_writes,
        heaps: m.heaps.iter().map(|(&key, &(base, made))| (key, base, made)).collect(),
        arenas,
    };
    *SNAP.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(snap));
}

/// Held under `MEMORY` by a call that publishes when it ends: a call that
/// panics part way leaves no copy (the next one that ends publishes again).
pub(super) struct Unwind;

impl Drop for Unwind {
    fn drop(&mut self) {
        if std::thread::panicking() {
            *SNAP.write().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
}

/// What [`super::ready`] would answer when it has nothing to do, by `snap`
/// and the list's keys (`used`), for the heap `heap` in `frame`; with the
/// arenas it would leave out as brought up already (`VICTORY_ARENA_DIRTY=1`).
/// None: it may have something to do.
#[allow(clippy::too_many_arguments)]
fn past(
    snap: &Snap,
    used: &dyn Fn(usize) -> bool,
    heap: usize,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
    frame: u64,
) -> Option<(Ready, u64)> {
    let builds = use_ != Use::Reads;
    if cfg!(feature = "diagnostics")
        || snap.frame != frame
        || super::formats_log()
        || (builds && !snap.spare)
        || (!builds && snap.walk)
    {
        return None;
    }
    if builds && super::sizes_wait() && super::asks_size(written, constants, threads) && !used(super::SIZES) {
        return None;
    }
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
            && !used(super::named_key(1, u64::from(c) | (u64::from(high) << 32)))
        {
            return None;
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) && !used(super::named_key(1, u64::from(c) << 8)) {
            return None;
        }
    }
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        if builds
            && ((super::sources() && !used(super::sources_key(at)))
                || !used(super::packed_key(at))
                || (written.contains(&at) && !used(super::written_key(at))))
        {
            return None;
        }
        if !used(super::named_key(2, at)) {
            return None;
        }
    }
    let &(_, base, made) = snap.heaps.iter().find(|run| run.0 == heap)?;
    if made as usize != snap.copies || !used(super::LIST_READ) || !used(super::copies_key(snap.copies)) {
        return None;
    }
    let mut left = 0;
    if super::arena_dirty() {
        for (n, written, up) in &snap.arenas {
            if *written <= up.load(Ordering::Relaxed) {
                left += 1;
            } else if !used(super::arena_key(*n, *written)) {
                return None;
            }
        }
    }
    let faults = snap.faults + if builds { u64::from(MEMORY_FAULTS) * 4 } else { 0 };
    Some((Ready { directory: snap.directory, faults, base }, left))
}

/// `=1`: the answer of a call with nothing to do, past the lock; None: take
/// it.
pub(super) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
) -> Option<Ready> {
    let snap = snapshot()?;
    let key = std::ptr::from_ref(heap) as usize;
    let frame = crate::frame::current();
    let (ready, left) = past(&snap, &|k| list.used(k), key, addresses, written, constants, use_, threads, frame)?;
    PAST[usize::from(use_ != Use::Reads)].fetch_add(1, Ordering::Relaxed);
    if left > 0 {
        super::ARENAS[1].fetch_add(left, Ordering::Relaxed);
    }
    Some(ready)
}

/// `=check`, under the lock: what the copy answered before the locked call.
pub(super) struct Check {
    frame: u64,
    would: Option<Ready>,
    found: [u64; 12],
}

impl Check {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        m: &Memory,
        list: &HostList,
        heap: &HostHeap,
        addresses: &[u64],
        written: &[u64],
        constants: &[u32],
        use_: Use,
        threads: Option<[u32; 3]>,
    ) -> Check {
        let frame = crate::frame::current();
        let key = std::ptr::from_ref(heap) as usize;
        let would = snapshot()
            .and_then(|snap| past(&snap, &|k| list.used(k), key, addresses, written, constants, use_, threads, frame))
            .map(|(ready, _)| ready);
        let found = if would.is_some() { super::lock::state(m) } else { [0; 12] };
        Check { frame, would, found }
    }

    /// After the locked call of `frame`: whether it did nothing (`idle`: no
    /// work told) and answered `ready`, as the copy said.
    pub(super) fn end(self, m: &Memory, frame: u64, idle: bool, ready: &Ready) {
        let Some(would) = self.would else { return };
        let r = Ordering::Relaxed;
        if frame != self.frame {
            CHECKS[2].fetch_add(1, r);
            return;
        }
        CHECKS[0].fetch_add(1, r);
        let same = super::lock::state(m) == self.found;
        if idle && same && would == *ready {
            return;
        }
        CHECKS[1].fetch_add(1, r);
        if MISMATCHES.fetch_add(1, r) < 20 {
            tracing::warn!(
                idle,
                same,
                ?would,
                ?ready,
                frame,
                "VICTORY_MEMORY_FAST=check: a call the way past the lock would have let through did something under it, or answered otherwise"
            );
        }
    }
}

/// With the report (`=1`): the calls that went past the lock since the last
/// one, added to `uses` and `idle` (they had nothing to do), so the lock
/// line counts every call as before. None past otherwise.
pub(super) fn take(uses: &mut [u64; 2], idle: &mut [u64; 2]) -> [u64; 2] {
    if mode() != Mode::On {
        return [0, 0];
    }
    let past = PAST.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    for ((uses, idle), past) in uses.iter_mut().zip(idle.iter_mut()).zip(past) {
        *uses += past;
        *idle += past;
    }
    past
}

/// The line, after the lock line (`uses`: all calls, with those `past`).
pub(super) fn line(frames: f64, past: [u64; 2], uses: [u64; 2]) {
    let all = (uses[0] + uses[1]).max(1) as f64;
    match mode() {
        Mode::Off => {}
        Mode::On => tracing::info!(
            "title memory by address, the way past its lock (VICTORY_MEMORY_FAST=1): per frame {:.0} calls that read and {:.0} that build \
             went past it, {:.1} % of all calls (in the lock line's calls, with nothing to do)",
            past[0] as f64 / frames,
            past[1] as f64 / frames,
            100.0 * (past[0] + past[1]) as f64 / all
        ),
        Mode::Check => {
            let n = CHECKS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
            tracing::info!(
                "title memory by address, the way past its lock checked (VICTORY_MEMORY_FAST=check: the lock taken all the same): per frame \
                 {:.0} calls would have gone past it, {:.1} % of all calls; since the last line {} mismatches ({} in all), {} not compared \
                 (the frame turned between)",
                n[0] as f64 / frames,
                100.0 * n[0] as f64 / all,
                n[1],
                MISMATCHES.load(Ordering::Relaxed),
                n[2]
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_is_told_from_on() {
        assert_eq!(parse("check"), Mode::Check);
        assert_eq!(parse(" CHECK "), Mode::Check);
        assert_eq!(parse("1"), Mode::On);
        assert_eq!(parse("yes"), Mode::On);
    }

    fn snap(frame: u64) -> Snap {
        Snap {
            frame,
            directory: 0x1000,
            faults: 0x2000,
            copies: 3,
            spare: true,
            walk: false,
            arena_writes: 0,
            heaps: vec![(77, 40, 3)],
            arenas: Vec::new(),
        }
    }

    /// (With `VICTORY_BVH_SOURCES`, `VICTORY_BVH_FORMATS_LOG`,
    /// `VICTORY_BVH_SIZES_WAIT` and `VICTORY_ARENA_DIRTY` unset.)
    #[test]
    fn a_call_goes_past_only_with_every_key_set() {
        if cfg!(feature = "diagnostics") || super::super::sources() || super::super::arena_dirty() || super::super::formats_log() {
            return;
        }
        let s = snap(9);
        let at = 0x2_0004_0000;
        let constants = [0x0003_0000, 0x2];
        let keys = [
            super::super::named_key(1, 0x2_0003_0000),
            super::super::named_key(2, at),
            super::super::packed_key(at),
            super::super::written_key(at),
            super::super::LIST_READ,
            super::super::copies_key(3),
        ];
        let all = |k: usize| keys.contains(&k);
        let builds = Use::Builds { back: false };
        let (ready, left) = past(&s, &all, 77, &[at, 0x100], &[at], &constants, builds, None, 9).expect("past");
        assert_eq!(ready, Ready { directory: 0x1000, faults: 0x2000 + u64::from(MEMORY_FAULTS) * 4, base: 40 });
        assert_eq!(left, 0);
        let (ready, _) = past(&s, &all, 77, &[at], &[], &[], Use::Reads, None, 9).expect("past");
        assert_eq!(ready.faults, 0x2000);
        // Any key not set: the lock.
        for missing in keys {
            let some = |k: usize| k != missing && keys.contains(&k);
            assert!(past(&s, &some, 77, &[at, 0x100], &[at], &constants, builds, None, 9).is_none(), "{missing:#x}");
        }
        // Another frame, another heap, a copy the heap has no view of, an
        // arena to take, a walking call to count: the lock.
        assert!(past(&s, &all, 77, &[at], &[], &[], Use::Reads, None, 10).is_none());
        assert!(past(&s, &all, 78, &[at], &[], &[], Use::Reads, None, 9).is_none());
        let short = Snap { copies: 4, ..snap(9) };
        assert!(past(&short, &all, 77, &[at], &[], &[], Use::Reads, None, 9).is_none());
        let full = Snap { spare: false, ..snap(9) };
        assert!(past(&full, &all, 77, &[at], &[at], &[], builds, None, 9).is_none());
        assert!(past(&full, &all, 77, &[at], &[], &[], Use::Reads, None, 9).is_some());
        let walk = Snap { walk: true, ..snap(9) };
        assert!(past(&walk, &all, 77, &[at], &[], &[], Use::Reads, None, 9).is_none());
    }
}
