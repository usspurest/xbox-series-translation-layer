//! `VICTORY_MEMORY_LAND_BATCH=1` (read once; off by default): the packed
//! structures a list names land at its submission in one step of ours, not
//! in one step each ([`super::Memory::land`]). Every step took `MEMORY` on
//! the submitting thread, which the frame follows, in the queue of the
//! recording threads: in the city's builder surge they wait up to 23 ms a
//! frame for it and hold it 26 to 27 ms summed, and the submitting thread
//! queued once per packed address and list.
//!
//! An address joins the list's last landing step only where landing it
//! there does what landing it at its own place did
//! ([`HostList::defer_land`]): no step since writes title memory or flushes
//! a copy a landing writes. The step then takes `MEMORY` once and lands its
//! addresses in recorded order; otherwise a step starts, as before.
//!
//! Off: one step per address, as before; nothing counted, no line.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::{MEMORY, Memory, fast};
use crate::host::{HostList, Landings};
use crate::shadow::Shadow;

/// `VICTORY_MEMORY_LAND_BATCH`, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_MEMORY_LAND_BATCH");
        if on {
            tracing::info!(
                "title memory by address: the packed structures a list names land in one step where they may \
                 (VICTORY_MEMORY_LAND_BATCH=1)"
            );
        }
        on
    })
}

/// Since the line: addresses landed, landing steps run, and nanoseconds the
/// steps waited for `MEMORY` and held it.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Under `MEMORY`, `m` its memory, at the recording of `list`: `address`
/// lands when the list is submitted.
pub(super) fn defer(list: &HostList, m: &Memory, address: u64) {
    let ours = |shadow: &Arc<Shadow>| {
        Arc::ptr_eq(shadow, &m.directory.1) || m.copies.iter().any(|copy| Arc::ptr_eq(copy, shadow))
    };
    list.defer_land(address, &ours, land);
}

/// A landing step, at the submission: its addresses, under one taking of
/// `MEMORY`.
fn land(landings: &Landings) {
    let asked = Instant::now();
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let got = Instant::now();
    if let Some(m) = guard.as_mut() {
        // (It may number copies and take free pages: told the way past the
        // lock.)
        let fast = fast::mode() != fast::Mode::Off;
        let _unwind = fast.then_some(fast::Unwind);
        let landings = landings.lock().unwrap_or_else(|e| e.into_inner());
        for &address in landings.iter() {
            m.land(address);
        }
        if fast {
            fast::publish(m);
        }
        COUNTS[0].fetch_add(landings.len() as u64, Ordering::Relaxed);
    }
    let held = got.elapsed();
    drop(guard);
    COUNTS[1].fetch_add(1, Ordering::Relaxed);
    COUNTS[2].fetch_add(got.duration_since(asked).as_nanos() as u64, Ordering::Relaxed);
    COUNTS[3].fetch_add(held.as_nanos() as u64, Ordering::Relaxed);
}

/// With the memory line, if on: what the steps landed, and their lock.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let n = COUNTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    tracing::info!(
        "title memory by address, landings joined (VICTORY_MEMORY_LAND_BATCH=1): per frame {:.1} addresses landed in {:.1} steps; \
         the steps waited {:.2} ms a frame for the lock and held it {:.2} ms",
        n[0] as f64 / frames,
        n[1] as f64 / frames,
        n[2] as f64 / 1e6 / frames,
        n[3] as f64 / 1e6 / frames
    );
}
