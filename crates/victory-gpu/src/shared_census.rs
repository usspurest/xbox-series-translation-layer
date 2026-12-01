//! `VICTORY_SHARED_CENSUS=1` (off by default): what of the PC memory shared
//! with the card (DXGI's non-local group) the host's own buffers hold, by the
//! code line that asked for each, every five seconds. A diagnostic for runs
//! that end with that group full.
//!
//! Each read-back, upload and CPU-mapped buffer the host makes
//! ([`crate::host`]'s `cpu_buffers`) is counted while it lives, under its
//! kind and the source line that asked for it; Direct3D's destruction
//! notifier says when it goes. [`say`] lists the places, their sum, and the
//! group's use the sum does not cover (the driver's own, the title's, buffers
//! made elsewhere, and what the system moved there from the card).
//!
//! Port of another project (another project, from another project
//! bc184ce6; GPL-3.0).

use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::ID3DDestructionNotifier;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_L0,
    ID3D12Resource,
};
use windows::core::Interface;

const MIB: u64 = 1 << 20;
const PLACES: usize = 256;

/// Per place: bytes alive, objects alive, objects ever made.
static LIVE: [[AtomicU64; 3]; PLACES] = [const { [const { AtomicU64::new(0) }; 3] }; PLACES];
/// Per place: its name.
static NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SHARED_CENSUS"))
}

fn place(kind: &str, at: &Location<'_>) -> Option<usize> {
    let file = at.file().rsplit(['/', '\\']).next().unwrap_or(at.file());
    let name = format!("{kind} <- {file}:{}", at.line());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = names.iter().position(|n| *n == name) {
        return Some(i);
    }
    (names.len() < PLACES).then(|| {
        names.push(name);
        names.len() - 1
    })
}

/// Whether memory of these heap properties lies in the PC's memory shared with the card.
fn non_local(props: &D3D12_HEAP_PROPERTIES) -> bool {
    props.Type == D3D12_HEAP_TYPE_UPLOAD
        || props.Type == D3D12_HEAP_TYPE_READBACK
        || (props.Type == D3D12_HEAP_TYPE_CUSTOM && props.MemoryPoolPreference == D3D12_MEMORY_POOL_L0)
}

unsafe extern "system" fn gone(data: *mut core::ffi::c_void) {
    // SAFETY: the box `count` leaked for this object; the notifier calls once.
    let (i, bytes) = *unsafe { Box::from_raw(data.cast::<(usize, u64)>()) };
    LIVE[i][0].fetch_sub(bytes, Ordering::Relaxed);
    LIVE[i][1].fetch_sub(1, Ordering::Relaxed);
}

fn count<T: Interface>(object: &T, i: usize, bytes: u64) {
    let Ok(notifier) = object.cast::<ID3DDestructionNotifier>() else { return };
    let data = Box::into_raw(Box::new((i, bytes)));
    // Counted first: the object lives, so `gone` comes after.
    LIVE[i][0].fetch_add(bytes, Ordering::Relaxed);
    LIVE[i][1].fetch_add(1, Ordering::Relaxed);
    // SAFETY: a live object; `gone` takes the box back when it is destroyed.
    if unsafe { notifier.RegisterDestructionCallback(Some(gone), data.cast_const().cast()) }.is_err() {
        LIVE[i][0].fetch_sub(bytes, Ordering::Relaxed);
        LIVE[i][1].fetch_sub(1, Ordering::Relaxed);
        // SAFETY: not registered: ours again.
        drop(unsafe { Box::from_raw(data) });
        return;
    }
    LIVE[i][2].fetch_add(1, Ordering::Relaxed);
}

/// A committed buffer of `bytes` just made (`made`: `None` if refused), of
/// `kind`, with these heap properties: counted if it lies in the shared
/// group, under the code line that asked the host for it (the callers are
/// `#[track_caller]`).
#[track_caller]
pub(crate) fn made(props: &D3D12_HEAP_PROPERTIES, bytes: u64, made: Option<&ID3D12Resource>, kind: &str) {
    if !on() || !non_local(props) {
        return;
    }
    if let (Some(made), Some(i)) = (made, place(kind, Location::caller())) {
        count(made, i, bytes);
    }
}

/// At most every five seconds, from the sweep's look at the card's memory
/// (`memory`: the host's `video_memory`): the places by bytes alive, the
/// sum, and what of the shared group's use the sum does not cover.
pub(crate) fn say(memory: Option<[u64; 4]>) {
    if !on() {
        return;
    }
    let Some([_, _, budget, used]) = memory else { return };
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::coarse_ms();
    let last = LAST.load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < 5_000 {
        return;
    }
    LAST.store(now.max(1), Ordering::Relaxed);
    let names = NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut rows: Vec<(u64, u64, u64, &String)> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (LIVE[i][0].load(Ordering::Relaxed), LIVE[i][1].load(Ordering::Relaxed), LIVE[i][2].load(Ordering::Relaxed), n))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.0));
    let sum: u64 = rows.iter().map(|r| r.0).sum();
    let list = rows
        .iter()
        .filter(|r| r.0 >= MIB)
        .take(24)
        .map(|(b, n, m, name)| format!("{name} {} MB in {n} (made {m})", b / MIB))
        .collect::<Vec<_>>()
        .join("; ");
    tracing::info!(
        shared_in_use_mb = used / MIB,
        shared_budget_mb = budget / MIB,
        counted_mb = sum / MIB,
        not_counted_mb = used.saturating_sub(sum) / MIB,
        "shared census (VICTORY_SHARED_CENSUS=1; not counted: the driver's, the title's, buffers made elsewhere, what \
         the system moved from the card): {list}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_upload_read_back_and_cpu_pool_memory_is_shared() {
        let of = |kind, pool| D3D12_HEAP_PROPERTIES { Type: kind, MemoryPoolPreference: pool, ..Default::default() };
        use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_L1, D3D12_MEMORY_POOL_UNKNOWN};
        assert!(non_local(&of(D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_UNKNOWN)));
        assert!(non_local(&of(D3D12_HEAP_TYPE_READBACK, D3D12_MEMORY_POOL_UNKNOWN)));
        assert!(non_local(&of(D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0)));
        assert!(!non_local(&of(D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L1)));
        assert!(!non_local(&of(D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_UNKNOWN)));
    }
}
