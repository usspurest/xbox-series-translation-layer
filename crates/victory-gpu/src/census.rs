//! `VICTORY_SKIP_WC_BACK=1` / `VICTORY_SKIP_WC_COMPARE=1` (ported from another project):
//! tracks `XMemVirtualAlloc` console protection bits (specifically write-combining `0x400`) so
//! shader writes to write-combining card buffers can opt-in skip copy-back / compare.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

struct Reservation {
    len: usize,
    _kind: u32,
    _flags: u64,
    protect: u32,
}

static RESERVATIONS: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());

/// The runtime reserved `[at, at + len)` for the title (`XMemVirtualAlloc`
/// at an address of its choice), with the title's own console `protect` bits.
pub fn title_memory_reserved(at: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    // The engine census's region map, whatever is switched on.
    crate::engine_census::title_memory_reserved(at, len, flags, protect);
    if !skip_wc_back() || at == 0 || len == 0 {
        return;
    }
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).insert(
        at,
        Reservation {
            len,
            _kind: kind,
            _flags: flags,
            protect,
        },
    );
}

/// Minimum copy size eligible for `VICTORY_SKIP_WC_BACK` / `VICTORY_SKIP_WC_COMPARE`
/// (`VICTORY_SKIP_WC_MIN_KB`, default `1024` KiB = 1 MiB).
///
/// Under `VICTORY_CARD_BUFFERS_MIN_KB=64`, ~4,045 small (`< 1 MiB`) buffers in the
/// title's `0x2404` write-combining heap become card copies. Skipping compare/copy-back
/// on those small WC buffers drops ~263 pieces/frame and ~744 draws/frame and causes
/// ~70% black frames (NaN/exposure feedback), whereas skipping `>= 1 MiB` WC buffers
/// saves ~39 MB/frame (516 pieces/frame) with 0/230 black frames.
///
/// `VICTORY_SKIP_WC_MIN_BYTES` (unset: off) gives the floor in bytes and takes
/// precedence over `_MIN_KB` (from another project, see [`wc_bytes_set`]).
pub(crate) fn skip_wc_min_bytes() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        if let Some(bytes) = wc_min_bytes_env() {
            return bytes;
        }
        let kib = std::env::var("VICTORY_SKIP_WC_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024);
        kib << 10
    })
}

/// `VICTORY_SKIP_WC_BACK=1`: what shaders wrote to a card copy of title memory
/// reserved write-combining (`protect & 0x400 != 0`) is not fetched back into
/// title memory (opt-in; off by default).
pub(crate) fn skip_wc_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = skip_wc_compare() || std::env::var_os("VICTORY_SKIP_WC_BACK").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                min_kb = skip_wc_min_bytes() >> 10,
                min_bytes = skip_wc_min_bytes(),
                pieces = skip_wc_pieces(),
                alias = skip_wc_alias(),
                "VICTORY_SKIP_WC_BACK=1: shader writes to write-combining title memory >= min_kb stay on the card"
            );
        }
        on
    })
}

/// `VICTORY_SKIP_WC_COMPARE=1` (implies `VICTORY_SKIP_WC_BACK=1`, opt-in experiment):
/// also skips card-side compare passes on write-combining title memory `>= VICTORY_SKIP_WC_MIN_KB`.
pub(crate) fn skip_wc_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SKIP_WC_COMPARE").is_some_and(|v| v == "1");
        if on {
            tracing::warn!(
                min_kb = skip_wc_min_bytes() >> 10,
                "VICTORY_SKIP_WC_COMPARE=1: write-combining card copies >= min_kb skip compare passes (experiment)"
            );
        }
        on
    })
}

/// Every declared title range must lie wholly inside a single WC reservation.
pub(crate) fn all_wc(ranges: &[(usize, usize)]) -> bool {
    let reservations = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    all_wc_in(&reservations, ranges)
}

fn all_wc_in(reservations: &BTreeMap<usize, Reservation>, ranges: &[(usize, usize)]) -> bool {
    !ranges.is_empty()
        && ranges.iter().all(|&(from, to)| {
            from < to
                && reservations.range(..to).next_back().is_some_and(|(&base, r)| {
                    base <= from && r.protect & 0x400 != 0 && base.checked_add(r.len).is_some_and(|end| to <= end)
                })
        })
}

/// The write-combining parts of `[from, to)`, in order (reservations do not
/// overlap: the scan stops at the first one ending at or before `from`).
fn wc_parts_in(reservations: &BTreeMap<usize, Reservation>, from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    for (&base, r) in reservations.range(..to).rev() {
        let end = base.saturating_add(r.len);
        if end <= from {
            break;
        }
        if r.protect & 0x400 != 0 {
            parts.push((base.max(from), end.min(to)));
        }
    }
    parts.reverse();
    parts
}

// Ported from another project (VIctory contributor, "Write-combined
// floor in bytes and for any copy, with shared ranges still copied back"),
// GPL-3.0-or-later. Upstream's rule is `VICTORY_UNIFIED_BACK` /
// `VICTORY_WC_NO_BACK`, which leaves the writes undeclared; ours is this
// module's skip after the card's compare (and `VICTORY_SKIP_WC_COMPARE`'s
// compare skip), so the parts are taken onto it. All off unless set:
//
// - `VICTORY_SKIP_WC_MIN_BYTES`: the floor in bytes ([`skip_wc_min_bytes`]).
//   Upstream: what the title reads back from write-combined memory (the
//   exposure) lies in copies of 64-256 bytes; a floor of 64 bytes overexposed
//   the opening, 256 or 1024 kept it right.
// - `VICTORY_SKIP_WC_PIECES=1`: a piece is taken when its own memory is
//   write-combining, not only when the whole declared range is (the title's
//   main graphics pool is one buffer over shader code, write-combined and
//   non-coherent regions).
// - `VICTORY_SKIP_WC_ALIAS` ([`skip_wc_alias`]): a piece another host copy
//   also holds is copied back (and compared) all the same. Small
//   write-combined buffers hold data a later pass reads through another copy
//   of the same bytes (a window), which is refreshed from title memory: left
//   on the card, that data never reaches it (upstream, with the floor alone,
//   faces' skinning data went stale and vertices were pulled to one point).
//
// Not ported: upstream's `VICTORY_WC_NO_BACK_PC` / `VICTORY_WC_PIECES=2`
// (copies in the PC's memory). Ours skips only card copies' fetch; a copy in
// the PC's memory would have to leave its writes undeclared, and here the
// declaration also holds refreshes off the range and carries the CPU's waits.

/// `VICTORY_SKIP_WC_MIN_BYTES`, if set.
fn wc_min_bytes_env() -> Option<u64> {
    std::env::var("VICTORY_SKIP_WC_MIN_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok())
}

/// Whether `VICTORY_SKIP_WC_MIN_BYTES` is set (it turns [`skip_wc_alias`] on).
fn wc_bytes_set() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wc_min_bytes_env().is_some())
}

/// `VICTORY_SKIP_WC_PIECES=1`: the write-combining test is made per piece.
pub(crate) fn skip_wc_pieces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SKIP_WC_PIECES").is_some_and(|v| v == "1"))
}

/// Whether a piece another host copy holds is copied back whatever its
/// memory: `VICTORY_SKIP_WC_ALIAS=1`; with `VICTORY_SKIP_WC_MIN_BYTES` or
/// `VICTORY_SKIP_WC_PIECES` set, on unless `0`; otherwise off (the rule as
/// before).
pub(crate) fn skip_wc_alias() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_SKIP_WC_ALIAS") {
        Some(v) => v != "0",
        None => wc_bytes_set() || skip_wc_pieces(),
    })
}

/// The copies [`skip_wc_alias`] looks for other holders of
/// (`VICTORY_SKIP_WC_ALIAS_MAX`, bytes, 1 MiB unless given): smaller ones.
/// Upstream: the write-combined rule left copies of 1 MiB and more under
/// windows on the card without a fault; the small ones carry the skinning.
fn skip_wc_alias_max() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("VICTORY_SKIP_WC_ALIAS_MAX").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1 << 20)
    })
}

/// What [`skip_wc_alias`] kept ([`aliased`]): count and bytes, kept compared
/// ([`uncompared`], parts of reservations or whole ranges) and kept coming
/// back ([`skip_back`], pieces), apart: a part kept compared is looked at
/// again piece by piece at the copy back, and one sum counted it twice.
static ALIASED: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

/// Whether title memory `[a, b)` of `shadow` is held by another host copy
/// too, and so must not be left on the card ([`skip_wc_alias`]); `back`: at
/// the copy back, else at the compare.
fn aliased(shadow: &crate::shadow::Shadow, a: usize, b: usize, back: bool) -> bool {
    if !skip_wc_alias() || shadow.span().1 >= skip_wc_alias_max() {
        return false;
    }
    let held = crate::shadow::held_by_others(shadow, a as u64, b as u64);
    if held {
        let counts = &ALIASED[usize::from(back)];
        let n = counts[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = counts[1].fetch_add((b - a) as u64, Ordering::Relaxed) + (b - a) as u64;
        if n.is_power_of_two() {
            let (what, kept) = if back { ("pieces", "coming back") } else { ("ranges", "compared") };
            tracing::info!(
                "VICTORY_SKIP_WC_ALIAS: {n} write-combining {what} ({} KB) another copy holds kept {kept} so far",
                bytes >> 10
            );
        }
    }
    held
}

/// `VICTORY_SKIP_WC_COMPARE` at `card_before`: the declared ranges of copies
/// of at least the floor that lie in write-combining memory get no compare.
/// Off the new switches, whole copies all of whose ranges are (as before);
/// with [`skip_wc_pieces`], the write-combining parts of each range; with
/// [`skip_wc_alias`], never what another copy holds.
pub(crate) fn uncompared(declared: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>) {
    if !skip_wc_compare() {
        return;
    }
    let min_bytes = skip_wc_min_bytes();
    let before = declared.len();
    if !skip_wc_pieces() && !skip_wc_alias() {
        declared.retain(|(shadow, ranges)| shadow.span().1 < min_bytes || !all_wc(ranges));
    } else if !skip_wc_pieces() {
        declared.retain(|(shadow, ranges)| {
            shadow.span().1 < min_bytes || !all_wc(ranges) || ranges.iter().any(|&(a, b)| aliased(shadow, a, b, false))
        });
    } else {
        declared.retain_mut(|(shadow, ranges)| {
            if shadow.span().1 < min_bytes {
                return true;
            }
            let parts: Vec<Vec<(usize, usize)>> = {
                let reservations = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
                ranges.iter().map(|&(a, b)| wc_parts_in(&reservations, a, b)).collect()
            };
            // (The reservations' lock is let go first: `aliased` takes the
            // copies' maps, which `buffer_mapped_for` holds while taking it.)
            let mut kept = Vec::with_capacity(ranges.len());
            for (&(a, b), parts) in ranges.iter().zip(parts) {
                let mut at = a;
                for (x, y) in parts {
                    if aliased(shadow, x, y, false) {
                        continue;
                    }
                    if at < x {
                        kept.push((at, x));
                    }
                    at = y;
                }
                if at < b {
                    kept.push((at, b));
                }
            }
            *ranges = kept;
            !ranges.is_empty()
        });
    }
    UNCOMPARED.fetch_add((before - declared.len()) as u64, Ordering::Relaxed);
}

pub(crate) static UNCOMPARED: AtomicU64 = AtomicU64::new(0);
pub(crate) static SKIPPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether piece `[lo, hi)` (offsets in the copy) of a declared range of a
/// card copy is left on the card (`VICTORY_SKIP_WC_BACK`): the copy is at
/// least the floor and the declared range is write-combining (with
/// [`skip_wc_pieces`], the piece), and with [`skip_wc_alias`] no other copy
/// holds the piece.
pub(crate) fn skip_back(shadow: &crate::shadow::Shadow, declared: (usize, usize), lo: usize, hi: usize) -> bool {
    let (start, copy_bytes) = shadow.span();
    if !skip_wc_back() || copy_bytes < skip_wc_min_bytes() {
        return false;
    }
    let bytes = (hi - lo) as u64;
    let piece = (start as usize + lo, start as usize + hi);
    let wc = all_wc(&[if skip_wc_pieces() { piece } else { declared }]) && !aliased(shadow, piece.0, piece.1, true);
    if wc {
        let n = SKIPPED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let b = SKIPPED[1].fetch_add(bytes, Ordering::Relaxed) + bytes;
        if n.is_power_of_two() {
            tracing::info!(
                "VICTORY_SKIP_WC_BACK: {n} pieces ({} MB) of write-combining memory left on the card so far",
                b >> 20
            );
        }
    }
    wc
}

#[cfg(test)]
mod tests {
    use super::{Reservation, all_wc_in, skip_wc_min_bytes, wc_parts_in};
    use std::collections::BTreeMap;

    fn res(len: usize, protect: u32) -> Reservation {
        Reservation { len, _kind: 0, _flags: 0, protect }
    }

    #[test]
    fn wc_reservation_boundaries_hold() {
        const MIB: usize = 1 << 20;
        let window = 8 * MIB;
        let middle = window + 2 * MIB;
        let map = BTreeMap::from([(window, res(2 * MIB, 0x404)), (middle, res(2 * MIB, 0x04))]);
        assert!(all_wc_in(&map, &[(middle - 65536, middle)]));
        assert!(!all_wc_in(&map, &[(middle, middle + 65536)]));
        assert!(!all_wc_in(&map, &[(middle - 65536, middle + 65536)]));
    }

    /// `VICTORY_SKIP_WC_PIECES` (another project): the write-combining
    /// parts of a range over a write-combining, a plain and another
    /// write-combining reservation, with a gap before the last.
    #[test]
    fn wc_parts_are_cut_at_reservations() {
        const MIB: usize = 1 << 20;
        let map = BTreeMap::from([
            (8 * MIB, res(2 * MIB, 0x404)),
            (10 * MIB, res(2 * MIB, 0x04)),
            (13 * MIB, res(MIB, 0x400)),
        ]);
        assert_eq!(
            wc_parts_in(&map, 9 * MIB, 14 * MIB - 1),
            vec![(9 * MIB, 10 * MIB), (13 * MIB, 14 * MIB - 1)]
        );
        assert!(wc_parts_in(&map, 10 * MIB, 12 * MIB).is_empty());
        assert!(wc_parts_in(&map, 0, 8 * MIB).is_empty());
    }

    #[test]
    fn default_skip_wc_min_bytes_protects_sub_1mb_buffers() {
        assert_eq!(skip_wc_min_bytes(), 1 << 20);
        assert!((64 << 10) < skip_wc_min_bytes());
        assert!((1 << 20) >= skip_wc_min_bytes());
    }
}
