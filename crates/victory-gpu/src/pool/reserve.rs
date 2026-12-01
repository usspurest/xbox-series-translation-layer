//! `VICTORY_SMALL_RESERVE_MB=N` (off by default; 0 or unset: off): a block
//! of N MB of the card's memory made once at startup (at the first texture
//! the pool makes), beside the pool's blocks, for one thing only: the small
//! copy of a texture a draw needs now when nothing else has a place for it.
//!
//! With `VICTORY_SMALL_IN_FREE=1` a small copy past 97 % of the budget goes
//! into a free piece of a block there is or is not made, and the slot a
//! draw reads by index shows a NULL view (black); with `VICTORY_MUST_SMALL=1`
//! the small copy of a texture a draw reads through a table gets a block
//! made past the line when no block has a piece for it. Here such a copy
//! ([`reserve_for`]) that finds no free piece of a block takes a piece of
//! the reserve instead, and only then: a free piece of a block first, the
//! reserve next, and if the reserve is full too, as before (counted). The
//! reserve is made only if it leaves the card under the line
//! (`crate::resource::must_small_past`: the budget less
//! `VICTORY_TEXTURE_KEEP_FREE_MB`, or the texture room line), and it never
//! grows: what it holds is the card's memory from the start, and nothing
//! taken from it crosses the line later. A piece comes back when the last
//! reference to its host copy goes (the copy replaced when its texture
//! grows, `crate::resource::grow_small`, or the texture gone), and is used
//! again after it has rested, as every piece of a block ([`REST`]).
//!
//! Pieces are of a small copy's size at most ([`piece_most`]: twice
//! `VICTORY_SMALL_COPY_KB` of the console's layout, the host's layout being
//! its own); anything larger is refused and counted.

use super::{REST, Piece, Ranges, give_back_with, lock, made_now, now};
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D12::*;

/// The block a piece of the reserve names ([`Piece`]): none of the pool's.
pub(super) const RESERVE: usize = usize::MAX;

/// The reserve's bytes (`VICTORY_SMALL_RESERVE_MB`): 0 off.
pub(crate) fn bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| bytes_of(std::env::var("VICTORY_SMALL_RESERVE_MB").ok().as_deref()))
}

/// [`bytes`] from the switch's text: 0 unset, unreadable or 0; at most
/// 1,024 MB.
fn bytes_of(mb: Option<&str>) -> u64 {
    mb.and_then(|v| v.trim().parse::<u64>().ok()).map_or(0, |mb| mb.min(1024) << 20)
}

/// Whether the switch is on (a reserve may have been made or refused).
pub(crate) fn reserve_on() -> bool {
    bytes() > 0
}

/// The longest piece the reserve gives ([`piece_most_of`]).
fn piece_most() -> u64 {
    piece_most_of(crate::resource::small_copy_most())
}

/// Twice the most bytes of the console's layout a small copy takes, in
/// whole 64 KiB: a small copy's host layout (its levels each aligned) is
/// the host's, and may be longer than the console's.
fn piece_most_of(small: u64) -> u64 {
    (2 * small).next_multiple_of(1 << 16)
}

thread_local! {
    /// The texture made on this thread is the small copy of one a draw
    /// needs now ([`reserve_for`]).
    static FOR_SMALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `make`, which makes the small copy of a texture a draw needs now
/// (`draw.rs`'s pass over textures picked by index past the 97 %,
/// `crate::resource`'s copy made small on a draw's need): a copy that finds
/// no free piece of a block may take a piece of the reserve. As `make`
/// alone without the switch.
pub(crate) fn reserve_for<T>(make: impl FnOnce() -> T) -> T {
    if !reserve_on() {
        return make();
    }
    let was = FOR_SMALL.replace(true);
    let made = make();
    FOR_SMALL.set(was);
    made
}

/// Within [`reserve_for`]: whether a texture that would get a block made
/// without room on the card (`super::Grow::Must`) looks for a free piece of
/// a block first, then the reserve, and only then gets that block. False
/// outside it.
pub(super) fn first() -> bool {
    FOR_SMALL.get() && reserve_on()
}

/// Whether the reserve has a free piece for a small copy of `len` bytes
/// at most (a look: nothing taken); false without it.
pub(crate) fn reserve_room(len: u64) -> bool {
    if !reserve_on() {
        return false;
    }
    let len = len.max(1).next_multiple_of(1 << 16).min(piece_most());
    lock(&STATE).as_mut().is_some_and(|r| r.spot.fits(len, 1 << 16, now()))
}

/// The free ranges of the reserve and the pieces that rest.
struct Spot {
    free: Ranges,
    /// The bytes of `free`.
    room: u64,
    resting: VecDeque<(u64, u64, u64)>,
}

impl Spot {
    fn new(size: u64) -> Spot {
        Spot { free: Ranges::new(size), room: size, resting: VecDeque::new() }
    }

    /// Makes the pieces that rested free.
    fn rested(&mut self, now: u64) {
        while let Some(&(ready, start, len)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            self.free.give(start, len);
            self.room += len;
        }
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64, now: u64) -> Option<u64> {
        self.rested(now);
        if len > self.room {
            return None;
        }
        let start = self.free.take(len, align.max(1))?;
        self.room -= len;
        Some(start)
    }

    /// Whether a place for `len` bytes at `align` is free (nothing taken).
    fn fits(&mut self, len: u64, align: u64, now: u64) -> bool {
        self.rested(now);
        let align = align.max(1);
        len <= self.room && self.free.0.iter().any(|(&start, &size)| start.next_multiple_of(align) + len <= start + size)
    }

    /// A piece back, free once it has rested ([`REST`]).
    fn give(&mut self, start: u64, len: u64, now: u64) {
        self.resting.push_back((now + REST, start, len));
    }
}

struct Reserve {
    heap: ID3D12Heap,
    spot: Spot,
}

static STATE: Mutex<Option<Reserve>> = Mutex::new(None);

/// Since the start: small copies made in the reserve; refused for want of
/// a free piece there (full); refused as longer than [`piece_most`];
/// asked for with no reserve made (it would have crossed the line at
/// startup, or the host refused it); pieces given back. And now: pieces
/// held, and their bytes.
pub(crate) static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const USED: usize = 0;
const FULL: usize = 1;
const TOO_LONG: usize = 2;
const NONE: usize = 3;
const GIVEN: usize = 4;
const PIECES: usize = 5;
const HELD: usize = 6;

/// Whether the reserve was made at startup ([`ensure`]): `None` not asked
/// yet.
static MADE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Makes the reserve once, with the switch on, if the card stays under the
/// line with it (`crate::resource::must_small_past`).
pub(super) fn ensure(device: &ID3D12Device) {
    let size = bytes();
    if size == 0 {
        return;
    }
    MADE.get_or_init(|| {
        if crate::resource::must_small_past(size) {
            tracing::warn!(
                "small reserve (VICTORY_SMALL_RESERVE_MB): {} MB not made, it would take the card past its line",
                size >> 20
            );
            return false;
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            tracing::warn!(error = %e, "small reserve (VICTORY_SMALL_RESERVE_MB): not made");
            return false;
        }
        let Some(heap) = heap else { return false };
        if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
            tracing::warn!(error = %e, "small reserve (VICTORY_SMALL_RESERVE_MB): not resident, not used");
            return false;
        }
        crate::host::name(&heap, || "small reserve (VICTORY_SMALL_RESERVE_MB)".into());
        *lock(&STATE) = Some(Reserve { heap, spot: Spot::new(size) });
        tracing::info!(
            "small reserve (VICTORY_SMALL_RESERVE_MB): {} MB made for small copies a draw needs when nothing else has a \
             place, pieces of {} KB at most",
            size >> 20,
            piece_most() >> 10
        );
        true
    });
}

/// Within [`reserve_for`] (or for a copy the hard stop holds, `held`:
/// `super::paths`): a texture of `d` (`info` its bytes and alignment) placed
/// in a piece of the reserve, once no block had a place for it. `None`
/// outside it, without the switch, for a texture longer than
/// [`piece_most`], with the reserve full (each counted) or the host
/// refusing.
pub(super) fn take(
    device: &ID3D12Device,
    d: &D3D12_RESOURCE_DESC,
    info: &D3D12_RESOURCE_ALLOCATION_INFO,
    state: D3D12_RESOURCE_STATES,
    held: bool,
) -> Option<ID3D12Resource> {
    let asked = first();
    if !asked && !(held && reserve_on()) {
        return None;
    }
    // (A copy the hard stop holds, outside [`reserve_for`], is no small copy
    // a draw needs: its refusals are counted as held, `super::paths`, not
    // here.)
    let len = info.SizeInBytes;
    if len == 0 || len > piece_most() {
        if asked {
            COUNTS[TOO_LONG].fetch_add(1, Relaxed);
        }
        return None;
    }
    let (heap, start) = {
        let mut reserve = lock(&STATE);
        let Some(r) = reserve.as_mut() else {
            if asked {
                COUNTS[NONE].fetch_add(1, Relaxed);
            }
            return None;
        };
        let Some(start) = r.spot.take(len, info.Alignment.max(1), now()) else {
            if !asked {
                return None;
            }
            let n = COUNTS[FULL].fetch_add(1, Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    "small reserve (VICTORY_SMALL_RESERVE_MB) full: {n} small copies a draw needed found no piece there"
                );
            }
            return None;
        };
        (r.heap.clone(), start)
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the reserve's heap lives for ever.
    let result = unsafe { device.CreatePlacedResource(&heap, start, d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            COUNTS[USED].fetch_add(1, Relaxed);
            COUNTS[PIECES].fetch_add(1, Relaxed);
            COUNTS[HELD].fetch_add(len, Relaxed);
            give_back_with(&made, Piece { block: RESERVE, start, len });
            made_now(&made);
            Some(made)
        }
        _ => {
            if let Some(r) = lock(&STATE).as_mut() {
                r.spot.give(start, len, now());
            }
            None
        }
    }
}

/// A piece of the reserve whose host copy went (`super::release`).
pub(super) fn give(piece: Piece) {
    COUNTS[GIVEN].fetch_add(1, Relaxed);
    let _ = COUNTS[PIECES].fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1));
    let _ = COUNTS[HELD].fetch_update(Relaxed, Relaxed, |n| n.checked_sub(piece.len));
    if let Some(r) = lock(&STATE).as_mut() {
        r.spot.give(piece.start, piece.len, now());
    }
}

/// For the small-levels line (`crate::resource::log_small_levels`): what
/// the reserve holds and did; empty without the switch.
pub(crate) fn line() -> String {
    if !reserve_on() {
        return String::new();
    }
    let c = COUNTS.each_ref().map(|n| n.load(Relaxed));
    let state = match MADE.get() {
        None => "not made yet",
        Some(true) => "made",
        Some(false) => "not made",
    };
    format!(
        "; small reserve (VICTORY_SMALL_RESERVE_MB) of {} MB {state}: {} pieces ({} KB) held now, small copies made \
         there {}, refused for the reserve full {}, too long for it {}, with no reserve {}, pieces given back {}",
        bytes() >> 20,
        c[PIECES],
        c[HELD] >> 10,
        c[USED],
        c[FULL],
        c[TOO_LONG],
        c[NONE],
        c[GIVEN]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reserve_s_size_comes_from_the_switch() {
        assert_eq!(bytes_of(None), 0);
        assert_eq!(bytes_of(Some("0")), 0);
        assert_eq!(bytes_of(Some("lots")), 0);
        assert_eq!(bytes_of(Some(" 48 ")), 48 << 20);
        assert_eq!(bytes_of(Some("100000")), 1024 << 20);
        // 256 KiB of the console's layout: pieces of 512 KiB at most.
        assert_eq!(piece_most_of(256 << 10), 512 << 10);
        assert_eq!(piece_most_of(100 << 10), 256 << 10);
    }

    /// The reserve gives pieces until it is full, a look takes nothing, and
    /// a piece given back is used again only once it has rested.
    #[test]
    fn the_reserve_fills_and_its_pieces_rest_before_they_come_back() {
        const P: u64 = 1 << 16;
        let mut spot = Spot::new(4 * P);
        assert!(spot.fits(P, P, 0));
        assert!(spot.fits(4 * P, P, 0));
        assert!(!spot.fits(5 * P, P, 0));
        let a = spot.take(P, P, 0).unwrap();
        let b = spot.take(2 * P, P, 0).unwrap();
        let c = spot.take(P, P, 0).unwrap();
        assert_eq!((a, b, c), (0, P, 3 * P));
        // Full.
        assert!(!spot.fits(P, P, 0));
        assert!(spot.take(P, P, 0).is_none());
        spot.give(b, 2 * P, 10);
        // Resting: not yet.
        assert!(!spot.fits(P, P, 10 + REST - 1));
        assert!(spot.take(P, P, 10 + REST - 1).is_none());
        // Rested: used again, the lowest place first.
        assert!(spot.fits(2 * P, P, 10 + REST));
        assert_eq!(spot.take(P, P, 10 + REST), Some(P));
        assert_eq!(spot.take(P, P, 10 + REST), Some(2 * P));
        assert!(spot.take(P, P, 10 + REST).is_none());
        // All back: whole again.
        for (start, len) in [(a, P), (P, P), (2 * P, P), (c, P)] {
            spot.give(start, len, 20);
        }
        assert_eq!(spot.take(4 * P, P, 20 + REST), Some(0));
    }
}
