//! The free ranges of the texture blocks: `VICTORY_POOL_OWN_MB`,
//! `VICTORY_POOL_MUST_FLOOR_MB`, and with `VICTORY_CARD_BREAKDOWN=1` the
//! ranges in the log.
//!
//! In the drive of 2026-12-01 (build kf3) blocks were made without room two
//! ways. While 1.2 to 1.6 GB stood free in the blocks, split into holes, a
//! whole copy found no range long enough, waited `VICTORY_POOL_WAIT_MS` (5
//! s) and then got a block of 64 MB as one that cannot wait (9 blocks).
//! Later small copies (about 5,000 every 5 s, each at least a piece of 64
//! KiB) took every free piece, and each copy's source or destination, which
//! never waits, got a new block whose leftover the small copies took next:
//! 34 to 68 blocks without room in 90 s. A block goes back to Windows only
//! once it is wholly empty and more than the spares are (`super::Pool::
//! rested`), and none ever was.
//!
//! `VICTORY_POOL_OWN_MB=N` (unset or 0: off): a pooled texture of N MB or
//! more gets memory of its own (a committed resource, made by the caller,
//! `crate::resource`) where it would get a place in a block while the card
//! has room for a block, so large textures leave no long holes behind and
//! go back to Windows when they go. Without that room it takes a free piece
//! of a block there is first, as before; with none, one that can wait waits
//! as before, and one that cannot wait gets memory of its own instead of a
//! block of 64 MB. Memory of its own goes through the caller's checks as any
//! allocation of its own does (the hard stop, `VICTORY_SMALL_HARD_STOP`; a
//! draw's need made small past the line, `VICTORY_MUST_SMALL`) and is
//! counted by path (`super::paths`, "allocations of their own"). At most 64
//! (a block).
//!
//! `VICTORY_POOL_MUST_FLOOR_MB=N` (unset or 0: off): while the card has no
//! room for a new block (`super::gate`), a small copy that can wait (the
//! queue's, under the 97 % `crate::resource::small_room`; or past it into a
//! free piece only, `super::in_free`, `VICTORY_SMALL_IN_FREE`) is placed
//! only if N MB of free block space stays free after it; else it waits as
//! one without a place does (its slot shows what it showed, a small one
//! blurred). The copies that cannot wait then find a free piece first. The
//! probe (`super::fits_free`) says the same, and textures made small grow
//! into free pieces past the room only down to the larger of this and
//! `VICTORY_SMALL_IN_FREE_FLOOR_MB` (`crate::resource::small_in_free_floor`,
//! `draw.rs`). At most 8,192.
//!
//! `VICTORY_POOL_FULLEST=1` (`super::fullest`) is unchanged by these: it
//! picks which block a piece is cut from, these which pieces go in blocks.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{BLOCK, Pool, lock, paths};

/// Ranges this long or longer are counted in the line ([`line`]).
const LONG: u64 = 16 << 20;

/// MB from a switch's text, in bytes: 0 unset, unreadable or 0; at most
/// `most` MB.
fn mb_of(text: Option<&str>, most: u64) -> u64 {
    text.and_then(|t| t.trim().parse::<u64>().ok()).map_or(0, |mb| mb.min(most) << 20)
}

/// `VICTORY_POOL_OWN_MB` in bytes: 0 off.
fn own_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| mb_of(std::env::var("VICTORY_POOL_OWN_MB").ok().as_deref(), BLOCK >> 20))
}

/// Whether a pooled texture of `len` bytes gets memory of its own
/// (`VICTORY_POOL_OWN_MB`).
pub(super) fn own(len: u64) -> bool {
    own_of(own_bytes(), len)
}

fn own_of(own: u64, len: u64) -> bool {
    own > 0 && len >= own
}

/// `VICTORY_POOL_MUST_FLOOR_MB` in bytes: 0 off.
pub(crate) fn must_floor() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| mb_of(std::env::var("VICTORY_POOL_MUST_FLOOR_MB").ok().as_deref(), 8192))
}

/// `VICTORY_CARD_BREAKDOWN=1` (as `crate::resource::card_breakdown`): the
/// free ranges in the log.
fn breakdown() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BREAKDOWN").is_some_and(|v| v != "0"))
}

/// Since the start: pooled textures sent to memory of their own with room
/// on the card, and their bytes; the same without room (no free piece, and
/// they could not wait); small copies the floor kept out of the blocks.
static OWN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static FLOOR_KEPT: AtomicU64 = AtomicU64::new(0);
/// Blocks made without room since the start, said in the log or not.
static PAST_SAID: AtomicU64 = AtomicU64::new(0);

/// A pooled texture of `len` bytes goes to memory of its own; `past`:
/// without room on the card.
pub(super) fn own_sent(len: u64, past: bool) {
    let i = if past { 2 } else { 0 };
    OWN[i].fetch_add(1, Relaxed);
    OWN[i + 1].fetch_add(len, Relaxed);
}

/// The bytes of the free ranges of `pool`'s blocks (pieces that rest not
/// counted).
pub(super) fn free_bytes<B>(pool: &Pool<B>) -> u64 {
    pool.blocks.iter().flatten().map(|b| b.room).sum()
}

/// Whether a piece of `len` bytes would leave less than `floor` free in the
/// blocks at `now` (pieces that rested long enough made free first); if so
/// it is counted as kept out.
pub(super) fn floor_keeps<B: Clone>(pool: &mut Pool<B>, len: u64, floor: u64, now: u64) -> bool {
    pool.rested(now);
    let keeps = below_floor(free_bytes(pool), len, floor);
    if keeps {
        FLOOR_KEPT.fetch_add(1, Relaxed);
    }
    keeps
}

/// Whether `len` bytes of `free` leave less than `floor` (0: never).
pub(super) fn below_floor(free: u64, len: u64, floor: u64) -> bool {
    floor > 0 && free < len.saturating_add(floor)
}

/// Of `pool`'s free ranges (block `except` left out): the longest, how many
/// are [`LONG`] or longer, how many there are, and their bytes.
fn ranges<B>(pool: &Pool<B>, except: Option<usize>) -> (u64, u64, u64, u64) {
    let mut r = (0, 0, 0, 0);
    for (i, block) in pool.blocks.iter().enumerate() {
        let Some(block) = block else { continue };
        if Some(i) == except {
            continue;
        }
        for &size in block.free.0.values() {
            r.0 = r.0.max(size);
            r.1 += u64::from(size >= LONG);
            r.2 += 1;
            r.3 += size;
        }
    }
    r
}

thread_local! {
    /// A block was made without room on this thread since [`begin`].
    static PAST_HERE: Cell<bool> = const { Cell::new(false) };
}

/// Before a texture's place is looked for.
pub(super) fn begin() {
    PAST_HERE.set(false);
}

/// A block was made without room for the texture made on this thread
/// (`super::new_block`).
pub(super) fn note_past() {
    PAST_HERE.set(true);
}

/// After a texture of `len` bytes at `align` got a piece of block `block`
/// for `path`: with [`breakdown`], if that block was made without room for
/// it, a line saying so (the first 64, then every 16th), with the longest
/// free range of the other blocks then.
pub(super) fn past_placed(len: u64, align: u64, path: paths::Path, block: usize) {
    if !PAST_HERE.replace(false) || !breakdown() {
        return;
    }
    let n = PAST_SAID.fetch_add(1, Relaxed) + 1;
    if n > 64 && !n.is_multiple_of(16) {
        return;
    }
    let (longest, long, all, free) = ranges(&lock(&super::TEXTURES), Some(block));
    tracing::info!(
        "a block of textures made without room (VICTORY_CARD_BREAKDOWN, {n} since the start, the first 64 then every \
         16th): for {:.2} MB at {} KB alignment, a {:?} copy by the path {}; the other blocks then had {:.1} MB free in \
         {all} ranges, the longest {:.2} MB, {long} of 16 MiB or more",
        len as f64 / 1048576.0,
        align >> 10,
        paths::kind(),
        paths::name(path),
        free as f64 / 1048576.0,
        longest as f64 / 1048576.0,
    );
}

/// For the 5-second "texture blocks" line (`crate::host`): the free ranges
/// with [`breakdown`], and what the two switches did; empty with all off.
pub(crate) fn line() -> String {
    let mut s = String::new();
    if breakdown() {
        let (longest, long, all, _) = ranges(&lock(&super::TEXTURES), None);
        s += &format!(
            "; free ranges (VICTORY_CARD_BREAKDOWN): {all}, the longest {:.2} MB, {long} of 16 MiB or more",
            longest as f64 / 1048576.0
        );
    }
    let own = own_bytes();
    if own > 0 {
        let o = OWN.each_ref().map(|n| n.load(Relaxed));
        s += &format!(
            "; pooled textures of {} MB or more sent to memory of their own (VICTORY_POOL_OWN_MB) since the start: {} with \
             room ({} MB), {} without room for want of a free piece ({} MB)",
            own >> 20,
            o[0],
            o[1] >> 20,
            o[2],
            o[3] >> 20
        );
    }
    let floor = must_floor();
    if floor > 0 {
        s += &format!(
            "; small copies kept out of the last {} MB free in the blocks while the card has no room \
             (VICTORY_POOL_MUST_FLOOR_MB) since the start: {}",
            floor >> 20,
            FLOOR_KEPT.load(Relaxed)
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_read_mb_and_are_off_unset() {
        assert_eq!(mb_of(None, 64), 0);
        assert_eq!(mb_of(Some("0"), 64), 0);
        assert_eq!(mb_of(Some("lots"), 64), 0);
        assert_eq!(mb_of(Some(" 16 "), 64), 16 << 20);
        assert_eq!(mb_of(Some("100"), 64), 64 << 20);
        assert_eq!(mb_of(Some("256"), 8192), 256 << 20);
        assert_eq!(mb_of(Some("99999"), 8192), 8192 << 20);
    }

    #[test]
    fn only_textures_as_large_get_memory_of_their_own() {
        assert!(!own_of(0, BLOCK));
        assert!(!own_of(16 << 20, (16 << 20) - 1));
        assert!(own_of(16 << 20, 16 << 20));
        assert!(own_of(16 << 20, BLOCK));
    }

    #[test]
    fn the_floor_keeps_its_bytes_free() {
        const MB: u64 = 1 << 20;
        assert!(!below_floor(0, MB, 0));
        assert!(below_floor(256 * MB, MB, 256 * MB));
        assert!(!below_floor(257 * MB, MB, 256 * MB));
        assert!(below_floor(u64::MAX - 1, u64::MAX, 1));
        let mut pool: Pool<u32> = Pool::new(2);
        let (p, ..) = pool.take(MB, 1 << 16, 0, || Some(1)).unwrap();
        assert_eq!(free_bytes(&pool), BLOCK - MB);
        // 63 MB free: a piece of 1 MB leaves 62, under a floor of 63.
        assert!(floor_keeps(&mut pool, MB, 63 * MB, 0));
        assert!(!floor_keeps(&mut pool, MB, 62 * MB, 0));
        // A piece given back counts once it has rested.
        pool.give(p, 0);
        assert!(floor_keeps(&mut pool, MB, 63 * MB, 1));
        assert!(!floor_keeps(&mut pool, MB, 63 * MB, super::super::REST));
    }

    #[test]
    fn the_ranges_name_the_longest_and_the_long_ones() {
        const MB: u64 = 1 << 20;
        let mut pool: Pool<u32> = Pool::new(4);
        let made = Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        // Block 0: 20 MB taken, 10 MB, 30 MB taken: 4 MB free at the end.
        let a = pool.take(20 * MB, 1 << 16, 0, make).unwrap().0;
        let b = pool.take(10 * MB, 1 << 16, 0, make).unwrap().0;
        pool.take(30 * MB, 1 << 16, 0, make).unwrap();
        pool.give(b, 0);
        pool.rested(super::super::REST);
        assert_eq!(ranges(&pool, None), (10 * MB, 0, 2, 14 * MB));
        pool.give(a, 0);
        pool.rested(super::super::REST);
        assert_eq!(ranges(&pool, None), (30 * MB, 1, 2, 34 * MB));
        // A second block for one that fits no range of the first: 33 MB left.
        pool.take(31 * MB, 1 << 16, 0, make).unwrap();
        assert_eq!(ranges(&pool, None), (33 * MB, 2, 3, 67 * MB));
        assert_eq!(ranges(&pool, Some(1)), (30 * MB, 1, 2, 34 * MB));
        assert_eq!(ranges(&pool, Some(0)), (33 * MB, 1, 1, 33 * MB));
    }
}
