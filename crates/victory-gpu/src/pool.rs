//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// `VICTORY_SMALL_RESERVE_MB`: a block kept for small copies a draw needs.
mod reserve;
pub(crate) use reserve::{reserve_for, reserve_on, reserve_room};
pub(crate) fn reserve_line() -> String {
    reserve::line()
}

/// Texture memory made by path, and `VICTORY_SMALL_HARD_STOP`.
pub(crate) mod paths;

/// `VICTORY_POOL_OWN_MB`, `VICTORY_POOL_MUST_FLOOR_MB`, and the free ranges
/// in the log (`VICTORY_CARD_BREAKDOWN=1`).
mod frag;
pub(crate) use frag::{line as gaps, must_floor};

/// The [`paths::Path`] of the texture made on this thread now.
fn path_now() -> paths::Path {
    paths::path_of(FREE_ONLY.get(), reserve::first(), CAN_WAIT.get(), SMALL_IF_NEW.get(), paths::caller())
}

/// The texture made on this thread waits for a place ([`waits`]).
fn note_waited() {
    WAITED.set(true);
}

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them. [`staging_kept`] reads it from the
/// environment.
const STAGING_KEPT: usize = 8;

/// How many empty staging blocks are kept at most (`VICTORY_STAGING_KEPT`,
/// 0 to [`SPARE_KEPT`]; unset: [`STAGING_KEPT`], 8, as before). Each is 64
/// MiB of upload memory, the PC's, and counts against Windows' commit: with
/// under a gigabyte of commit left in play on a 31 GB PC (run d1: 872 MB).
/// Never more are kept than the card's rule for empty blocks keeps
/// (`SPARES`, 2 to 64 by the card's headroom and the PC's free RAM) nor,
/// below 2 GiB of commit left, than 2 ([`staging_cap`]); so keeping N gives
/// back up to (min(SPARES, 8) - N) * 64 MiB, nothing where those rules
/// already keep N or fewer. The cost is blocks made and let go again during
/// world loads, when staging comes and goes in bursts. The memory line
/// shows what is kept ([`staging_fill`]).
fn staging_kept() -> usize {
    static KEPT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| parse_staging_kept(std::env::var("VICTORY_STAGING_KEPT").ok().as_deref()))
}

fn parse_staging_kept(text: Option<&str>) -> usize {
    text.and_then(|t| t.trim().parse::<usize>().ok()).map_or(STAGING_KEPT, |n| n.min(SPARE_KEPT))
}
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
/// How many empty staging blocks the PC's commit allows now
/// ([`staging_cap`]).
static STAGING_CAP: AtomicUsize = AtomicUsize::new(SPARE_KEPT);

/// Empty staging blocks the PC's commit allows: [`SPARE`] once less than 2
/// GiB is left to commit (staging is the PC's memory, which the card's rule
/// does not weigh: the PC can have free RAM while its commit is all but
/// gone), else no bound.
fn staging_cap(commit_left: Option<u64>) -> usize {
    match commit_left {
        Some(left) if left < 2 << 30 => SPARE,
        _ => SPARE_KEPT,
    }
}

/// Sets how many empty blocks stay, by the card's remaining headroom below
/// 85 % of its DXGI budget ([`crate::host::keep_freed`]), clamped to
/// `SPARE..=SPARE_KEPT`. Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let mut cap = spares(memory, crate::host::keep_freed());
    // Every 64 MiB D3D12 texture heap commits 64 MiB in Windows WDDM private
    // commit. Under RAM pressure, avoid hoarding up to 4 GiB of empty blocks.
    if let Some(avail) = crate::host::available_physical_ram() {
        let ram_cap = if avail < 4 << 30 {
            SPARE
        } else if avail < 8 << 30 {
            6
        } else {
            SPARE_KEPT
        };
        cap = cap.min(ram_cap);
    }
    SPARES.store(cap, Ordering::Relaxed);
    STAGING_CAP.store(staging_cap(crate::host::available_commit()), Ordering::Relaxed);
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    let Some([budget, used, ..]) = memory else {
        return SPARE;
    };
    if !keep {
        return SPARE;
    }
    let ceiling = (u128::from(budget) * 85 / 100) as u64;
    let headroom = ceiling.saturating_sub(used);
    let fit = (headroom / 2 / BLOCK) as usize;
    fit.clamp(SPARE, SPARE_KEPT)
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// Whether a new block of textures is made only while the card has room for
/// it (on by default; `VICTORY_POOL_GATE=0`: whenever no block has room, as
/// before).
///
/// A block is 64 MiB and goes back to the card only when its last texture
/// does ([`Pool::rested`]). The texture queue and the sweep
/// (`crate::resource::room`, `let_go_idle`) weighed the card's use *less the
/// free part of the blocks*, so whenever a texture fitted no free piece
/// (pieces rest for 2.5 s, and a large texture wants one unbroken range) a
/// new block was made beside them and the card's use went up for good. With
/// this a block is made only while the card's whole use, with that block and
/// with what is still to come of render targets and buffer copies, stays
/// under the queue's line (`crate::resource::block_room`). Without that room
/// a texture goes into a free piece of a block there is, or it waits: the
/// texture pass leaves its slot due (`draw.rs` `heap_textures`; the slot
/// shows what it showed), and the queue and the sweep then go by the free
/// part of the blocks (`crate::resource::weighed`). A texture that cannot
/// wait (a draw reads it through a table now, or a bake) still gets its
/// block ([`PAST`]). Nothing is moved, and nothing is given back that was
/// not before.
pub(crate) fn gate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_GATE").is_none_or(|v| v != "0"))
}

/// Whether a piece is cut from the fullest block that has room for it
/// (`VICTORY_POOL_FULLEST=1`; off by default here: from the first block
/// with room, as before).
///
/// Once no block can be made ([`gate`]) the blocks there are must do. A
/// block that holds little gets nothing new while a fuller one has room: it
/// keeps its long free ranges for the large textures, and it empties as its
/// textures go, and an empty block goes back to the card by the rule there
/// was ([`Pool::rested`]). From the first block with room, every block gets
/// small textures into its holes and stays.
///
/// (Upstream's code has it on unless `=0`, and its launcher sets `=0`; this
/// build has no launcher, so the code default is off. It also uses pieces
/// that finished resting inside blocks still in use more often, which would
/// muddy a hunt for texels that differ from run to run.)
fn fullest() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_FULLEST").is_some_and(|v| v != "0"))
}

/// What had no place: `known` if a piece of `len` bytes at `align` would
/// have none where that had none, else this one.
fn smaller(known: Option<(u64, u64)>, len: u64, align: u64) -> (u64, u64) {
    match known {
        Some((l, a)) if l <= len && a <= align => (l, a),
        _ => (len, align),
    }
}

/// Whether a block may be made for a piece that fits none ([`gate`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Grow {
    /// The card has room: as before, and blocks ahead too.
    Yes,
    /// It has none, and the texture cannot wait: a block for it, none ahead.
    Must,
    /// It has none, and the texture can wait ([`waiting`]): no block.
    No,
}

/// Since the start: blocks of textures made; times a block was not made for
/// want of room on the card (a texture then waited); blocks made without
/// that room for a texture that could not wait.
pub(crate) static BLOCKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const MADE: usize = 0;
const NOT_MADE: usize = 1;
const PAST: usize = 2;

/// Whether the card had no room for a new block when last asked
/// (`crate::resource::block_room`): the free pieces of the blocks are then
/// all the room there is for textures.
static FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`FULL`].
pub(crate) fn full() -> bool {
    gate() && FULL.load(Ordering::Relaxed)
}

/// `crate::resource::block_room`'s answer, for [`full`].
pub(crate) fn note_full(full: bool) {
    FULL.store(full, Ordering::Relaxed);
}

/// Whether the card has room for a new block of textures
/// (`crate::resource::block_room`), as it was at most a tenth of a second
/// ago.
fn may_grow() -> bool {
    if !gate() {
        return true;
    }
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit (as `crate::resource::room_lately`).
    static LAST: AtomicU64 = AtomicU64::new(0);
    let tenth = now() / 100 + 1;
    let last = LAST.load(Ordering::Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = crate::resource::block_room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Ordering::Relaxed);
    room
}

thread_local! {
    /// The texture being made on this thread can wait for a place
    /// ([`waiting`]), and the last one asked for did ([`waits`]).
    static CAN_WAIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static WAITED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The texture being made on this thread is the whole copy of one a
    /// draw needs now, which may be made small instead ([`small_if_new`]).
    static SMALL_IF_NEW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The texture being made on this thread goes into a free piece of a
    /// block there is or is not made ([`in_free`]).
    static FREE_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `make`, which may make a host texture, as [`waiting`] does, but
/// never with new memory of the card: no block is made for it whatever room
/// the card has, nor memory of its own ([`own_refused`]). If no block has a
/// place for it, it is not made, and the second value returned says so.
/// `VICTORY_SMALL_IN_FREE=1`: a small copy the card past 97 % of its budget
/// would refuse (`crate::resource::small_room`).
pub(crate) fn in_free<T>(make: impl FnOnce() -> T) -> (T, bool) {
    let was = FREE_ONLY.replace(true);
    let made = waiting(make);
    FREE_ONLY.set(was);
    made
}

/// Within [`in_free`]: a texture not made in a block is not made with
/// memory of its own either, and is noted as not made ([`waits`]). False
/// outside it.
pub(crate) fn own_refused() -> bool {
    let refused = FREE_ONLY.get();
    if refused {
        WAITED.set(true);
    }
    refused
}

/// Whether a piece of `len` bytes at 64 KiB (as a texture is placed unless
/// [`small_placement`]) would find a place in a free range of a block there
/// is now, without a block made (a look only: nothing is taken). Pieces
/// still resting are not counted, nor ranges known to fit no piece as long
/// ([`Pool::no_fit`]). A probe: the texture's host bytes are the host's to
/// say, and its making ([`in_free`]) decides.
pub(crate) fn fits_free(len: u64) -> bool {
    let len = len.max(1).next_multiple_of(1 << 16);
    // (`VICTORY_POOL_MUST_FLOOR_MB` without room on the card: not past the
    // floor, as the making, [`frag`].)
    let floor = if must_floor() > 0 && !may_grow() { must_floor() } else { 0 };
    Ripe::now().pooled(len) && {
        let pool = lock(&TEXTURES);
        (floor == 0 || !frag::below_floor(frag::free_bytes(&pool), len, floor)) && pool.fits(len, 1 << 16)
    }
}

/// Whether a texture of `len` bytes whole is one the blocks place at all
/// (else [`fits_free`] is false for it whatever is free).
pub(crate) fn placeable(len: u64) -> bool {
    Ripe::now().pooled(len.max(1).next_multiple_of(1 << 16))
}

/// Whether the texture being made on this thread can wait ([`waiting`]).
pub(crate) fn can_wait() -> bool {
    CAN_WAIT.get()
}

/// Runs `make`, which makes the whole host copy of a texture a draw needs
/// now (`crate::resource::must_small`, `VICTORY_MUST_SMALL=1`): if no block
/// has a place for it and it would take new memory of the card past the
/// line `crate::resource::must_small_past` draws (a block made for it, as a
/// texture that cannot wait is given, or memory of its own: [`own_past`]),
/// it is not made, and the second value returned says so: a copy of its
/// small levels is made instead.
pub(crate) fn small_if_new<T>(make: impl FnOnce() -> T) -> (T, bool) {
    let was = SMALL_IF_NEW.replace(true);
    WAITED.set(false);
    let made = make();
    SMALL_IF_NEW.set(was);
    (made, WAITED.replace(false))
}

/// Within [`small_if_new`] (and not [`waiting`]): whether a texture of
/// `len` bytes made with memory of its own would go past the line; if so
/// it is noted as not made ([`waits`]). False otherwise.
pub(crate) fn own_past(len: u64) -> bool {
    let past = SMALL_IF_NEW.get() && !CAN_WAIT.get() && crate::resource::must_small_past(len);
    if past {
        WAITED.set(true);
    }
    past
}

/// Runs `make`, which may make a host texture that can wait: if no block
/// has a place for it and the card has no room for a new block ([`gate`]),
/// it is not made, and the second value returned says so. Only the pass
/// over textures picked by index asks this way: it leaves the slot due.
pub(crate) fn waiting<T>(make: impl FnOnce() -> T) -> (T, bool) {
    let was = CAN_WAIT.replace(true);
    WAITED.set(false);
    let made = make();
    CAN_WAIT.set(was);
    (made, WAITED.replace(false))
}

/// Within [`waiting`]: whether the texture this thread just asked a block
/// for ([`texture`]) was not made for want of a place. (False outside it.)
pub(crate) fn waits() -> bool {
    WAITED.get()
}

/// The longest a texture picked by index waits for a place in a block
/// ([`waiting`]) before it takes one that cannot wait (and gets its block,
/// counted in [`PAST`]): `VICTORY_POOL_WAIT_MS` (5,000, two rests; 0: no
/// end, as the gate came).
///
/// While the gate is closed the queue and the sweep weigh the free bytes of
/// the blocks, not the free ranges: with them split into holes, a large
/// texture (a 4096² BC7 with its levels, 22 MB) finds no range long enough,
/// the queue says there is room, and the sweep lets nothing go. Nothing
/// else ever made room for it, and its slot stayed black or stale.
fn wait_most() -> Option<u64> {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_POOL_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2 * REST)
    });
    (most != 0).then_some(most)
}

/// Textures picked by index (by their title object) that wait for a place,
/// and since when (ms).
static WAITING_SINCE: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> =
    std::sync::LazyLock::new(Default::default);

/// Textures that waited [`wait_most`] and then took a place that could not
/// wait, since the start (for the log).
pub(crate) static WAITED_LONG: AtomicU64 = AtomicU64::new(0);

/// After a [`waiting`] look at the texture `key`, whose texture `waited`
/// for a place or did not: whether it has waited long enough
/// ([`wait_most`]) and is now asked for as one that cannot wait.
pub(crate) fn waited_long(key: usize, waited: bool) -> bool {
    let Some(most) = wait_most() else {
        return false;
    };
    let long = waited_long_at(&mut lock_since(), key, waited, now(), most);
    if long {
        let n = WAITED_LONG.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!("textures picked by index that waited {most} ms for a place in a block and got one: {n}");
        }
    }
    long
}

fn lock_since() -> std::sync::MutexGuard<'static, std::collections::HashMap<usize, u64>> {
    WAITING_SINCE.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`waited_long`] on `since` at `now` with a limit of `most` ms. Entries
/// a minute old are dropped once there are many (textures that went).
fn waited_long_at(since: &mut std::collections::HashMap<usize, u64>, key: usize, waited: bool, now: u64, most: u64) -> bool {
    if !waited {
        since.remove(&key);
        return false;
    }
    if since.len() >= 1 << 16 {
        since.retain(|_, &mut at| now.saturating_sub(at) < 60_000);
    }
    let first = *since.entry(key).or_insert(now);
    if now.saturating_sub(first) >= most {
        since.remove(&key);
        return true;
    }
    false
}

/// The smallest piece (bytes, alignment) that waited for a place lately,
/// and when (ms): the sweep weighs the free ranges that can hold it
/// ([`usable_room`]).
static WANTED: Mutex<Option<(u64, u64, u64)>> = Mutex::new(None);

/// A piece waited (`len` bytes at `align`) at `now`.
fn wanted(len: u64, align: u64, now: u64) {
    let mut wanted = lock(&WANTED);
    *wanted = Some(match *wanted {
        Some((l, a, at)) if now.saturating_sub(at) < 2 * REST && (l, a) <= (len, align) => (l, a, now),
        _ => (len, align, now),
    });
}

/// While a texture waited for a place within the last two rests: the bytes
/// of the free ranges of the blocks that could hold the smallest that did
/// ([`WANTED`]). The rest of the free bytes are holes nothing waiting fits:
/// the sweep (`crate::resource::let_go_idle`) lets idle textures go so
/// that ranges join. `None` otherwise, and for all but one sweep in two
/// rests: what the sweep lets go comes free only once it has rested (and
/// joins a long range only if its neighbours went too), so every sweep in
/// between would find the same short ranges and let go more and more.
/// (A texture that still waits ends its wait itself, [`waited_long`].)
pub(crate) fn usable_room() -> Option<u64> {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let (len, align, at) = (*lock(&WANTED))?;
    let now = now();
    let last = LAST.load(Ordering::Relaxed);
    if now.saturating_sub(at) >= 2 * REST
        || (last != 0 && now.saturating_sub(last) < 2 * REST)
        || LAST.compare_exchange(last, now.max(1), Ordering::Relaxed, Ordering::Relaxed).is_err()
    {
        return None;
    }
    Some(lock(&TEXTURES).usable(len, align))
}

/// For the log: the blocks of textures and the bytes of them free now; by
/// how full each is, the blocks that hold under a quarter of a block, a
/// quarter to a half, a half to three quarters, and more, each with the
/// bytes those blocks hold; and the blocks given back to the card since the
/// start. (A piece given back counts as held until it has rested.)
pub(crate) fn fill() -> [u64; 11] {
    let pool = lock(&TEXTURES);
    let mut f = [0u64; 11];
    for block in pool.blocks.iter().flatten() {
        let holds = BLOCK.saturating_sub(block.room);
        f[0] += 1;
        f[1] += block.room;
        let quarter = (holds * 4 / BLOCK).min(3) as usize;
        f[2 + 2 * quarter] += 1;
        f[3 + 2 * quarter] += holds;
    }
    f[10] = pool.given;
    f
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
    /// Whether a block may be made ([`gate`]), and whether the fullest
    /// block with room is taken first ([`fullest`]).
    grow: Grow,
    fullest: bool,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0, grow: Grow::Yes, fullest: false };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)), grow: Grow::Yes, fullest: fullest() }
    }

    /// Whether a piece of `len` bytes is cut from a block at all.
    fn pooled(self, len: u64) -> bool {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        len != 0 && len <= if self.ahead > 0 { BLOCK } else { BLOCK / 2 }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The bytes of `free`.
    room: u64,
    /// The smallest piece (bytes, alignment) its free ranges had no place
    /// for since one last came free in it (as [`Pool::no_fit`]): a block
    /// nearly full is asked first ([`fullest`]), and was looked through
    /// for every piece.
    no_fit: Option<(u64, u64)>,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    /// The smallest piece (bytes, alignment) that fitted no block since a
    /// piece last came free or a block was made: one as long and as aligned
    /// fits none either and is not looked for again ([`gate`]: a texture
    /// that waits asks again and again).
    no_fit: Option<(u64, u64)>,
    /// Blocks given back since the start.
    given: u64,
    /// Blocks of the PC's memory (staging): empty ones kept are bounded by
    /// the PC's commit too ([`STAGING_CAP`]).
    pc: bool,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool { blocks: Vec::new(), resting: VecDeque::new(), spare: 0, most, no_fit: None, given: 0, pc: false }
    }

    /// A pool of blocks of the PC's memory ([`Pool::pc`]).
    const fn of_pc(most: usize) -> Pool<B> {
        Pool { blocks: Vec::new(), resting: VecDeque::new(), spare: 0, most, no_fit: None, given: 0, pc: true }
    }

    /// The most empty blocks kept now: the pool's own most, the card's rule
    /// ([`SPARES`]) and for the PC's memory its commit ([`STAGING_CAP`]).
    fn kept(&self) -> usize {
        let most = SPARES.load(Ordering::Relaxed).min(self.most);
        if self.pc { most.min(STAGING_CAP.load(Ordering::Relaxed)) } else { most }
    }

    fn empty(&self) -> usize {
        self.blocks.iter().flatten().filter(|b| b.free.whole(BLOCK)).count()
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        if !ripe.pooled(len) {
            return None;
        }
        self.rested(now);
        // Known to fit no block there is ([`Pool::no_fit`]).
        let known = self.no_fit.is_some_and(|(l, a)| len >= l && align >= a);
        let mut found = None;
        if known {
            // Not looked for.
        } else if ripe.fullest {
            // The fullest block with room first ([`fullest`]); of two as
            // full, the first.
            let fits = |b: &&Block<B>| ripe.is(b) && b.room >= len && !b.no_fit.is_some_and(|(l, a)| len >= l && align >= a);
            let mut order: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| b.as_ref().filter(fits).map(|b| (b.room, i))).collect();
            order.sort_unstable();
            for (_, i) in order {
                let Some(block) = self.blocks[i].as_mut() else { continue };
                if let Some(start) = block.free.take(len, align) {
                    found = Some((i, start));
                    break;
                }
                block.no_fit = Some(smaller(block.no_fit, len, align));
            }
        } else {
            for (i, block) in self.blocks.iter_mut().enumerate() {
                if let Some(block) = block
                    && ripe.is(block)
                    && let Some(start) = block.free.take(len, align)
                {
                    found = Some((i, start));
                    break;
                }
            }
        }
        if found.is_none() && !known && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        let (i, start) = match found {
            Some(found) => found,
            None => {
                if !known {
                    // (Every block was looked at: all are ripe without
                    // blocks ahead, and with them the oldest were asked.)
                    self.no_fit = Some(smaller(self.no_fit, len, align));
                }
                // No block without room on the card for a texture that can
                // wait ([`gate`]).
                if ripe.grow == Grow::No {
                    return None;
                }
                let i = self.add(make()?, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if let Some(block) = self.blocks[i].as_mut() {
            block.room -= len;
        }
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(BLOCK)).count();
            // (None ahead without room on the card: [`gate`].)
            if empty < ripe.ahead
                && ripe.grow == Grow::Yes
                && let Some(memory) = make()
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] =
            Some(Block { memory, free: Ranges::new(BLOCK), room: BLOCK, no_fit: None, used_to: 0, made, since: crate::host::now_ms() });
        self.no_fit = None;
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                block.room += piece.len;
                block.no_fit = None;
                any |= block.free.whole(BLOCK);
            }
            self.no_fit = None;
        }
        // (Without a piece given back too, once there is less room.)
        let most = self.kept();
        if any || most < self.spare {
            self.spare = most;
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(BLOCK)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                        self.given += 1;
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// Whether a free range of a block has a place for `len` bytes at a
    /// multiple of `align` ([`fits_free`]): a look, nothing taken. Not one
    /// as long and as aligned as a piece that fitted none ([`Pool::no_fit`]).
    fn fits(&self, len: u64, align: u64) -> bool {
        let align = align.max(1);
        if self.no_fit.is_some_and(|(l, a)| len >= l && align >= a) {
            return false;
        }
        self.blocks
            .iter()
            .flatten()
            .filter(|b| b.room >= len)
            .flat_map(|b| b.free.0.iter())
            .any(|(&start, &size)| start.next_multiple_of(align) + len <= start + size)
    }

    /// The bytes of the free ranges that have a place for `len` bytes at a
    /// multiple of `align` ([`usable_room`]).
    fn usable(&self, len: u64, align: u64) -> u64 {
        let align = align.max(1);
        self.blocks
            .iter()
            .flatten()
            .flat_map(|b| b.free.0.iter())
            .filter(|&(&start, &size)| start.next_multiple_of(align) + len <= start + size)
            .map(|(_, &size)| size)
            .sum()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
static STAGING: std::sync::LazyLock<Mutex<Pool<Upload>>> = std::sync::LazyLock::new(|| {
    let most = staging_kept();
    tracing::info!(
        "staging blocks: keeping at most {most} empty (VICTORY_STAGING_KEPT{}), fewer by the card's rule and below 2 GiB \
         of the PC's commit left",
        if std::env::var_os("VICTORY_STAGING_KEPT").is_some() { "" } else { " unset: 8" }
    );
    Mutex::new(Pool::of_pc(most))
});
/// Staging blocks made since the start.
static STAGING_MADE: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (lock(&TEXTURES).blocks() as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), lock(&*STAGING).blocks() as u64 * (BLOCK >> 20)]
}

/// For the memory line, of the staging blocks: how many there are, how
/// many of them are empty, the most empty ones kept now ([`Pool::kept`]),
/// the most `VICTORY_STAGING_KEPT` keeps, the card's rule ([`SPARES`]), the
/// PC's commit's ([`STAGING_CAP`]); and since the start how many were made
/// and given back.
pub(crate) fn staging_fill() -> [u64; 8] {
    let pool = lock(&*STAGING);
    [
        pool.blocks() as u64,
        pool.empty() as u64,
        pool.kept() as u64,
        pool.most as u64,
        SPARES.load(Ordering::Relaxed) as u64,
        STAGING_CAP.load(Ordering::Relaxed) as u64,
        STAGING_MADE.load(Ordering::Relaxed),
        pool.given,
    ]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&*STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (piece, memory, again) = lock(&*STAGING).take(bytes, 512, now(), || {
        let (buffer, data) = host.upload_buffer(BLOCK)?;
        STAGING_MADE.fetch_add(1, Ordering::Relaxed);
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            // (A piece of the reserve: back there, [`reserve`].)
            if gone.piece.block == reserve::RESERVE {
                reserve::give(gone.piece);
            } else {
                HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
                lock(&TEXTURES).give(gone.piece, now());
            }
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (`VICTORY_POOL_SMALL=1`; otherwise
/// at multiples of 64 KiB, as every other texture).
///
/// The two device losses of the night of 2026-11-25 with the pool in the
/// report (runs steps-ab2 and start-3) faulted in the same kind of texture:
/// 256x256, block-compressed, 7 levels, placed at a 4 KiB multiple that is no
/// 64 KiB one (offsets 0x406000 and 0x3fe6000 of their blocks), never used
/// before, read by the card the moment its slot was made; the descriptor's
/// base of both lies 0xa000 into the piece, on a 64 KiB multiple, and its
/// first level of 32 KiB from there ends 0x2000 past the piece. Why the card
/// faulted there is not proven; textures at 64 KiB multiples have none of
/// that, for some memory (at most 60 KiB a small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_some_and(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly.
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            // (Debug only: it assumes a texture's address is its block's
            // start and its piece's offset, which this driver does not
            // keep: 56 false alarms in run pool-1.)
            tracing::debug!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// The private data key under which a texture placed in a block holds the
/// object that gives its piece back ([`give_back_with`]).
const RECLAIM_KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);

/// Whether `texture` holds a piece of a block: it was placed in one
/// ([`give_back_with`]; a piece it could not be made to give back is held
/// too).
fn holds_piece(texture: &ID3D12Resource) -> bool {
    let mut size = 0u32;
    // SAFETY: with no buffer, only `size` is written (and nothing AddRefs).
    unsafe { texture.GetPrivateData(&RECLAIM_KEY, &mut size, None) }.is_ok()
}

/// Whether `texture` was placed inside a pool block, so a D3D12 aliasing
/// barrier may name it. D3D12 allows those only on placed and reserved
/// resources, so a texture the pool could not place (a committed fallback)
/// must not be named by one: upstream saw `Close()` fail with
/// `E_INVALIDARG` (upstream cc3b4655).
pub(crate) fn is_pooled(texture: &ID3D12Resource) -> bool {
    on() && holds_piece(texture)
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    let made = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture
            .SetPrivateDataInterface(&RECLAIM_KEY, &object)
            .is_err()
        {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
            // Still placed in a block ([`is_pooled`]): its first upload is
            // named by the aliasing barrier, as the piece may have held
            // another texture.
            let placed = 1u8;
            let _ =
                texture.SetPrivateData(&RECLAIM_KEY, 1, Some(std::ptr::from_ref(&placed).cast()));
        }
    }
}

/// A new block of textures ([`texture`]); `must`: made without room on the
/// card for a texture that cannot wait ([`PAST`]).
fn new_block(device: &ID3D12Device, must: bool, path: paths::Path) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: BLOCK,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        tracing::warn!(error = %e, "no block of texture memory");
    }
    if let Some(h) = &heap
        && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
    {
        tracing::warn!(error = %e, "a block of texture memory is not resident");
        return None;
    }
    if heap.is_some() {
        BLOCKS[MADE].fetch_add(1, Ordering::Relaxed);
        paths::block_made(path, must);
        if must {
            // `VICTORY_SWEEP_URGENT=1`: the sweep at the next submission (a
            // store; no sweep here, under the pool's locks).
            crate::resource::sweep_urgent_note();
            frag::note_past();
            let n = BLOCKS[PAST].fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    "blocks of textures made without room on the card, for textures that could not wait (read through a \
                     table now, baked, or waited too long for a place): {n}"
                );
            }
        }
    }
    heap
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    // Whether a block may be made for it if it fits none ([`gate`]).
    WAITED.set(false);
    let mut ripe = Ripe::now();
    // (A whole copy a draw needs that may be made small instead, whose
    // block would go past the line: none, [`small_if_new`].)
    let small_instead = SMALL_IF_NEW.get() && !CAN_WAIT.get();
    let grows = may_grow();
    ripe.grow = match (grows, CAN_WAIT.get()) {
        (true, _) => Grow::Yes,
        (false, false) if small_instead && crate::resource::must_small_past(BLOCK) => Grow::No,
        (false, false) => Grow::Must,
        (false, true) => Grow::No,
    };
    // (Into a free piece only: [`in_free`].)
    if FREE_ONLY.get() {
        ripe.grow = Grow::No;
    }
    // (`VICTORY_SMALL_HARD_STOP`: the card at its budget, a copy it holds
    // goes into a free piece of a block or the reserve, else it waits:
    // [`paths`]. Not one made into a free piece only, [`in_free`]: it never
    // makes memory, and is not counted as held.)
    let held = !FREE_ONLY.get() && paths::held_now();
    if held {
        ripe.grow = Grow::No;
    }
    // (By path: [`paths`].)
    let path = path_now();
    // (`VICTORY_POOL_OWN_MB`: a large one gets memory of its own with room
    // on the card; without, a free piece first, and memory of its own, not
    // a block, if it cannot wait: [`frag`].)
    let own = frag::own(info.SizeInBytes) && ripe.pooled(info.SizeInBytes);
    if own && ripe.grow == Grow::Yes {
        frag::own_sent(info.SizeInBytes, false);
        return None;
    }
    let own_must = own && ripe.grow == Grow::Must;
    if own_must {
        ripe.grow = Grow::No;
    }
    // (`VICTORY_POOL_MUST_FLOOR_MB`: without room on the card, a small copy
    // that can wait leaves the floor free in the blocks, [`frag`].)
    let small = FREE_ONLY.get() || (CAN_WAIT.get() && paths::kind() == paths::Kind::Small);
    let floor = if !grows && small { must_floor() } else { 0 };
    let floor_kept = floor > 0 && frag::floor_keeps(&mut lock(&TEXTURES), info.SizeInBytes, floor, now());
    frag::begin();
    // (`VICTORY_SMALL_RESERVE_MB`: the small copy of a texture a draw needs,
    // which would get a block without room, looks for a free piece of a
    // block first, then the reserve, and only then gets its block.)
    reserve::ensure(device);
    let reserve_first = ripe.grow == Grow::Must && reserve::first();
    if reserve_first {
        ripe.grow = Grow::No;
    }
    let mut taken = if floor_kept {
        None
    } else {
        lock(&TEXTURES).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), ripe, || {
            new_block(device, ripe.grow == Grow::Must, path)
        })
    };
    if taken.is_none() && reserve_first {
        if let Some(made) = reserve::take(device, &d, &info, state, false) {
            return Some(made);
        }
        ripe.grow = Grow::Must;
        taken =
            lock(&TEXTURES).take_ripe(info.SizeInBytes, info.Alignment.max(1), now(), ripe, || new_block(device, true, path));
    }
    // (`VICTORY_POOL_OWN_MB`: no free piece, and it cannot wait.)
    if taken.is_none() && own_must {
        frag::own_sent(info.SizeInBytes, true);
        crate::resource::sweep_urgent_note();
        return None;
    }
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let Some((piece, heap, again)) = taken else {
        // (`VICTORY_SMALL_RESERVE_MB`: a small copy a draw needs that found
        // no place in a block, into a piece of the reserve; one the hard
        // stop holds, too.)
        if !reserve_first
            && ripe.pooled(info.SizeInBytes)
            && let Some(made) = reserve::take(device, &d, &info, state, held)
        {
            return Some(made);
        }
        // (Held at the budget: it waits, and nothing below makes it, not
        // with memory of its own either. Not weighed by the sweep.)
        if held {
            WAITED.set(true);
            paths::held(!ripe.pooled(info.SizeInBytes));
            return None;
        }
        // Not made for want of a place (and not for its size): it waits.
        if ripe.grow == Grow::No && ripe.pooled(info.SizeInBytes) && (small_instead || FREE_ONLY.get() || floor_kept) {
            // Made small instead: not one that waits for a block. (Nor one
            // made into a free piece only, [`in_free`]: not counted, nor
            // weighed by the sweep, [`wanted`]. Nor one the floor kept out,
            // [`frag`]: not for want of a range long enough.)
            WAITED.set(true);
        } else if ripe.grow == Grow::No && ripe.pooled(info.SizeInBytes) {
            BLOCKS[NOT_MADE].fetch_add(1, Ordering::Relaxed);
            WAITED.set(true);
            wanted(info.SizeInBytes, info.Alignment.max(1), now());
        }
        return None;
    };
    // (`VICTORY_CARD_BREAKDOWN=1`: a block made without room for it, [`frag`].)
    frag::past_placed(info.SizeInBytes, info.Alignment.max(1), path, piece.block);
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                where_the_card_reads(&heap, &made, piece);
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_blocks_kept_follow_the_pc_s_commit() {
        assert_eq!(staging_cap(None), SPARE_KEPT);
        assert_eq!(staging_cap(Some(1 << 30)), SPARE);
        assert_eq!(staging_cap(Some((2 << 30) - 1)), SPARE);
        assert_eq!(staging_cap(Some(2 << 30)), SPARE_KEPT);
        let card: Pool<u32> = Pool::new(8);
        let pc: Pool<u32> = Pool::of_pc(8);
        let spares = SPARES.load(Ordering::Relaxed);
        assert_eq!(card.kept(), spares.min(8));
        assert_eq!(pc.kept(), spares.min(8).min(STAGING_CAP.load(Ordering::Relaxed)));
    }

    #[test]
    fn staging_blocks_kept_come_from_the_switch() {
        assert_eq!(parse_staging_kept(None), 8);
        assert_eq!(parse_staging_kept(Some("2")), 2);
        assert_eq!(parse_staging_kept(Some(" 0 ")), 0);
        assert_eq!(parse_staging_kept(Some("1000")), SPARE_KEPT);
        assert_eq!(parse_staging_kept(Some("lots")), 8);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        const GIB: u64 = 1 << 30;
        // 24 GiB card with ample headroom: unchanged at SPARE_KEPT (64 blocks = 4 GiB).
        assert_eq!(spares(Some([24 * GIB, 10 * GIB, 0, 0]), true), SPARE_KEPT);
        // 16 GiB-class card (15.3 GiB budget) at 12 GiB used: ~8 blocks (~512 MiB) instead of 4 GiB.
        assert_eq!(spares(Some([15_300 << 20, 12 * GIB, 0, 0]), true), 5);
        assert_eq!(spares(Some([15_667 << 20, 12 * GIB, 0, 0]), true), 8);
        // 8 GiB-class card (7.25 GiB budget) at 5.5 GiB used: 5 blocks (320 MiB) instead of 4 GiB.
        assert_eq!(spares(Some([7424 << 20, 5632 << 20, 0, 0]), true), 5);
        // Tight headroom, at/above 85 %, zero budget, keep=false, or None: floor at SPARE (2 blocks).
        assert_eq!(spares(Some([24 * GIB, 20 * GIB, 0, 0]), true), 3);
        assert_eq!(spares(Some([100 * GIB, 85 * GIB, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100 * GIB, 95 * GIB, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([0, 0, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([24 * GIB, 2 * GIB, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2, ..Ripe::ALL };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A texture placed in a heap holds no reference to it that its count
    /// shows (this host, 2026-11-25: 1 before placing, 1 with the texture):
    /// the pool must not count on one, and does not (a block goes only with
    /// every piece back and rested, [`Pool::rested`]). Said here, and the
    /// count is the same again once the texture went.
    #[test]
    fn a_placed_texture_holds_its_heap() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: 1 << 20,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        let heap = heap.unwrap();
        let before = crate::host::references(&heap);
        let texture_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a live heap, a valid description.
        unsafe { host.device.CreatePlacedResource(&heap, 0, &texture_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.unwrap();
        let made = made.unwrap();
        let held = crate::host::references(&heap);
        println!("heap references: {before} before placing, {held} with a texture in it");
        assert!(held >= before);
        drop(made);
        assert_eq!(crate::host::references(&heap), before);
    }

    /// Only a texture that holds a piece of a block is pooled, so only it is
    /// named by the aliasing barrier before its first upload: a committed
    /// texture is not.
    #[test]
    fn only_a_texture_with_a_piece_is_pooled() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let texture_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a valid description.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &texture_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        }
        .unwrap();
        let made = made.unwrap();
        assert!(!holds_piece(&made));
        // As `give_back_with` marks one: an object held under the key (here
        // the device, not a piece's, so nothing is given back).
        let object: IUnknown = host.device.cast().unwrap();
        // SAFETY: a live object; the texture takes its own reference.
        unsafe { made.SetPrivateDataInterface(&RECLAIM_KEY, &object) }.unwrap();
        assert!(holds_piece(&made));
        drop(made);
        // One whose object could not be held is marked with a byte.
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a valid description.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &texture_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        }
        .unwrap();
        let made = made.unwrap();
        let placed = 1u8;
        // SAFETY: one byte copied by the runtime.
        unsafe { made.SetPrivateData(&RECLAIM_KEY, 1, Some(std::ptr::from_ref(&placed).cast())) }
            .unwrap();
        assert!(holds_piece(&made));
    }

    /// Without room on the card no block is made for a texture that can
    /// wait: it gets a free piece of a block there is, or none; one that
    /// cannot wait gets its block, and none is made ahead.
    #[test]
    fn no_block_is_made_without_room_for_a_texture_that_can_wait() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let ripe = |grow| Ripe { ahead: 2, grow, ..Ripe::ALL };
        let quarter = BLOCK / 4;
        // With room: a block for it and one ahead each time, as before.
        let (first, _, _) = pool.take_ripe(quarter, 65536, 0, ripe(Grow::Yes), make).unwrap();
        assert_eq!((pool.blocks(), made.get()), (2, 2));
        // Without: the free pieces of the blocks there are, and no block
        // ahead (the second block is the only empty one).
        for _ in 0..7 {
            assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_some());
        }
        assert_eq!((pool.blocks(), made.get()), (2, 2));
        // Nothing fits: it waits, and so does every piece as long, without
        // a look at the blocks ([`Pool::no_fit`]); a smaller one is looked
        // for.
        assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_none());
        assert_eq!(pool.no_fit, Some((quarter, 65536)));
        assert!(pool.take_ripe(2 * quarter, 65536, 0, ripe(Grow::No), make).is_none());
        assert!(pool.take_ripe(65536, 65536, 0, ripe(Grow::No), make).is_none());
        assert_eq!(pool.no_fit, Some((65536, 65536)));
        assert_eq!((pool.blocks(), made.get()), (2, 2));
        // One that cannot wait gets a block, and none ahead.
        assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::Must), make).is_some());
        assert_eq!((pool.blocks(), made.get()), (3, 3));
        assert_eq!(pool.no_fit, None);
        // A piece that came free is found again.
        for _ in 0..3 {
            assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_some());
        }
        assert!(pool.take_ripe(quarter, 65536, 0, ripe(Grow::No), make).is_none());
        pool.give(first, 0);
        assert!(pool.take_ripe(quarter, 65536, REST - 1, ripe(Grow::No), make).is_none());
        let (again, _, _) = pool.take_ripe(quarter, 65536, REST, ripe(Grow::No), make).unwrap();
        assert_eq!((again.block, again.start), (first.block, first.start));
        assert_eq!((pool.blocks(), made.get()), (3, 3));
        // Too big for a block is not a wait.
        assert!(!ripe(Grow::No).pooled(BLOCK + 1));
        assert!(ripe(Grow::No).pooled(BLOCK));
        assert!(!Ripe::ALL.pooled(BLOCK));
    }

    /// The look for a free piece ([`Pool::fits`], `VICTORY_SMALL_IN_FREE`)
    /// finds what a take without a block would, takes nothing, and makes no
    /// block; a piece known to fit none is not looked for.
    #[test]
    fn a_look_for_a_free_piece_takes_nothing_and_makes_no_block() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let no = Ripe { grow: Grow::No, ..Ripe::ALL };
        // No block: nothing fits.
        assert!(!pool.fits(65536, 65536));
        let quarter = BLOCK / 4;
        let (first, _, _) = pool.take(quarter, 65536, 0, make).unwrap();
        for _ in 0..3 {
            assert!(pool.take(quarter, 65536, 0, make).is_some());
        }
        assert_eq!((pool.blocks(), made.get()), (1, 1));
        // Full: no look finds a place, and a take without a block none.
        assert!(!pool.fits(65536, 65536));
        assert!(pool.take_ripe(65536, 65536, 0, no, make).is_none());
        // A quarter given back, rested: a look finds it as often as asked,
        // up to its length, and leaves it there.
        pool.give(first, 0);
        assert!(!pool.fits(65536, 65536));
        pool.rested(REST);
        for _ in 0..3 {
            assert!(pool.fits(quarter, 65536));
            assert!(pool.fits(256 << 10, 65536));
        }
        assert!(!pool.fits(quarter + 65536, 65536));
        let (again, _, _) = pool.take_ripe(quarter, 65536, REST, no, make).unwrap();
        assert_eq!((again.block, again.start), (first.block, first.start));
        assert!(!pool.fits(65536, 65536));
        assert_eq!((pool.blocks(), made.get()), (1, 1));
        // Split into holes of 64 KiB: a look for 128 KiB finds none though
        // the bytes are free (the whole copy then stays small).
        pool.give(again, REST);
        pool.rested(2 * REST);
        let pieces: Vec<Piece> = (0..quarter / 65536).map(|_| pool.take(65536, 65536, 2 * REST, make).unwrap().0).collect();
        for p in pieces.iter().step_by(2) {
            pool.give(*p, 2 * REST);
        }
        pool.rested(3 * REST);
        assert!(pool.fits(65536, 65536));
        assert!(!pool.fits(2 * 65536, 65536));
        // Known to fit none since a piece last came free: not looked for.
        assert!(pool.take_ripe(4 * 65536, 65536, 3 * REST, no, make).is_none());
        assert_eq!(pool.no_fit, Some((4 * 65536, 65536)));
        assert!(!pool.fits(4 * 65536, 65536));
        assert!(pool.fits(65536, 65536));
        assert_eq!((pool.blocks(), made.get()), (1, 1));
    }

    /// Free bytes split into holes too short for a texture that waits: more
    /// than a block and 2 % of a 14.7 GB budget free, no range of 16 MB.
    /// The sweep sees none of it as room ([`Pool::usable`]), and the
    /// texture waits no longer than [`waited_long_at`]'s limit, after
    /// which it gets its block as one that cannot wait.
    #[test]
    fn a_texture_that_fits_no_hole_does_not_wait_for_ever() {
        const MB: u64 = 1 << 20;
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let ripe = |grow| Ripe { grow, ..Ripe::ALL };
        let pieces: Vec<Piece> = (0..12 * 64).map(|_| pool.take_ripe(MB, 65536, 0, ripe(Grow::Yes), make).unwrap().0).collect();
        assert_eq!(pool.blocks(), 12);
        for piece in pieces.iter().step_by(2) {
            pool.give(*piece, 0);
        }
        // A 16 MB texture finds no place, and makes no block.
        assert!(pool.take_ripe(16 * MB, 65536, REST, ripe(Grow::No), make).is_none());
        assert_eq!(pool.blocks(), 12);
        let free: u64 = pool.blocks.iter().flatten().map(|b| b.room).sum();
        let budget = 14_700 * MB;
        assert!(free > 64 * MB + budget / 100 * 2, "{free}");
        assert_eq!(pool.usable(16 * MB, 65536), 0);
        assert_eq!(pool.usable(MB, 65536), free);
        // A small one still fits a hole.
        assert!(pool.take_ripe(MB, 65536, REST, ripe(Grow::No), make).is_some());
        // It waits, then no longer; one made meanwhile starts anew.
        let mut since = std::collections::HashMap::new();
        let most = 2 * REST;
        assert!(!waited_long_at(&mut since, 7, true, 1_000, most));
        assert!(!waited_long_at(&mut since, 7, true, 1_000 + most - 1, most));
        assert!(!waited_long_at(&mut since, 8, true, 1_000 + most - 1, most));
        assert!(!waited_long_at(&mut since, 8, false, 1_000 + most, most));
        assert!(waited_long_at(&mut since, 7, true, 1_000 + most, most));
        assert!(since.is_empty());
        // Asked for as one that cannot wait, it gets its block.
        assert!(pool.take_ripe(16 * MB, 65536, REST, ripe(Grow::Must), make).is_some());
        assert_eq!(pool.blocks(), 13);
    }

    /// A piece is cut from the fullest block that has room for it, so the
    /// block that holds least empties and goes back; the bytes free in each
    /// block are kept right.
    #[test]
    fn the_fullest_block_with_room_is_taken_first() {
        let mut pool: Pool<u64> = Pool::new(0);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let ripe = Ripe { fullest: true, ..Ripe::ALL };
        let piece = BLOCK / 8;
        // Three full blocks.
        let taken: Vec<Piece> = (0..24).map(|_| pool.take_ripe(piece, 65536, 0, ripe, make).unwrap().0).collect();
        assert_eq!(pool.blocks(), 3);
        // Block 0 keeps one piece, block 1 six, block 2 three.
        let mut kept = Vec::new();
        for (i, p) in taken.into_iter().enumerate() {
            let keep = match p.block {
                0 => i % 8 == 0,
                1 => i % 8 < 6,
                _ => i % 8 < 3,
            };
            if keep {
                kept.push(p);
            } else {
                pool.give(p, 0);
            }
        }
        pool.rested(REST);
        let rooms = |pool: &Pool<u64>| pool.blocks.iter().map(|b| b.as_ref().map_or(u64::MAX, |b| b.room / piece)).collect::<Vec<_>>();
        assert_eq!(rooms(&pool), [7, 2, 5]);
        // The fullest that has room: block 1 twice, then block 2; block 0,
        // the first, gets nothing while they have room.
        let blocks: Vec<usize> = (0..7).map(|_| pool.take_ripe(piece, 65536, REST, ripe, make).unwrap().0.block).collect();
        assert_eq!(blocks, [1, 1, 2, 2, 2, 2, 2]);
        assert_eq!(rooms(&pool), [7, 0, 0]);
        // A piece too long for the fuller ones goes where it fits.
        assert_eq!(pool.take_ripe(4 * piece, 65536, REST, ripe, make).unwrap().0.block, 0);
        assert_eq!(made.get(), 3);
        // A block with the bytes but no unbroken range for a piece is
        // looked through once for it, until a piece comes free in it.
        let mut holes: Pool<u64> = Pool::new(0);
        let four: Vec<Piece> = (0..4).map(|_| holes.take_ripe(BLOCK / 4, 65536, 0, ripe, || Some(9)).unwrap().0).collect();
        holes.give(four[0], 0);
        holes.give(four[2], 0);
        holes.rested(REST);
        assert!(holes.take_ripe(BLOCK / 2, 65536, REST, Ripe { grow: Grow::No, ..ripe }, || None).is_none());
        assert_eq!(holes.blocks[0].as_ref().unwrap().no_fit, Some((BLOCK / 2, 65536)));
        holes.give(four[1], REST);
        holes.rested(2 * REST);
        assert_eq!(holes.blocks[0].as_ref().unwrap().no_fit, None);
        assert_eq!(holes.take_ripe(BLOCK / 2, 65536, 2 * REST, Ripe { grow: Grow::No, ..ripe }, || None).unwrap().0.start, 0);
        // From the first with room (off) the next piece goes to block 0.
        for p in kept.iter().filter(|p| p.block == 1).take(1) {
            pool.give(*p, REST);
        }
        pool.rested(2 * REST);
        assert_eq!(rooms(&pool), [3, 1, 0]);
        assert_eq!(pool.take(piece, 65536, 2 * REST, make).unwrap().0.block, 0);
        assert_eq!(pool.take_ripe(piece, 65536, 2 * REST, ripe, make).unwrap().0.block, 1);
        // A block whose last texture went is given back and counted.
        let mut other: Pool<u64> = Pool::new(0);
        let only = other.take_ripe(piece, 65536, 0, ripe, make).unwrap().0;
        other.give(only, 0);
        other.rested(REST);
        assert_eq!((other.blocks(), other.given), (0, 1));
    }

    /// The pieces of a block and its bytes free stay in step: what
    /// [`fill`] and [`texture_room`] report adds up.
    #[test]
    fn a_blocks_room_follows_its_pieces() {
        let mut pool: Pool<u64> = Pool::new(SPARE);
        let mut n = 0;
        let mut taken = Vec::new();
        for i in 0..40u64 {
            let len = 65536 * (1 + i % 9);
            let (p, _, _) = pool
                .take(len, 65536, 0, || {
                    n += 1;
                    Some(n)
                })
                .unwrap();
            taken.push(p);
        }
        let held = |pool: &Pool<u64>| {
            pool.blocks.iter().enumerate().map(|(i, b)| (i, b.as_ref().map(|b| BLOCK - b.room))).collect::<Vec<_>>()
        };
        let sum = |pieces: &[Piece], block: usize| pieces.iter().filter(|p| p.block == block).map(|p| p.len).sum::<u64>();
        for (i, h) in held(&pool) {
            assert_eq!(h, Some(sum(&taken, i)));
        }
        // Half given back: counted as held until it has rested.
        let back: Vec<Piece> = taken.drain(..20).collect();
        for p in &back {
            pool.give(*p, 0);
        }
        let all = |pieces: &[Piece], more: &[Piece], block: usize| sum(pieces, block) + sum(more, block);
        for (i, h) in held(&pool) {
            assert_eq!(h, Some(all(&taken, &back, i)));
        }
        pool.rested(REST);
        for (i, h) in held(&pool) {
            if let Some(h) = h {
                assert_eq!(h, sum(&taken, i));
            }
        }
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&*STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }
}
