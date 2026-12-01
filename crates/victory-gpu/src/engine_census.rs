//! The engine census (`VICTORY_ENGINE_CENSUS=1`, off by default; observe
//! only): the counts design\engine-hooks.md section 2 asks for before any of
//! its hooks E1-E8 is built or ruled out ("## Census rules" there says which
//! count decides which). It changes nothing: with the switch on it counts at
//! entry points we already own and says so every 5 s, a few info lines.
//! Counts that a rule needs to be 0 are also said as run totals, never
//! reset: one event in a 5 s window rounds to 0.00 per frame.
//!
//! What it rests on is the title's own XMem arguments, never its code: the
//! console protection of each part of memory (C0.1, the region map). The
//! title splits its 32-bit block into placeholder parts and replaces each
//! with `XMemVirtualAlloc(MEM_REPLACE_PLACEHOLDER, protect)`; on the host a
//! part stays one placeholder (`victory-hle` xmem), so its protection was
//! thrown away. Every part is kept here ([`title_memory_protected`]), with
//! no switch: [`crate::host`]'s `VICTORY_PROTECT_EXTENT` (E1) takes the
//! parts whose protection gives the GPU no write right ([`no_write`]) out of
//! shader views' declared writes. Reservations of graphics memory and big
//! ones are kept too ([`title_memory_reserved`]), for the classes below and
//! the twin of the GPU arena (E3). A part replaced again goes with what it
//! overlaps; a part freed back to a placeholder goes
//! ([`title_part_released`]); a reservation released goes with what lay in
//! it ([`title_memory_released`]). Whenever memory leaves the set with no GPU
//! write right, [`generation`] moves: a range narrowed by the map before may
//! hold memory the GPU can write now.
//!
//! Classes of memory, by the console protection of the innermost region
//! kept that holds an address ([`class_of`]):
//! - `0x8404` (GPU execute-read: no GPU write), the constant ring's part;
//! - `0x1004`/`0x1404` (GPU read-only), the descriptor parts;
//! - `0x2404`, `0x2004` (GPU read-write);
//! - CPU no-access (`0x801`, `0x1`): the GPU arena and placeholders;
//! - CPU only (no GPU bits);
//! - other GPU protections;
//! - not kept here.
//!
//! Cost: [`class_of`] answers from the thread's last look while the map has
//! not changed and the address lies in the same stretch between region
//! edges (no lock); the frequent counts (views made, table fills,
//! refreshes) are kept per thread and added to the shared ones every
//! [`FLUSH_EVERY`] of them.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Mutex, OnceLock, RwLock};

/// `VICTORY_ENGINE_CENSUS=1`.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_ENGINE_CENSUS").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_ENGINE_CENSUS=1: the engine census counts by memory class and says so every 5 s (observe only)"
            );
        }
        on
    })
}

/// A part or reservation of title memory kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    base: usize,
    len: usize,
    protect: u32,
    flags: u64,
    /// A replaced part of a placeholder (else a reservation).
    part: bool,
}

impl Region {
    fn end(&self) -> usize {
        self.base.saturating_add(self.len)
    }

    fn overlaps(&self, other: &Region) -> bool {
        self.base < other.end() && other.base < self.end()
    }
}

/// The regions kept, by base (a part after a reservation of the same base:
/// the innermost last).
static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());
/// The memory with no GPU write right ([`no_write_protect`]), cut inward to
/// 64 KiB pieces (where the card's compare cuts), in order and joined.
static NO_WRITE: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
/// Bumped when memory leaves [`NO_WRITE`]: a range narrowed by it before
/// may hold memory that is something else now.
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// Bumped whenever [`REGIONS`] changes: what [`class_of`]'s look per thread
/// holds, and what the map said last ([`SAID`]).
static MAP_VERSION: AtomicU64 = AtomicU64::new(1);
/// [`MAP_VERSION`] when the map was last said.
static SAID: AtomicU64 = AtomicU64::new(0);

const MOST_REGIONS: usize = 4096;
/// A reservation this big is kept whatever its protection (the arenas).
const BIG: usize = 256 << 20;
const PIECE: usize = 64 << 10;

/// The console protections that give the GPU no write right, E1's
/// (engine-hooks.md V4): GPU execute-read (`0x8404`) and GPU read-only
/// (`0x1004`, `0x1404`). Never `0x801`: the GPU arena's placeholder
/// reservation, whose pages the GPU's page-mapping copies show read-write.
pub(crate) fn no_write_protect(protect: u32) -> bool {
    matches!(protect, 0x8404 | 0x1004 | 0x1404)
}

fn regions() -> std::sync::RwLockReadGuard<'static, Vec<Region>> {
    REGIONS.read().unwrap_or_else(|e| e.into_inner())
}

fn regions_mut() -> std::sync::RwLockWriteGuard<'static, Vec<Region>> {
    REGIONS.write().unwrap_or_else(|e| e.into_inner())
}

/// XMem replaced `[base, base + len)`, a part of a placeholder the title
/// split, with console protection `protect` and XMem `flags` (C0.1). Kept
/// always: a few dozen at most.
pub fn title_memory_protected(base: usize, len: usize, protect: u32, flags: u64) {
    insert(Region {
        base,
        len,
        protect,
        flags,
        part: true,
    });
}

/// XMem reserved `[at, at + len)`: kept if it is graphics memory, has
/// console GPU protection bits, or is big (the arenas).
pub(crate) fn title_memory_reserved(at: usize, len: usize, flags: u64, protect: u32) {
    if flags & 2 != 0 || protect & !0x1ff != 0 || len >= BIG {
        insert(Region {
            base: at,
            len,
            protect,
            flags,
            part: false,
        });
    }
}

fn insert(r: Region) {
    if r.base == 0 || r.len == 0 {
        return;
    }
    let mut all = regions_mut();
    let (touches, kept) = insert_into(&mut all, r);
    MAP_VERSION.fetch_add(1, SeqCst);
    if touches {
        rebuild_no_write(&all);
    }
    drop(all);
    if !kept {
        static SAID_FULL: std::sync::Once = std::sync::Once::new();
        SAID_FULL.call_once(|| {
            tracing::warn!(
                most = MOST_REGIONS,
                "the engine census's region map is full: a new region is not kept (said once); memory with no GPU \
                 write right that it overlaps is no longer taken as such"
            );
        });
    }
}

/// `r` into `all` (by base, the innermost last): it replaces the region of
/// its kind at its base and, a part, every part it overlaps (parts do not
/// overlap: the title split the placeholder anew). With the map full it is
/// not kept, and if it has a GPU write right the regions with none that it
/// overlaps go (its memory must not be taken as having none). Whether the
/// memory with no GPU write right may have changed, and whether it was kept.
fn insert_into(all: &mut Vec<Region>, r: Region) -> (bool, bool) {
    let replaced =
        |o: &Region| o.part == r.part && (o.base == r.base || (r.part && o.overlaps(&r)));
    let touches = no_write_protect(r.protect)
        || all
            .iter()
            .any(|o| no_write_protect(o.protect) && o.overlaps(&r));
    all.retain(|o| !replaced(o));
    if all.len() >= MOST_REGIONS {
        if !no_write_protect(r.protect) {
            all.retain(|o| !(no_write_protect(o.protect) && o.overlaps(&r)));
        }
        return (touches, false);
    }
    let at = all.partition_point(|o| (o.base, o.part) <= (r.base, r.part));
    all.insert(at, r);
    (touches, true)
}

/// [`NO_WRITE`] made anew from `all`; [`generation`] moves if memory left
/// it (after it is stored: a flight narrowed by the old one is then stale,
/// one that reads the new one needs nothing).
fn rebuild_no_write(all: &[Region]) {
    let rebuilt = no_write_of(all);
    let mut no_write = NO_WRITE.write().unwrap_or_else(|e| e.into_inner());
    let lost = lost(&no_write, &rebuilt);
    *no_write = rebuilt;
    drop(no_write);
    if lost {
        GENERATION.fetch_add(1, SeqCst);
    }
}

/// Whether memory in `old` is not in `new` (both in order and joined).
fn lost(old: &[(usize, usize)], new: &[(usize, usize)]) -> bool {
    let mut left = Vec::new();
    old.iter().any(|&(lo, hi)| {
        left.clear();
        cut(lo, hi, new, &mut left);
        !left.is_empty()
    })
}

/// The title released the reservation (or part) at `at`: what is kept in
/// it goes. If memory with no GPU write right goes, [`generation`] moves.
pub fn title_memory_released(at: usize) {
    // Most of what the title releases was never kept: no write lock then.
    if !regions().iter().any(|r| r.base == at) {
        return;
    }
    let mut all = regions_mut();
    let Some(len) = all.iter().filter(|r| r.base == at).map(|r| r.len).max() else {
        return;
    };
    let end = at.saturating_add(len);
    let gone = all
        .iter()
        .any(|r| r.base >= at && r.base < end && no_write_protect(r.protect));
    all.retain(|r| !(r.base >= at && r.base < end));
    MAP_VERSION.fetch_add(1, SeqCst);
    if gone {
        rebuild_no_write(&all);
    }
}

/// The title freed the part of a placeholder at `at` back to a placeholder
/// (`VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`, the inverse of
/// [`title_memory_protected`]): the part kept there goes; the reservation
/// it lies in stays. If it had no GPU write right, [`generation`] moves.
pub fn title_part_released(at: usize) {
    if !regions().iter().any(|r| r.part && r.base == at) {
        return;
    }
    let mut all = regions_mut();
    let gone = release_part_in(&mut all, at);
    MAP_VERSION.fetch_add(1, SeqCst);
    if gone {
        rebuild_no_write(&all);
    }
}

/// The part at `at` out of `all`; whether it had no GPU write right.
fn release_part_in(all: &mut Vec<Region>, at: usize) -> bool {
    let gone = all
        .iter()
        .any(|r| r.part && r.base == at && no_write_protect(r.protect));
    all.retain(|r| !(r.part && r.base == at));
    gone
}

/// How often memory left the set with no GPU write right.
pub(crate) fn generation() -> u64 {
    GENERATION.load(SeqCst)
}

/// [`NO_WRITE`] of `all`: each region with no GPU write right without the
/// regions over it that have another protection and are more inner (a part
/// over a reservation, or a smaller one of its kind inside it), cut inward
/// to pieces.
fn no_write_of(all: &[Region]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for r in all.iter().filter(|r| no_write_protect(r.protect)) {
        let mut pieces = vec![(r.base, r.end())];
        for s in all.iter().filter(|s| {
            !no_write_protect(s.protect)
                && s.overlaps(r)
                && ((s.part && !r.part)
                    || (s.part == r.part && s.base >= r.base && s.end() <= r.end() && s.len < r.len))
        }) {
            let mut left = Vec::new();
            for &(lo, hi) in &pieces {
                cut(lo, hi, &[(s.base, s.end())], &mut left);
            }
            pieces = left;
        }
        out.extend(
            pieces
                .into_iter()
                .map(|(lo, hi)| (lo.div_ceil(PIECE) * PIECE, hi / PIECE * PIECE))
                .filter(|p| p.0 < p.1),
        );
    }
    out.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::new();
    for (lo, hi) in out {
        match joined.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => joined.push((lo, hi)),
        }
    }
    joined
}

/// `[from, to)` without `holes` (in order, joined) into `out`.
fn cut(from: usize, to: usize, holes: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    let mut at = from;
    for &(lo, hi) in holes {
        if hi <= at || lo >= to {
            continue;
        }
        if lo > at {
            out.push((at, lo));
        }
        at = at.max(hi);
    }
    if at < to {
        out.push((at, to));
    }
}

/// `[from, to)` without the memory that has no GPU write right, into
/// `out`, if any of it has none; else nothing is put and false.
pub(crate) fn without_no_write(from: usize, to: usize, out: &mut Vec<(usize, usize)>) -> bool {
    let no_write = NO_WRITE.read().unwrap_or_else(|e| e.into_inner());
    if !no_write.iter().any(|&(lo, hi)| lo < to && from < hi) {
        return false;
    }
    cut(from, to, &no_write, out);
    true
}

/// The memory with no GPU write right that `[from, to)` holds.
pub(crate) fn no_write_in(from: usize, to: usize) -> Vec<(usize, usize)> {
    let no_write = NO_WRITE.read().unwrap_or_else(|e| e.into_inner());
    no_write
        .iter()
        .filter(|&&(lo, hi)| lo < to && from < hi)
        .map(|&(lo, hi)| (lo.max(from), hi.min(to)))
        .collect()
}

/// Whether `[from, to)` holds memory with no GPU write right.
pub(crate) fn touches_no_write(from: usize, to: usize) -> bool {
    let no_write = NO_WRITE.read().unwrap_or_else(|e| e.into_inner());
    no_write.iter().any(|&(lo, hi)| lo < to && from < hi)
}

/// Whether any memory with no GPU write right is known.
pub(crate) fn any_no_write() -> bool {
    !NO_WRITE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .is_empty()
}

// The classes ([`class_of`]).
const EXEC_READ: usize = 0;
const GPU_RO: usize = 1;
const WC_RW: usize = 2;
const WB_RW: usize = 3;
const NOACCESS: usize = 4;
const CPU: usize = 5;
const OTHER: usize = 6;
const UNKEPT: usize = 7;
const CLASSES: usize = 8;
const CLASS_NAMES: [&str; CLASSES] = [
    "0x8404",
    "0x1004/0x1404",
    "0x2404",
    "0x2004",
    "CPU-no-access",
    "CPU-only",
    "other",
    "not-kept",
];

fn class(protect: u32) -> usize {
    match protect {
        0x8404 => EXEC_READ,
        0x1004 | 0x1404 => GPU_RO,
        0x2404 => WC_RW,
        0x2004 => WB_RW,
        p if p & 0x1ff == 0x1 => NOACCESS,
        p if p & !0x1ff == 0 => CPU,
        _ => OTHER,
    }
}

/// The innermost region of `all` that holds `at`.
fn innermost(all: &[Region], at: usize) -> Option<Region> {
    let i = all.partition_point(|r| r.base <= at);
    all[..i]
        .iter()
        .rev()
        .take(32)
        .find(|r| at < r.end())
        .copied()
}

/// The innermost region kept that holds `at`.
fn region_of(at: usize) -> Option<Region> {
    innermost(&regions(), at)
}

/// The class of `at` in `all`, and the stretch around it that no region
/// begins or ends in (the same class throughout).
fn look_up(all: &[Region], at: usize) -> (usize, usize, usize) {
    let class = innermost(all, at).map_or(UNKEPT, |r| class(r.protect));
    let (mut lo, mut hi) = (0, usize::MAX);
    for r in all {
        for edge in [r.base, r.end()] {
            if edge <= at {
                lo = lo.max(edge);
            } else {
                hi = hi.min(edge);
            }
        }
    }
    (class, lo, hi)
}

thread_local! {
    /// This thread's last [`class_of`]: the map's version, the stretch, its
    /// class.
    static LOOKED: Cell<(u64, usize, usize, usize)> = const { Cell::new((0, 0, 0, UNKEPT)) };
}

/// The class of the memory at `at` (see the module's notes).
pub(crate) fn class_of(at: usize) -> usize {
    let version = MAP_VERSION.load(Relaxed);
    let (seen, lo, hi, class) = LOOKED.get();
    if seen == version && lo <= at && at < hi {
        return class;
    }
    let (class, lo, hi) = look_up(&regions(), at);
    LOOKED.set((version, lo, hi, class));
    class
}

/// `[from, to)` split where its class changes: `f(class, bytes)` for each.
fn by_class_in(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let all = regions();
    let mut at = from;
    while at < to {
        let (class, _, hi) = look_up(&all, at);
        let end = hi.min(to).max(at + 1);
        f(class, end - at);
        at = end;
    }
}

fn add(counter: &AtomicU64, n: u64) {
    if n > 0 {
        counter.fetch_add(n, Relaxed);
    }
}

type ByClass = [AtomicU64; CLASSES];
const fn by_class() -> ByClass {
    [const { AtomicU64::new(0) }; CLASSES]
}

/// A count said per frame (`window`, reset each line) and as a run total
/// (`run`, never reset): for the counts a rule needs to be 0.
struct Kept {
    window: ByClass,
    run: ByClass,
}

impl Kept {
    const fn new() -> Kept {
        Kept {
            window: by_class(),
            run: by_class(),
        }
    }

    fn add(&self, class: usize, n: u64) {
        add(&self.window[class], n);
        add(&self.run[class], n);
    }
}

// C0.8: pieces the landing's compare compared, by class, and bytes declared
// in the card's memory that it did not compare; of the compared, those it
// flagged, apart for those that lie wholly in the destination of a title
// buffer copy done on the card in the flight (the copy wrote them: no shader
// need have) and the others (shader writes). Title buffer copies'
// destinations done on the CPU (in the steps, or by the fill gate) and on
// the card, and their sources (C0.9).
static LANDING_COMPARED: Kept = Kept::new();
static LANDING_UNCOMPARED: ByClass = by_class();
static LANDING_FLAGS: Kept = Kept::new();
static LANDING_FLAGS_COPY: Kept = Kept::new();
static COPIES_CPU: ByClass = by_class();
static COPIES_GATED: ByClass = by_class();
static COPIES_CARD: ByClass = by_class();
static COPY_SOURCES: ByClass = by_class();
// C0.6: the guards' protections that took, of copies' own blocks and of
// other views' (aliases): calls by the class of their first block, and
// blocks by their own.
static PROTECTS: [ByClass; 4] = [by_class(), by_class(), by_class(), by_class()];
const PROTECT_CALLS: usize = 0;
const PROTECT_BLOCKS: usize = 2;

// The frequent counts, kept per thread first ([`Local`]): C0.3 constant
// buffer views by class, and their bytes; C0.5 table fills by source class,
// and bytes, those the steps do and those the fill gate holds behind
// flights (gated); refreshes, and bytes.
const L_CBV: usize = 0;
const L_FILL: usize = 1;
const L_GATED: usize = 2;
const L_REFRESH: usize = 3;
const LOCALS: usize = 4;
static TOTALS: [[ByClass; 2]; LOCALS] = [const { [by_class(), by_class()] }; LOCALS];
/// Counts a thread keeps before it adds them to [`TOTALS`].
const FLUSH_EVERY: u32 = 256;

struct Local {
    counts: [[[u64; CLASSES]; 2]; LOCALS],
    n: u32,
}

impl Local {
    fn flush(&mut self) {
        for (mine, total) in self.counts.iter_mut().zip(&TOTALS) {
            for (mine, total) in mine.iter_mut().zip(total) {
                for (n, t) in mine.iter_mut().zip(total) {
                    add(t, std::mem::take(n));
                }
            }
        }
        self.n = 0;
    }
}

impl Drop for Local {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static LOCAL: RefCell<Local> = const {
        RefCell::new(Local {
            counts: [[[0; CLASSES]; 2]; LOCALS],
            n: 0,
        })
    };
}

/// One of `what` in `class`, of `bytes`, kept on this thread.
fn local_add(what: usize, class: usize, bytes: u64) {
    let _ = LOCAL.try_with(|local| {
        let mut local = local.borrow_mut();
        local.counts[what][0][class] += 1;
        local.counts[what][1][class] += bytes;
        local.n += 1;
        if local.n >= FLUSH_EVERY {
            local.flush();
        }
    });
}

/// The pieces of a compared range at a landing (C0.8): `[lo, hi)`, whether
/// the compare flagged it, and whether it lies wholly in the destination of
/// a title buffer copy done on the card in that flight.
pub(crate) fn landing_piece(lo: usize, flagged: bool, in_copy: bool) {
    let c = class_of(lo);
    LANDING_COMPARED.add(c, 1);
    if flagged {
        if in_copy {
            LANDING_FLAGS_COPY.add(c, 1);
        } else {
            LANDING_FLAGS.add(c, 1);
        }
    }
}

/// A range `[from, to)` declared written in the card's memory that its
/// landing did not compare (C0.8's denominator): its bytes by class.
pub(crate) fn landing_uncompared(from: usize, to: usize) {
    by_class_in(from, to, |c, n| add(&LANDING_UNCOMPARED[c], n as u64));
}

/// Who did a title buffer copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CopyBy {
    /// The submission's steps, on the CPU.
    Cpu,
    /// The fill gate, on the CPU, behind the flights ahead.
    Gated,
    /// The card.
    Card,
}

/// A title buffer copy into `dst` from `src`, done `by`.
pub(crate) fn copy(dst: usize, src: usize, by: CopyBy) {
    if !on() {
        return;
    }
    let to = match by {
        CopyBy::Cpu => &COPIES_CPU,
        CopyBy::Gated => &COPIES_GATED,
        CopyBy::Card => &COPIES_CARD,
    };
    add(&to[class_of(dst)], 1);
    add(&COPY_SOURCES[class_of(src)], 1);
}

/// A refresh of `len` bytes at `at`.
pub(crate) fn refresh(at: usize, len: usize) {
    if !on() {
        return;
    }
    local_add(L_REFRESH, class_of(at), len as u64);
}

/// The guards made `blocks` blocks of `block` bytes from `at` read-only in
/// one call that took, another view's if `alias`.
pub(crate) fn protected(at: usize, blocks: usize, block: usize, alias: bool) {
    if !on() || blocks == 0 {
        return;
    }
    let alias = usize::from(alias);
    let c = class_of(at);
    add(&PROTECTS[PROTECT_CALLS + alias][c], 1);
    let end = at.saturating_add(blocks * block);
    // The stretch of `at` that this thread just looked up.
    if end <= LOOKED.get().2 {
        add(&PROTECTS[PROTECT_BLOCKS + alias][c], blocks as u64);
    } else {
        by_class_in(at, end, |c, n| {
            add(
                &PROTECTS[PROTECT_BLOCKS + alias][c],
                n.div_ceil(block) as u64,
            );
        });
    }
}

// C0.7, sampled: a hash of the bytes of a view at its making, kept by
// (address, size); its table fills compared with it.
static MADE: Mutex<Option<HashMap<(usize, u32), u64>>> = Mutex::new(None);
const MOST_MADE: usize = 1 << 16;
/// Views hashed at their making, fills compared, fills that differed; per
/// window and for the run.
static FINAL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static FINAL_RUN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The first views whose fill differed: address, size, class.
static CHANGED: Mutex<Vec<(usize, u32, usize)>> = Mutex::new(Vec::new());
const MOST_CHANGED: usize = 20;

fn add_final(i: usize) {
    add(&FINAL[i], 1);
    add(&FINAL_RUN[i], 1);
}

/// One view of 16 is sampled, by its address and size.
fn sampled(at: usize, size: u32) -> bool {
    ((at as u64 ^ u64::from(size) << 48).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) == 0
}

fn hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for c in bytes.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

/// The bytes of title memory `[at, at + len)` hashed, read as fills read
/// them (`copy_mapped`: memory that is not there reads as it can).
fn hash_title(at: usize, len: usize) -> u64 {
    thread_local! {
        static BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        buf.clear();
        buf.resize(len, 0);
        crate::host::copy_mapped(buf.as_mut_ptr(), at as *const u8, len, false);
        hash(&buf)
    })
}

/// A constant buffer view of `size` bytes at `address` was made (C0.3,
/// C0.7).
pub(crate) fn cbv(address: u64, size: u32) {
    if !on() {
        return;
    }
    let at = address as usize;
    local_add(L_CBV, class_of(at), u64::from(size));
    if size == 0 || size > 1 << 16 || !sampled(at, size) {
        return;
    }
    let h = hash_title(at, size as usize);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    if made.len() >= MOST_MADE {
        made.clear();
    }
    made.insert((at, size), h);
    add_final(0);
}

/// A table fill of `len` bytes from `src` (C0.5). Done in the steps, its
/// bytes are compared with those its view had when made (C0.7): the step
/// runs where the fill reads (inline, or the wide fills' batch, which is
/// done before any later step writes title memory). Held behind flights by
/// the fill gate (`gated`): counted apart, not compared (it reads after the
/// flights ahead have merged).
pub(crate) fn table_fill(src: usize, len: usize, gated: bool) {
    if !on() {
        return;
    }
    let c = class_of(src);
    local_add(if gated { L_GATED } else { L_FILL }, c, len as u64);
    let size = len as u32;
    if gated || len == 0 || len > 1 << 16 || !sampled(src, size) {
        return;
    }
    let Some(was) = MADE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&(src, size)).copied())
    else {
        return;
    };
    add_final(1);
    if hash_title(src, len) != was {
        add_final(2);
        let mut changed = CHANGED.lock().unwrap_or_else(|e| e.into_inner());
        if changed.len() < MOST_CHANGED && !changed.iter().any(|x| x.0 == src) {
            changed.push((src, size, c));
        }
    }
}

// C0.2: physical pages by class (XMem's allocation flags >> 7 & 7):
// allocated, mapped, mapped into graphics memory, mapped a second time,
// and the ns XMem took mapping them.
const PAGE_CLASSES: usize = 8;
static PAGES: [[AtomicU64; PAGE_CLASSES]; 5] =
    [const { [const { AtomicU64::new(0) }; PAGE_CLASSES] }; 5];
/// Run totals of mapped into graphics memory and mapped again.
static PAGES_RUN: [[AtomicU64; PAGE_CLASSES]; 2] =
    [const { [const { AtomicU64::new(0) }; PAGE_CLASSES] }; 2];
const P_ALLOCATED: usize = 0;
const P_MAPPED: usize = 1;
const P_GRAPHICS: usize = 2;
const P_TWICE: usize = 3;
const P_NS: usize = 4;

/// The class of physical pages allocated with XMem `flags`.
pub fn page_class(flags: u64) -> u8 {
    (flags >> 7 & 7) as u8
}

/// `n` physical pages of `class` were allocated.
pub fn pages_allocated(class: u8, n: usize) {
    if on() {
        add(
            &PAGES[P_ALLOCATED][usize::from(class) % PAGE_CLASSES],
            n as u64,
        );
    }
}

/// `n` physical pages of `class` were mapped at `at`, `twice` of them for
/// at least the second time.
pub fn pages_mapped(class: u8, n: usize, at: usize, twice: usize) {
    if !on() {
        return;
    }
    let c = usize::from(class) % PAGE_CLASSES;
    add(&PAGES[P_MAPPED][c], n as u64);
    add(&PAGES[P_TWICE][c], twice as u64);
    add(&PAGES_RUN[1][c], twice as u64);
    if region_of(at).is_some_and(|r| r.flags & 2 != 0) {
        add(&PAGES[P_GRAPHICS][c], n as u64);
        add(&PAGES_RUN[0][c], n as u64);
    }
}

/// XMem took `ns` mapping pages of `class`.
pub fn map_time(class: u8, ns: u64) {
    if on() {
        add(&PAGES[P_NS][usize::from(class) % PAGE_CLASSES], ns);
    }
}

// C0.10: pages the GPU's page-mapping copies show at an address of the GPU
// arena, of those the ones whose twin in the CPU arena shows the same
// physical page already, and pages they show elsewhere (not counted in
// the share).
static TWINS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The GPU arena found ([`twin_delta`]): base, length.
static ARENA: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// The GPU arena's base less the CPU arena's: the two big reservations of
/// one size, one CPU no-access graphics (`0x801`, flags 3), one CPU
/// read-write and mappable (`0x4`, flags with 0x20), if both are kept.
pub fn twin_delta() -> Option<isize> {
    static DELTA: AtomicI64 = AtomicI64::new(i64::MIN);
    let known = DELTA.load(SeqCst);
    if known != i64::MIN {
        return Some(known as isize);
    }
    let all = regions();
    let gpu = all
        .iter()
        .find(|r| !r.part && r.protect == 0x801 && r.flags & 3 == 3 && r.len >= BIG)?;
    let cpu = all
        .iter()
        .find(|r| !r.part && r.protect == 0x4 && r.flags & 0x20 != 0 && r.len == gpu.len)?;
    let delta = gpu.base as isize - cpu.base as isize;
    ARENA[0].store(gpu.base, SeqCst);
    ARENA[1].store(gpu.len, SeqCst);
    DELTA.store(delta as i64, SeqCst);
    Some(delta)
}

/// The twin in the CPU arena of `[to, to + len)`, if that lies in the GPU
/// arena (and the two are known).
pub fn twin_of(to: usize, len: usize) -> Option<usize> {
    let delta = twin_delta()?;
    let (base, size) = (ARENA[0].load(SeqCst), ARENA[1].load(SeqCst));
    (to >= base && to.saturating_add(len) <= base.saturating_add(size))
        .then(|| (to as isize).wrapping_sub(delta) as usize)
}

/// `pages` pages were shown at GPU-arena addresses, `same` of them showing
/// already what their CPU twin shows; `elsewhere` pages were shown outside
/// the GPU arena.
pub fn twins(pages: u64, same: u64, elsewhere: u64) {
    if on() {
        add(&TWINS[0], pages);
        add(&TWINS[1], same);
        add(&TWINS[2], elsewhere);
    }
}

// C0.11: indirect executions dropped, by reason and kind of signature.
pub(crate) const WHY_SKIPPED: usize = 0;
pub(crate) const WHY_BUILDER: usize = 1;
pub(crate) const WHY_NO_PIPELINE: usize = 2;
pub(crate) const WHY_KIND: usize = 3;
pub(crate) const WHY_NOT_IN_BUFFER: usize = 4;
pub(crate) const WHY_NO_SIGNATURE: usize = 5;
pub(crate) const WHY_MESH_OFF: usize = 6;
pub(crate) const WHY_SHAPE: usize = 7;
pub(crate) const WHY_OTHER: usize = 8;
const WHYS: usize = 9;
const WHY_NAMES: [&str; WHYS] = [
    "pipeline skipped",
    // `!builder_runs()`: VICTORY_BVH_BUILDER unset, or set and the builder
    // not ready or resting.
    "builder not running",
    "no host pipeline",
    "kind mismatch",
    "arguments or count not in a title buffer",
    "no host signature",
    "mesh draws off",
    "signature not one argument / arguments not in a buffer",
    "other",
];
const KINDS: usize = 6;
const KIND_NAMES: [&str; KINDS] = [
    "draw",
    "indexed draw",
    "dispatch",
    "single-pass dispatch",
    "mesh",
    "other",
];
static DROPPED: [[AtomicU64; KINDS]; WHYS] = [const { [const { AtomicU64::new(0) }; KINDS] }; WHYS];
/// Sampled callers of dropped executions: (reason, kind, return address),
/// count.
static CALLERS: Mutex<Vec<((usize, usize, usize), u64)>> = Mutex::new(Vec::new());
const MOST_CALLERS: usize = 64;
static DROPS_SEEN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static WHY: Cell<usize> = const { Cell::new(WHY_OTHER) };
}

/// Why the indirect execution being looked at on this thread is dropped.
pub(crate) fn indirect_why(why: usize) {
    if on() {
        WHY.set(why);
    }
}

/// The indirect execution being looked at begins: no reason yet.
pub(crate) fn indirect_begin() {
    if on() {
        WHY.set(WHY_OTHER);
    }
}

/// The census's kind of a PC signature's argument `kind` (`None`: not one
/// argument).
fn kind_of(kind: Option<u32>) -> usize {
    match kind {
        Some(0) => 0,
        Some(1) => 1,
        Some(2) => 2,
        Some(105) => 3,
        Some(10) => 4,
        _ => 5,
    }
}

/// An indirect execution of PC signature `kind` (`None`: not one argument)
/// was dropped, for the reason told last ([`indirect_why`]); one of 32 has
/// its caller's caller taken (the title's call), kept with its reason and
/// kind.
#[inline(never)]
pub(crate) fn indirect_dropped(kind: Option<u32>) {
    if !on() {
        return;
    }
    let k = kind_of(kind);
    let why = WHY.get().min(WHYS - 1);
    add(&DROPPED[why][k], 1);
    if !DROPS_SEEN.fetch_add(1, Relaxed).is_multiple_of(32) {
        return;
    }
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let mut frame = std::ptr::null_mut();
    // SAFETY: room for one frame; skips this function and its caller (the
    // list's method), so the frame is the title's call.
    if unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1 {
        let mut callers = CALLERS.lock().unwrap_or_else(|e| e.into_inner());
        let key = (why, k, frame as usize);
        if let Some(c) = callers.iter_mut().find(|c| c.0 == key) {
            c.1 += 1;
        } else if callers.len() < MOST_CALLERS {
            callers.push((key, 1));
        }
    }
}

/// The image `address` is in and where in it, by the loader's name of it.
fn place(address: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    const FLAGS: u32 =
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    let mut module = std::ptr::null_mut();
    let mut name = [0u16; 512];
    // SAFETY: an address, and room for the answers.
    let n = unsafe {
        if GetModuleHandleExW(FLAGS, address as *const u16, &mut module) == 0 {
            return format!("{address:#x}");
        }
        GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32)
    } as usize;
    let path = String::from_utf16_lossy(&name[..n]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or("?");
    format!("{file}+{:#x}", address - module as usize)
}

/// Frames and time since the census was last said.
static FRAMES: AtomicU64 = AtomicU64::new(0);
static SINCE: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// Per class, `a` per frame over `frames` (taken, so reset), over `scale`,
/// with `digits`: those above 0, or "none".
fn classes(a: &ByClass, frames: f64, scale: f64, digits: usize) -> String {
    let v: Vec<f64> = a
        .iter()
        .map(|c| c.swap(0, Relaxed) as f64 / frames / scale)
        .collect();
    let shown: Vec<String> = (0..CLASSES)
        .filter(|&i| v[i] > 0.0)
        .map(|i| format!("{} {:.*}", CLASS_NAMES[i], digits, v[i]))
        .collect();
    if shown.is_empty() {
        "none".to_owned()
    } else {
        shown.join(", ")
    }
}

/// [`classes`] of a count kept for the run too: per frame and the run's
/// total, for each class with either above 0.
fn classes_run(k: &Kept, frames: f64) -> String {
    let shown: Vec<String> = (0..CLASSES)
        .filter_map(|i| {
            let window = k.window[i].swap(0, Relaxed);
            let run = k.run[i].load(Relaxed);
            (window > 0 || run > 0).then(|| {
                format!(
                    "{} {:.2} (run total {run})",
                    CLASS_NAMES[i],
                    window as f64 / frames
                )
            })
        })
        .collect();
    if shown.is_empty() {
        "none (run total 0)".to_owned()
    } else {
        shown.join(", ")
    }
}

/// For the frame-rate line, `frames` presented since its last: every 5 s
/// the census lines, per frame, and the region map whenever it changed.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    FRAMES.fetch_add(frames as u64, Relaxed);
    {
        let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let start = *since.get_or_insert_with(std::time::Instant::now);
        if start.elapsed() < std::time::Duration::from_secs(5) {
            return;
        }
        *since = Some(std::time::Instant::now());
    }
    // This thread's own counts too.
    let _ = LOCAL.try_with(|local| local.borrow_mut().flush());
    let frames = FRAMES.swap(0, Relaxed).max(1) as f64;
    say_map();
    let per = |c: &AtomicU64| c.swap(0, Relaxed) as f64 / frames;
    let run = |c: &AtomicU64| c.load(Relaxed);
    tracing::info!(
        "engine census per frame over {frames:.0} frames (VICTORY_ENGINE_CENSUS=1), E1 (C0.8): pieces the landings' compare \
         compared by class: {}; MB declared in the card's memory that it did not compare, by class: {}; of the compared, \
         flagged outside every title buffer copy's destination done on the card in their flight (shader writes) by class: \
         {}; flagged inside one (the copy wrote them) by class: {}; title buffer copies' destinations, done on the CPU in \
         the steps: {}; by the fill gate (gated): {}; on the card: {}; their sources: {}",
        classes_run(&LANDING_COMPARED, frames),
        classes(&LANDING_UNCOMPARED, frames, 1e6, 2),
        classes_run(&LANDING_FLAGS, frames),
        classes_run(&LANDING_FLAGS_COPY, frames),
        classes(&COPIES_CPU, frames, 1.0, 2),
        classes(&COPIES_GATED, frames, 1.0, 2),
        classes(&COPIES_CARD, frames, 1.0, 2),
        classes(&COPY_SOURCES, frames, 1.0, 2),
    );
    let changed: Vec<String> = CHANGED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|&(at, size, c)| format!("{at:#x}+{size:#x} ({})", CLASS_NAMES[c]))
        .collect();
    tracing::info!(
        "engine census per frame, E2 (C0.3, C0.5, C0.7): constant buffer views made by class: {} (KB: {}); table fills by \
         source class, in the steps: {} (KB: {}); held behind flights by the fill gate (gated): {} (KB: {}); refreshes \
         by class: {} (MB: {}); sampled 1 in 16: {:.1} views hashed when made (run total {}), {:.1} of their fills in the \
         steps compared (run total {}; gated fills are not), {:.2} whose bytes had changed since (run total {}; must be \
         0 for E2){}",
        classes(&TOTALS[L_CBV][0], frames, 1.0, 0),
        classes(&TOTALS[L_CBV][1], frames, 1e3, 1),
        classes(&TOTALS[L_FILL][0], frames, 1.0, 0),
        classes(&TOTALS[L_FILL][1], frames, 1e3, 1),
        classes(&TOTALS[L_GATED][0], frames, 1.0, 0),
        classes(&TOTALS[L_GATED][1], frames, 1e3, 1),
        classes(&TOTALS[L_REFRESH][0], frames, 1.0, 0),
        classes(&TOTALS[L_REFRESH][1], frames, 1e6, 2),
        per(&FINAL[0]),
        run(&FINAL_RUN[0]),
        per(&FINAL[1]),
        run(&FINAL_RUN[1]),
        per(&FINAL[2]),
        run(&FINAL_RUN[2]),
        if changed.is_empty() {
            String::new()
        } else {
            format!(" (first ones in the run: {})", changed.join(", "))
        },
    );
    let twins = [per(&TWINS[0]), per(&TWINS[1]), per(&TWINS[2])];
    tracing::info!(
        "engine census per frame, E3/E4 (C0.6, C0.10): the guards' protect calls that took, of copies' own blocks by the \
         class of their first block: {}; their blocks by class: {}; of other views' (aliases) calls: {}; their blocks: \
         {}; pages shown at GPU-arena addresses {:.1}, of them already shown by their CPU twin {:.1}; pages shown \
         elsewhere {:.1} (not in the share; arena delta {})",
        classes(&PROTECTS[PROTECT_CALLS], frames, 1.0, 1),
        classes(&PROTECTS[PROTECT_BLOCKS], frames, 1.0, 1),
        classes(&PROTECTS[PROTECT_CALLS + 1], frames, 1.0, 1),
        classes(&PROTECTS[PROTECT_BLOCKS + 1], frames, 1.0, 1),
        twins[0],
        twins[1],
        twins[2],
        twin_delta().map_or("not known".to_owned(), |d| format!("{d:#x}")),
    );
    let pages: Vec<String> = (0..PAGE_CLASSES)
        .filter_map(|c| {
            let v: Vec<f64> = PAGES.iter().map(|p| p[c].swap(0, Relaxed) as f64 / frames).collect();
            let runs = [PAGES_RUN[0][c].load(Relaxed), PAGES_RUN[1][c].load(Relaxed)];
            (v.iter().any(|&x| x > 0.0) || runs.iter().any(|&n| n > 0)).then(|| {
                format!(
                    "{:#x}: {:.1} allocated, {:.1} mapped ({:.1} into graphics memory, run total {}; {:.1} mapped again, \
                     run total {}), {:.2} ms",
                    c << 7,
                    v[P_ALLOCATED],
                    v[P_MAPPED],
                    v[P_GRAPHICS],
                    runs[0],
                    v[P_TWICE],
                    runs[1],
                    v[P_NS] / 1e6
                )
            })
        })
        .collect();
    tracing::info!(
        "engine census per frame, E6 (C0.2): physical pages by allocation class: {}",
        if pages.is_empty() {
            "none".to_owned()
        } else {
            pages.join("; ")
        }
    );
    let mut dropped = Vec::new();
    for (w, row) in DROPPED.iter().enumerate() {
        for (k, n) in row.iter().enumerate() {
            let n = n.swap(0, Relaxed) as f64 / frames;
            if n > 0.0 {
                dropped.push(format!("{} / {} {n:.1}", WHY_NAMES[w], KIND_NAMES[k]));
            }
        }
    }
    let mut callers = std::mem::take(&mut *CALLERS.lock().unwrap_or_else(|e| e.into_inner()));
    callers.sort_unstable_by_key(|c| std::cmp::Reverse(c.1));
    let callers: Vec<String> = callers
        .iter()
        .take(12)
        .map(|&((why, kind, at), n)| {
            format!("{} / {}: {} x{n}", WHY_NAMES[why], KIND_NAMES[kind], place(at))
        })
        .collect();
    tracing::info!(
        "engine census per frame, E8 (C0.11): indirect executions dropped by reason / kind: {}; callers by reason / kind \
         (1 in 32 sampled): {}",
        if dropped.is_empty() {
            "none".to_owned()
        } else {
            dropped.join(", ")
        },
        if callers.is_empty() {
            "none".to_owned()
        } else {
            callers.join(", ")
        },
    );
}

/// The region map (C0.1), when it changed since it was last said.
fn say_map() {
    let version = MAP_VERSION.load(SeqCst);
    if SAID.swap(version, SeqCst) == version {
        return;
    }
    let all = regions().clone();
    let parts: Vec<String> = all
        .iter()
        .filter(|r| r.part)
        .map(|r| {
            format!(
                "{:#x}+{:#x} protect {:#x} flags {:#x} ({})",
                r.base,
                r.len,
                r.protect,
                r.flags,
                CLASS_NAMES[class(r.protect)]
            )
        })
        .collect();
    let reserved: Vec<String> = all
        .iter()
        .filter(|r| !r.part)
        .take(48)
        .map(|r| {
            format!(
                "{:#x}+{:#x} protect {:#x} flags {:#x}",
                r.base, r.len, r.protect, r.flags
            )
        })
        .collect();
    let no_write: Vec<String> = NO_WRITE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|&(lo, hi)| format!("{lo:#x}..{hi:#x}"))
        .collect();
    tracing::info!(
        "engine census region map (C0.1): {} placeholder parts replaced: {}; no GPU write right (0x8404/0x1004/0x1404, \
         in 64 KiB pieces): {}; {} reservations kept (first 48): {}",
        parts.len(),
        if parts.is_empty() {
            "none".to_owned()
        } else {
            parts.join(", ")
        },
        if no_write.is_empty() {
            "none".to_owned()
        } else {
            no_write.join(", ")
        },
        all.iter().filter(|r| !r.part).count(),
        reserved.join(", "),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(base: usize, len: usize, protect: u32) -> Region {
        Region {
            base,
            len,
            protect,
            flags: 0x27,
            part: true,
        }
    }

    /// The memory with no GPU write right: the parts with those
    /// protections, cut inward to pieces, never 0x801, without what lies
    /// inside them with another protection.
    #[test]
    fn no_write_memory_is_the_read_only_parts_in_whole_pieces() {
        const M: usize = 1 << 20;
        let block = Region {
            base: 0x6000_0000,
            len: 200 * M,
            protect: 0x4,
            flags: 7,
            part: false,
        };
        let a = part(block.base, 2 * M, 0x1004);
        let b = part(a.end(), 3 * M + 0x8000, 0x1404);
        let c = part(b.end(), 8 * M, 0x8404);
        let d = part(c.end(), 50 * M, 0x2404);
        let arena = Region {
            base: 0x5_0000_0000,
            len: 16 << 30,
            protect: 0x801,
            flags: 3,
            part: false,
        };
        let mut all = vec![block, a, b, c, d, arena];
        all.sort_by_key(|r| (r.base, r.part));
        let nw = no_write_of(&all);
        // A and B join; B's end is not on a piece: C's start is cut inward.
        assert_eq!(
            nw,
            vec![
                (a.base, b.end() / PIECE * PIECE),
                (b.end().div_ceil(PIECE) * PIECE, c.end() / PIECE * PIECE)
            ]
        );
        assert!(
            !nw.iter()
                .any(|&(lo, hi)| lo < arena.end() && arena.base < hi),
            "never 0x801"
        );
        // A part inside with GPU write right is not in it.
        let inner = part(c.base + 2 * M, M, 0x2004);
        all.push(inner);
        all.sort_by_key(|r| (r.base, r.part));
        let nw = no_write_of(&all);
        assert!(nw.contains(&(b.end().div_ceil(PIECE) * PIECE, inner.base / PIECE * PIECE)));
        assert!(nw.contains(&(inner.end().div_ceil(PIECE) * PIECE, c.end() / PIECE * PIECE)));
    }

    /// A part replaced at its base by one with a GPU write right leaves the
    /// memory with none, and that is lost (the generation moves); a part at
    /// another base over old parts takes them out; a part freed back to a
    /// placeholder goes; a writable part over a read-only reservation's
    /// edge is cut out of it.
    #[test]
    fn a_part_replaced_or_freed_takes_its_memory_out_of_the_set_with_no_gpu_write_right() {
        const M: usize = 1 << 20;
        let base = 0x6000_0000;
        let mut all = Vec::new();
        assert_eq!(
            insert_into(&mut all, part(base, 4 * M, 0x1404)),
            (true, true)
        );
        let before = no_write_of(&all);
        assert_eq!(before, vec![(base, base + 4 * M)]);
        // Replaced at the same base with 0x2004: it touched no-write memory.
        assert_eq!(
            insert_into(&mut all, part(base, 4 * M, 0x2004)),
            (true, true)
        );
        assert_eq!(all.len(), 1);
        let after = no_write_of(&all);
        assert!(after.is_empty());
        assert!(lost(&before, &after));
        assert!(!lost(&after, &before), "memory added is not lost");
        // Two parts, then one at another base straddling both.
        let mut all = Vec::new();
        insert_into(&mut all, part(base, 2 * M, 0x8404));
        insert_into(&mut all, part(base + 2 * M, 2 * M, 0x8404));
        assert_eq!(no_write_of(&all), vec![(base, base + 4 * M)]);
        assert_eq!(
            insert_into(&mut all, part(base + M, 2 * M, 0x2404)),
            (true, true)
        );
        assert_eq!(all, vec![part(base + M, 2 * M, 0x2404)]);
        assert!(no_write_of(&all).is_empty());
        // Freed back to a placeholder: the part goes, the reservation stays.
        let block = Region {
            base,
            len: 64 * M,
            protect: 0x4,
            flags: 7,
            part: false,
        };
        let mut all = Vec::new();
        insert_into(&mut all, block);
        insert_into(&mut all, part(base, 8 * M, 0x8404));
        assert!(release_part_in(&mut all, base));
        assert_eq!(all, vec![block]);
        assert!(!release_part_in(&mut all, base), "nothing more there");
        // A writable part over a read-only reservation's edge.
        let ro = Region {
            base: base + 8 * M,
            len: 8 * M,
            protect: 0x1004,
            flags: 3,
            part: false,
        };
        let mut all = Vec::new();
        insert_into(&mut all, ro);
        insert_into(&mut all, part(base + 6 * M, 4 * M, 0x2004));
        assert_eq!(no_write_of(&all), vec![(base + 10 * M, base + 16 * M)]);
    }

    /// With the map full a new region is not kept; one with a GPU write
    /// right takes the regions with none it overlaps out (never kept stale).
    #[test]
    fn a_full_map_never_keeps_memory_as_having_no_gpu_write_right_wrongly() {
        let mut all: Vec<Region> = (0..MOST_REGIONS)
            .map(|i| part(0x1_0000_0000 + i * 0x20_0000, 0x10_0000, 0x8404))
            .collect();
        let target = all[10];
        // Another base inside target's part: replaced (room made), kept.
        let (touches, kept) = insert_into(&mut all, part(target.base + 0x8_0000, 0x8_0000, 0x2004));
        assert!(touches && kept);
        // Full again: a reservation over another part, writable, not kept.
        assert_eq!(all.len(), MOST_REGIONS);
        let other = all[20];
        let res = Region {
            base: other.base,
            len: 0x10_0000,
            protect: 0x2004,
            flags: 3,
            part: false,
        };
        assert_eq!(insert_into(&mut all, res), (true, false));
        assert!(!all.contains(&other), "the no-write part it overlaps went");
        assert!(!all.contains(&res));
    }

    /// The thread's last look answers while the map is unchanged and the
    /// address is in the same stretch; a change of the map is seen.
    #[test]
    fn a_class_is_looked_up_again_once_the_map_changes() {
        // Far from anything a title or another test keeps.
        let base = 0x7e00_0000_0000usize;
        title_memory_protected(base, 0x20_0000, 0x2004, 3);
        assert_eq!(class_of(base + 0x1000), WB_RW);
        assert_eq!(class_of(base + 0x1f_ffff), WB_RW);
        assert_eq!(class_of(base + 0x20_0000), UNKEPT);
        assert_eq!(class_of(base - 1), UNKEPT);
        title_memory_protected(base, 0x20_0000, 0x2404, 3);
        assert_eq!(class_of(base + 0x1000), WC_RW);
        title_part_released(base);
        assert_eq!(class_of(base + 0x1000), UNKEPT);
        let mut split = Vec::new();
        by_class_in(base - 0x10, base + 0x10, |c, n| split.push((c, n)));
        assert_eq!(split, vec![(UNKEPT, 0x20)]);
    }

    /// What a count costs on the census's hot paths (a class looked up from
    /// the thread's last look, kept per thread): measured with
    /// `--ignored --nocapture`, said in engine-hooks.md's Census rules.
    #[test]
    #[ignore]
    fn the_cost_of_a_count() {
        let base = 0x7d00_0000_0000usize;
        title_memory_protected(base, 0x80_0000, 0x8404, 3);
        const N: usize = 1_000_000;
        let began = std::time::Instant::now();
        for i in 0..N {
            let c = class_of(base + (i % 0x8000) * 0x100);
            local_add(L_FILL, c, 256);
        }
        let ns = began.elapsed().as_nanos() as f64 / N as f64;
        println!("a count: {ns:.1} ns");
        title_part_released(base);
    }

    #[test]
    fn a_range_is_cut_around_the_holes() {
        let mut out = Vec::new();
        cut(0, 100, &[(10, 20), (30, 40)], &mut out);
        assert_eq!(out, vec![(0, 10), (20, 30), (40, 100)]);
        out.clear();
        cut(15, 35, &[(10, 20), (30, 40)], &mut out);
        assert_eq!(out, vec![(20, 30)]);
        out.clear();
        cut(12, 18, &[(10, 20)], &mut out);
        assert!(out.is_empty());
    }

    /// A range is split where the region it lies in changes.
    #[test]
    fn a_range_is_split_by_class_at_region_edges() {
        let all = vec![
            Region {
                base: 0x1000,
                len: 0x1000,
                protect: 0x4,
                flags: 0,
                part: false,
            },
            part(0x1400, 0x400, 0x8404),
        ];
        assert_eq!(look_up(&all, 0x1500), (EXEC_READ, 0x1400, 0x1800));
        assert_eq!(look_up(&all, 0x1100), (CPU, 0x1000, 0x1400));
        assert_eq!(look_up(&all, 0x1900), (CPU, 0x1800, 0x2000));
        assert_eq!(look_up(&all, 0x2100), (UNKEPT, 0x2000, usize::MAX));
        assert_eq!(look_up(&all, 0x10), (UNKEPT, 0, 0x1000));
    }

    #[test]
    fn classes_go_by_protection() {
        assert_eq!(class(0x8404), EXEC_READ);
        assert_eq!(class(0x1004), GPU_RO);
        assert_eq!(class(0x1404), GPU_RO);
        assert_eq!(class(0x2404), WC_RW);
        assert_eq!(class(0x2004), WB_RW);
        assert_eq!(class(0x801), NOACCESS);
        assert_eq!(class(0x4), CPU);
        assert_eq!(class(0x22004), OTHER);
        assert!(!no_write_protect(0x801));
        assert_eq!(page_class(0x180), 3);
        assert_eq!(page_class(0x380), 7);
        assert_eq!(kind_of(Some(2)), 2);
        assert_eq!(kind_of(Some(105)), 3, "single-pass dispatch on its own");
        assert_eq!(kind_of(Some(10)), 4);
        assert_eq!(kind_of(None), 5);
    }
}
