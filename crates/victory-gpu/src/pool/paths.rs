//! Where new texture memory of the card comes from, by the path that asked
//! for it, and `VICTORY_SMALL_HARD_STOP`.
//!
//! In the drive of 2026-11-30 23:08 the card went from 14.4 GB to 17.6 GB
//! against a budget of 14.4 GB in a gunfight, and the device failed. The
//! texture blocks went from 90 to 136 (2,944 MB), every one of the 46 a block
//! "made without room for textures that could not wait" (`super::BLOCKS`'s
//! `PAST`, 32 to 78): `super::Grow::Must`, a texture made outside the queue's
//! [`super::waiting`] (a draw's view, a copy, a barrier ...). The small
//! copies past the 97 % (`VICTORY_SMALL_IN_FREE`, `super::in_free`) took no
//! block: `Grow::No` makes none (`Pool::take_ripe`), and their 129,323 were
//! counted since the start, in free pieces that came free again and again.
//! These counters name the path of every block and of every allocation of
//! its own, so the next drive says which one it is.
//!
//! `VICTORY_SMALL_HARD_STOP=1` (off by default): while the card's
//! `CurrentUsage` (DXGI, LOCAL) is at or past its budget, a small copy (one
//! that begins at a later level, or whole and no larger than a small copy)
//! is made only into a free piece of a block there is or into the reserve
//! (`VICTORY_SMALL_RESERVE_MB`): no block, no allocation of its own. Not made
//! so, it waits as a texture that waits for a place does (the slot shows
//! what it showed, a NULL view or the neutral texture), counted "held at the
//! budget". The same for the textures made small grown again
//! (`crate::resource::grow_small` grows none) and for a copy made small on a
//! draw's need (`VICTORY_MUST_SMALL`), which then waits instead of being made
//! whole. `=2` holds the whole copies of textures the title fills too, those
//! a draw needs now among them (what the gunfight's `Grow::Must` blocks are
//! thought to be; the log of that drive did not tell small from whole, the
//! counters by kind do now): a draw then samples a missing texture instead
//! of taking the card past its budget. Never a render target or another texture the host writes, never
//! one the host copied into, never a copy's source or destination
//! ([`Kind::Exempt`]), never a texture of the texture pass's bakes or their
//! sources ([`Exempt`]: a bake drawn with a missing source keeps it).
//!
//! `=1` holds no whole copy: one a draw needs now still takes a block without
//! room as before. Only `=2` stops those, and copies' sources and
//! destinations are given theirs at any level. The blocks without room are
//! counted by the kind of copy that took them, so a drive says which.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Who asked for the host copy made on this thread (`crate::resource`'s
/// `hosted` says).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Caller {
    /// A barrier, an upload, the texture pass's bakes and their sources, a
    /// read back ...
    Other,
    /// A shader view a draw reads (`crate::resource::host_copy_shown`).
    Shown,
    /// A copy's source or destination (`crate::resource::host_resource_whole`).
    Whole,
}

/// What the copy made on this thread is, for the hard stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Never held: not a texture the title fills (a render target, depth,
    /// unordered access), one the host copied into, a copy's source or
    /// destination, or nothing said.
    Exempt,
    /// A copy of small levels, or a whole one no larger than a small copy.
    Small,
    /// A whole copy of a texture the title fills.
    Whole,
}

thread_local! {
    static CALLER: Cell<Caller> = const { Cell::new(Caller::Other) };
    static KIND: Cell<Kind> = const { Cell::new(Kind::Exempt) };
    /// The title texture (its table entry) whose copy is made on this
    /// thread, 0 none said: held ones are counted once each ([`SEEN`]).
    static KEY: Cell<usize> = const { Cell::new(0) };
    /// A copy was held on this thread since [`holding`] began.
    static HELD_HERE: Cell<bool> = const { Cell::new(false) };
    /// Nothing made on this thread is held now ([`Exempt`]).
    static EXEMPT: Cell<bool> = const { Cell::new(false) };
}

/// Runs `make`, which makes a host copy of title texture `key` for `caller`
/// of `kind`.
pub(crate) fn making<T>(caller: Caller, kind: Kind, key: usize, make: impl FnOnce() -> T) -> T {
    let was = (CALLER.replace(caller), KIND.replace(kind), KEY.replace(key));
    let made = make();
    CALLER.set(was.0);
    KIND.set(was.1);
    KEY.set(was.2);
    made
}

/// Runs `make`, which may make host copies, and says whether the hard stop
/// held one of them (its own answer, not the budget asked again).
pub(crate) fn holding<T>(make: impl FnOnce() -> T) -> (T, bool) {
    let was = HELD_HERE.replace(false);
    let made = make();
    let held = HELD_HERE.get();
    HELD_HERE.set(was || held);
    (made, held)
}

/// While it lives, with `on`, nothing made on this thread is held: the
/// texture pass's bakes and their sources, whose textures get their block
/// (a bake drawn with a missing source keeps what it drew). A `false` within
/// keeps the exemption of the one outside.
pub(crate) struct Exempt {
    was: bool,
    /// (Of this thread only.)
    _here: std::marker::PhantomData<*const ()>,
}

impl Exempt {
    pub(crate) fn new(on: bool) -> Self {
        let was = EXEMPT.get();
        EXEMPT.set(was || on);
        Self { was, _here: std::marker::PhantomData }
    }
}

impl Drop for Exempt {
    fn drop(&mut self) {
        EXEMPT.set(self.was);
    }
}

/// The kind of a host copy of a texture that the title fills or not
/// (`fills`), the host copied into or not (`wrote`), asked for as a copy's
/// source or destination or not (`whole`), begun at `level`, `small_whole`
/// if all of it is no larger than a small copy.
pub(crate) fn kind_of(fills: bool, wrote: bool, whole: bool, level: u32, small_whole: bool) -> Kind {
    if !fills || wrote || whole {
        Kind::Exempt
    } else if level > 0 || small_whole {
        Kind::Small
    } else {
        Kind::Whole
    }
}

/// The paths a texture's memory is asked for by, as the counters hold them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Path {
    /// The queue's pass over textures picked by index (`super::waiting`).
    Queue,
    /// Into a free piece only (`super::in_free`): must make nothing.
    InFree,
    /// A small copy a draw needs that may take the reserve
    /// (`super::reserve_for`), past it.
    Reserve,
    /// The whole copy a draw needs that may be made small instead
    /// (`super::small_if_new`, `VICTORY_MUST_SMALL`).
    OnNeed,
    /// A draw's shader view ([`Caller::Shown`]).
    Shown,
    /// A copy's source or destination ([`Caller::Whole`]).
    Copy,
    /// Anything else ([`Caller::Other`]).
    Other,
}

const PATHS: usize = Path::Other as usize + 1;

const NAMES: [&str; PATHS] = [
    "the queue",
    "into free pieces only (must be 0)",
    "the reserve's",
    "a draw's need that may be small",
    "a draw's view",
    "a copy",
    "other",
];

/// The path of the texture made on this thread: into free pieces only
/// (`free_only`), in the reserve's scope (`reserve`), the queue's
/// (`can_wait`), a whole copy that may be small (`small_if_new`), else by its
/// caller, the first that holds.
pub(super) fn path_of(free_only: bool, reserve: bool, can_wait: bool, small_if_new: bool, caller: Caller) -> Path {
    if free_only {
        Path::InFree
    } else if reserve {
        Path::Reserve
    } else if can_wait {
        Path::Queue
    } else if small_if_new {
        Path::OnNeed
    } else {
        match caller {
            Caller::Shown => Path::Shown,
            Caller::Whole => Path::Copy,
            Caller::Other => Path::Other,
        }
    }
}

/// The caller this thread's copy is made for.
pub(super) fn caller() -> Caller {
    CALLER.get()
}

/// The kind of this thread's copy ([`Kind::Exempt`] if none said).
pub(super) fn kind() -> Kind {
    KIND.get()
}

/// `path`'s name, as the line says it.
pub(super) fn name(path: Path) -> &'static str {
    NAMES[path as usize]
}

/// Since the start, by [`Path`]: blocks made with room on the card; blocks
/// made without (`Grow::Must`); allocations of their own (committed) and
/// their bytes.
static BLOCKS_ROOM: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];
static BLOCKS_PAST: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];
/// Since the start, the blocks made without room by the [`Kind`] of the copy
/// that took them: exempt (or made outside a texture's copy), small, whole.
static PAST_KIND: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static OWN: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];
static OWN_BYTES: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];
/// Since the start: textures made reserved (no memory at their making,
/// `crate::tiles`); small copies on a draw's need that found no place and
/// were made whole instead, as before (`VICTORY_MUST_SMALL`).
static RESERVED: AtomicU64 = AtomicU64::new(0);
static FELL_BACK: AtomicU64 = AtomicU64::new(0);

/// A block of textures was made for `path`, `past` without room.
pub(super) fn block_made(path: Path, past: bool) {
    let counts = if past { &BLOCKS_PAST } else { &BLOCKS_ROOM };
    counts[path as usize].fetch_add(1, Relaxed);
    if past {
        PAST_KIND[KIND.get() as usize].fetch_add(1, Relaxed);
    }
}

/// A host texture with memory of its own (`bytes`) was made on this thread
/// (`crate::resource`), or a reserved one (`reserved`, no memory yet).
pub(crate) fn own_made(bytes: u64, reserved: bool) {
    if reserved {
        RESERVED.fetch_add(1, Relaxed);
        return;
    }
    let path = super::path_now() as usize;
    OWN[path].fetch_add(1, Relaxed);
    OWN_BYTES[path].fetch_add(bytes, Relaxed);
}

/// A small copy a draw needed found no place and was made whole instead.
pub(crate) fn fell_back() {
    FELL_BACK.fetch_add(1, Relaxed);
}

/// `VICTORY_SMALL_HARD_STOP`: 0 off (unset, unreadable), 1 small copies, 2
/// whole copies too.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| level_of(std::env::var("VICTORY_SMALL_HARD_STOP").ok().as_deref()))
}

fn level_of(text: Option<&str>) -> u8 {
    text.and_then(|t| t.trim().parse::<u8>().ok()).map_or(0, |n| n.min(2))
}

/// Whether a copy of `kind` is held with the switch at `level` and the card
/// `at_budget`.
pub(crate) fn holds(level: u8, at_budget: bool, kind: Kind) -> bool {
    at_budget
        && match kind {
            Kind::Exempt => false,
            Kind::Small => level >= 1,
            Kind::Whole => level >= 2,
        }
}

/// Whether the card's `used` (DXGI LOCAL `CurrentUsage`) is at or past its
/// `budget`; not without numbers.
pub(crate) fn past_budget(memory: Option<[u64; 4]>) -> bool {
    memory.is_some_and(|[budget, used, ..]| budget > 0 && used >= budget)
}

/// [`past_budget`] now, as it was at most a tenth of a second ago (asked
/// for every texture made). False with the switch off.
pub(crate) fn at_budget() -> bool {
    if level() == 0 {
        return false;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let at = past_budget(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(at), Relaxed);
    at
}

/// Whether the copy made on this thread is held now ([`holds`]).
pub(crate) fn held_now() -> bool {
    let kind = KIND.get();
    kind != Kind::Exempt && !EXEMPT.get() && holds(level(), at_budget(), kind)
}

/// Since the start, held at the budget: asks for small copies, for whole
/// copies (`=2`), of them refused an allocation of their own; calls of
/// `crate::resource::grow_small` that grew nothing. And since the line
/// before: the textures held (each once, about: [`SEEN`]), small and whole.
/// A texture a draw reads through a table is asked for at every draw, so
/// the asks can be far more than the textures.
static HELD: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const HELD_SMALL: usize = 0;
const HELD_WHOLE: usize = 1;
const HELD_OWN: usize = 2;
const HELD_GROW: usize = 3;
const TEXTURES_SMALL: usize = 4;
const TEXTURES_WHOLE: usize = 5;

/// Places in [`SEEN`] (a power of two).
const SEEN_BITS: u32 = 14;

/// The textures held since the line before, by their key, one in each place
/// of a table of 16,384 (direct by a hash of the key): one held again finds
/// its key there and is not counted again. Two that share a place count each
/// time they take it from the other: "about". Cleared by each line.
static SEEN: [AtomicUsize; 1 << SEEN_BITS] = [const { AtomicUsize::new(0) }; 1 << SEEN_BITS];

/// Whether `key` is new to [`SEEN`] since it was cleared (0: always new).
fn first_held(key: usize) -> bool {
    if key == 0 {
        return true;
    }
    let at = (key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SEEN_BITS);
    SEEN[at as usize].swap(key, Relaxed) != key
}

/// The copy made on this thread was held at the budget; `own`: an
/// allocation of its own was refused.
pub(super) fn held(own: bool) {
    HELD_HERE.set(true);
    let whole = KIND.get() == Kind::Whole;
    HELD[if whole { HELD_WHOLE } else { HELD_SMALL }].fetch_add(1, Relaxed);
    if own {
        HELD[HELD_OWN].fetch_add(1, Relaxed);
    }
    if first_held(KEY.get()) {
        HELD[if whole { TEXTURES_WHOLE } else { TEXTURES_SMALL }].fetch_add(1, Relaxed);
    }
}

/// Whether `crate::resource::grow_small` grows nothing now (switch on, the
/// card at its budget); counted.
pub(crate) fn growth_held() -> bool {
    let held = !EXEMPT.get() && holds(level(), at_budget(), Kind::Small);
    if held {
        HELD[HELD_GROW].fetch_add(1, Relaxed);
    }
    held
}

/// Within an allocation of its own (`crate::resource`): whether the hard
/// stop refuses it ([`held_now`]); if so the texture waits
/// (`super::waits`), counted.
pub(crate) fn own_held() -> bool {
    let held = held_now();
    if held {
        super::note_waited();
        self::held(true);
    }
    held
}

/// `a, b, ...` of `counts` by [`NAMES`], the zeros left out (`none`: all 0).
fn by_path(counts: &[u64; PATHS], bytes: Option<&[u64; PATHS]>) -> String {
    let parts: Vec<String> = (0..PATHS)
        .filter(|&i| counts[i] > 0)
        .map(|i| match bytes {
            Some(b) => format!("{} {} ({} MB)", NAMES[i], counts[i], b[i] >> 20),
            None => format!("{} {} ({} MB)", NAMES[i], counts[i], (counts[i] * super::BLOCK) >> 20),
        })
        .collect();
    if parts.is_empty() { "none".into() } else { parts.join(", ") }
}

/// The paths line (`crate::resource::log_small_levels`, every five seconds
/// with the memory lines), and the frames and holds of the line before for
/// "a frame".
pub(crate) fn line() -> String {
    static BEFORE: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
    let load = |c: &[AtomicU64; PATHS]| c.each_ref().map(|n| n.load(Relaxed));
    // (The textures held since the line before: taken, and the table
    // cleared for the next.)
    let textures = [HELD[TEXTURES_SMALL].swap(0, Relaxed), HELD[TEXTURES_WHOLE].swap(0, Relaxed)];
    if textures != [0, 0] {
        for seen in &SEEN {
            seen.store(0, Relaxed);
        }
    }
    let held = HELD.each_ref().map(|n| n.load(Relaxed));
    let frame = crate::frame::current();
    let (frames, since) = {
        let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
        let now = held[HELD_SMALL] + held[HELD_WHOLE];
        let d = (frame.saturating_sub(before.0), now.saturating_sub(before.1));
        *before = (frame, now);
        d
    };
    line_of(
        &load(&BLOCKS_ROOM),
        &load(&BLOCKS_PAST),
        &load(&OWN),
        &load(&OWN_BYTES),
        PAST_KIND.each_ref().map(|n| n.load(Relaxed)),
        [RESERVED.load(Relaxed), FELL_BACK.load(Relaxed)],
        level(),
        level() > 0 && at_budget(),
        [held[HELD_SMALL], held[HELD_WHOLE], held[HELD_OWN], held[HELD_GROW]],
        textures,
        (since, frames),
    )
}

#[allow(clippy::too_many_arguments)]
fn line_of(
    room: &[u64; PATHS],
    past: &[u64; PATHS],
    own: &[u64; PATHS],
    own_bytes: &[u64; PATHS],
    [past_exempt, past_small, past_whole]: [u64; 3],
    [reserved, fell_back]: [u64; 2],
    level: u8,
    at: bool,
    [small, whole, refused, grow]: [u64; 4],
    [textures_small, textures_whole]: [u64; 2],
    (since, frames): (u64, u64),
) -> String {
    let stop = if level == 0 {
        "off (VICTORY_SMALL_HARD_STOP=1: small copies, =2: whole ones too)".to_string()
    } else {
        format!(
            "VICTORY_SMALL_HARD_STOP={level}, the card {} its budget now; held at the budget since the start, in asks (a \
             texture is asked for again at each draw that reads it): small copies {small}, whole copies {whole}, of them \
             refused an allocation of their own {refused}, growths held {grow}; since the last line {since} asks in {frames} \
             frames ({:.2} a frame), for about {textures_small} small and {textures_whole} whole textures",
            if at { "at or past" } else { "under" },
            since as f64 / frames.max(1) as f64
        )
    };
    format!(
        "texture memory made, by path, since the start: blocks with room: {}; blocks without room (could not wait): {}, by \
         the copy that took them: whole {past_whole}, small {past_small}, exempt or none said (a target, the host's, a \
         copy's, a bake's) {past_exempt}; allocations of their own: {}; reserved, no memory at their making {reserved}; \
         small copies a draw needed made whole instead {fell_back}; hard stop {stop}",
        by_path(room, None),
        by_path(past, None),
        by_path(own, Some(own_bytes)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hard_stop_comes_from_its_switch() {
        assert_eq!(level_of(None), 0);
        assert_eq!(level_of(Some("0")), 0);
        assert_eq!(level_of(Some("yes")), 0);
        assert_eq!(level_of(Some(" 1 ")), 1);
        assert_eq!(level_of(Some("2")), 2);
        assert_eq!(level_of(Some("9")), 2);
    }

    #[test]
    fn the_hard_stop_holds_small_copies_at_the_budget_and_whole_ones_at_2() {
        for kind in [Kind::Exempt, Kind::Small, Kind::Whole] {
            // Under the budget, or off: nothing held.
            assert!(!holds(1, false, kind));
            assert!(!holds(2, false, kind));
            assert!(!holds(0, true, kind));
        }
        assert!(holds(1, true, Kind::Small));
        assert!(!holds(1, true, Kind::Whole));
        assert!(holds(2, true, Kind::Small));
        assert!(holds(2, true, Kind::Whole));
        // Never a render target, one the host wrote, a copy's.
        assert!(!holds(1, true, Kind::Exempt));
        assert!(!holds(2, true, Kind::Exempt));
    }

    #[test]
    fn at_or_past_the_budget_is_used_against_budget() {
        const MB: u64 = 1 << 20;
        assert!(!past_budget(None));
        assert!(!past_budget(Some([14_400 * MB, 14_399 * MB, 0, 0])));
        assert!(past_budget(Some([14_400 * MB, 14_400 * MB, 0, 0])));
        assert!(past_budget(Some([14_400 * MB, 17_500 * MB, 0, 0])));
        // No budget said: nothing held.
        assert!(!past_budget(Some([0, 5 * MB, 0, 0])));
    }

    #[test]
    fn a_copy_s_kind_exempts_targets_host_writes_and_copies() {
        // A render target (not filled by the title), one the host copied
        // into, a copy's source or destination: never held.
        assert_eq!(kind_of(false, false, false, 3, false), Kind::Exempt);
        assert_eq!(kind_of(true, true, false, 3, false), Kind::Exempt);
        assert_eq!(kind_of(true, false, true, 3, false), Kind::Exempt);
        // From a later level, or small whole: small.
        assert_eq!(kind_of(true, false, false, 2, false), Kind::Small);
        assert_eq!(kind_of(true, false, false, 0, true), Kind::Small);
        assert_eq!(kind_of(true, false, false, 0, false), Kind::Whole);
    }

    #[test]
    fn each_making_has_one_path_the_first_that_holds() {
        use Caller::*;
        assert_eq!(path_of(true, true, true, true, Shown), Path::InFree);
        assert_eq!(path_of(false, true, true, true, Shown), Path::Reserve);
        assert_eq!(path_of(false, false, true, true, Shown), Path::Queue);
        assert_eq!(path_of(false, false, false, true, Shown), Path::OnNeed);
        assert_eq!(path_of(false, false, false, false, Shown), Path::Shown);
        assert_eq!(path_of(false, false, false, false, Whole), Path::Copy);
        assert_eq!(path_of(false, false, false, false, Other), Path::Other);
    }

    #[test]
    fn making_says_its_caller_and_kind_and_puts_them_back() {
        assert_eq!(caller(), Caller::Other);
        making(Caller::Shown, Kind::Small, 7, || {
            assert_eq!(caller(), Caller::Shown);
            assert_eq!((KIND.get(), KEY.get()), (Kind::Small, 7));
            making(Caller::Whole, Kind::Exempt, 9, || assert_eq!(caller(), Caller::Whole));
            assert_eq!((caller(), KEY.get()), (Caller::Shown, 7));
        });
        assert_eq!((caller(), KIND.get(), KEY.get()), (Caller::Other, Kind::Exempt, 0));
    }

    #[test]
    fn holding_says_what_was_held_inside_it_and_tells_the_one_outside() {
        let ((), outer) = holding(|| {
            let ((), inner) = holding(|| {});
            assert!(!inner);
            let ((), inner) = holding(|| HELD_HERE.set(true));
            assert!(inner);
        });
        assert!(outer);
        let ((), none) = holding(|| {});
        assert!(!none);
    }

    #[test]
    fn a_bake_s_copies_are_never_held() {
        assert!(!EXEMPT.get());
        {
            let _bake = Exempt::new(true);
            assert!(EXEMPT.get());
            {
                // (A nested `false` keeps the outer exemption.)
                let _not = Exempt::new(false);
                assert!(EXEMPT.get());
            }
            assert!(EXEMPT.get());
            making(Caller::Other, Kind::Whole, 1, || assert!(!held_now()));
        }
        assert!(!EXEMPT.get());
        let _off = Exempt::new(false);
        assert!(!EXEMPT.get());
    }

    #[test]
    fn a_texture_held_again_is_counted_once() {
        // (Keys of this test only: SEEN is shared with the others.)
        let key = 0x7777_0000_usize;
        assert!(first_held(key));
        assert!(!first_held(key));
        assert!(!first_held(key));
        assert!(first_held(key + 64));
        assert!(first_held(0));
        assert!(first_held(0));
    }

    #[test]
    fn the_line_names_each_path_with_its_blocks_and_bytes() {
        let mut room = [0; PATHS];
        let mut past = [0; PATHS];
        let mut own = [0; PATHS];
        let mut own_bytes = [0; PATHS];
        room[Path::Queue as usize] = 3;
        past[Path::Shown as usize] = 46;
        own[Path::Other as usize] = 2;
        own_bytes[Path::Other as usize] = 80 << 20;
        let s = line_of(&room, &past, &own, &own_bytes, [1, 5, 40], [0, 5], 1, true, [10, 0, 1, 4], [3, 0], (30, 60));
        assert!(s.contains("blocks with room: the queue 3 (192 MB);"), "{s}");
        assert!(s.contains("blocks without room (could not wait): a draw's view 46 (2944 MB), by the copy"), "{s}");
        assert!(s.contains("whole 40, small 5, exempt or none said (a target, the host's, a copy's, a bake's) 1;"), "{s}");
        assert!(s.contains("allocations of their own: other 2 (80 MB);"), "{s}");
        assert!(s.contains("made whole instead 5"), "{s}");
        assert!(s.contains("VICTORY_SMALL_HARD_STOP=1, the card at or past its budget now"), "{s}");
        assert!(s.contains("small copies 10, whole copies 0, of them refused an allocation of their own 1, growths held 4"), "{s}");
        assert!(s.contains("since the last line 30 asks in 60 frames (0.50 a frame), for about 3 small and 0 whole"), "{s}");
        let off =
            line_of(&[0; PATHS], &[0; PATHS], &[0; PATHS], &[0; PATHS], [0; 3], [0, 0], 0, false, [0; 4], [0; 2], (0, 0));
        assert!(off.contains("blocks with room: none; blocks without room (could not wait): none, by"), "{off}");
        assert!(off.contains("hard stop off"), "{off}");
    }
}
