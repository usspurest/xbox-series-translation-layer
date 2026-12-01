//! Slot eviction (`VICTORY_SLOT_EVICT=1`, off by default): under pressure,
//! idle host copies of textures the title fills are let go although title
//! slots a draw reads through a table show them.
//!
//! The idle sweep (`crate::resource::let_go_idle`) takes only copies nothing
//! but their title texture holds (`Why::SlotHeld` keeps the others), and a
//! texture drawn through a table always has a slot that shows it: on a full
//! card such copies stay for good while new textures wait. Here, after the
//! sweep, while the card is over a line: the idle ones (4 to 15 s unused, 3 s
//! over the budget; held by no list; not made again after an eviction within
//! [`PROTECT_MS`]) that only title slots a draw makes again by itself show,
//! the oldest first, until their bytes cover what is to be let go. Their
//! slots go back to waiting (the neutral texture, upstream c9c53541, or a null
//! view; `crate::descriptor::evict_slots`),
//! then the copy is taken under its lock if it is still idle, the same and
//! held by no list, and retired behind the running submissions
//! (`crate::host::retire`). The next use makes the copy again from title
//! memory, as a new texture's, and its slots after it.
//!
//! Ported from upstream another project (another project; ported there
//! from another project), with its fixes:
//! (psttt432454) and 0b6f6a5d (Manley.B), the line; cf338eab (EspressU), a slot
//! being made is not waited for; 739f8339 (Eduardo Oliveira), the idle time
//! within the ring, the table let go before the heaps are walked; 6a39f4f2
//! (Jose), a busy slot keeps its texture; 156e3567 (Harnoor Singh), empty
//! passes back off; fd47ef4f (Tristan1019-user), the totals kept; 5a1c053f and
//! (another project), the look aside and its flag cleared on a panic;
//! and (another project), a busy or changed slot keeps its texture, the heap's
//! identity and the slot's key carried through the plan; 055615fb
//! (another project), the card's use counted as the texture queue counts it; and
//! (another project), the lines below the queue's own byte line. Here the
//! count is the queue's whole weighing (`crate::resource::evict_counted`:
//! the ray term upstream lacks included, and under `VICTORY_TEXTURE_BUDGET_MB`
//! the textures' bytes against that limit), a slot counts as made again by a
//! draw only if that draw read it (`HostHeap::made_again_by_a_draw`), and
//! upstream's marks of sampled slots (`crate::sampled`) are not taken.
//! GPL-3.0-or-later.
//!
//! `VICTORY_SLOT_EVICT_BY_INDEX=1` (off by default; only with
//! `VICTORY_SLOT_EVICT=1`): a texture title slots shaders pick by index show
//! may go too, by upstream's rule for such a slot (a table showed it once:
//! `HostHeap::by_index_evictable`; `=2`: any title slot), once its host copy
//! was not asked for in `VICTORY_SLOT_EVICT_BY_INDEX_IDLE_MS` (15,000) and
//! it is outside the protect time; never while a list holds it, a dynamic
//! slot shows it or a draw's table showed it lately. A shader picking a slot
//! by index never asks for the host copy, so for such a texture that time is
//! the time since its copy was made or asked for through a table or a list:
//! it does not tell one shaders still sample (on screen) from one they do
//! not. So a texture is let go so once: made again after that, it is not let
//! go so again (`Look::once`). Those slots show the neutral texture (grey)
//! and are held ([`by_index_back`]): for the hold
//! (`VICTORY_SLOT_EVICT_BY_INDEX_HOLD_MS`, the protect time unless said) and
//! while the card is over the stop line, at most
//! `VICTORY_SLOT_EVICT_BY_INDEX_HOLD_MAX_MS` (120,000; 0: no most). Under the
//! stop line they go back as much as half the room under the start line
//! covers every [`ROOM_MS`] (the longest held first, a texture's bytes once
//! for all its slots), not all at once. Then they go back into the queue of
//! textures picked by index, due, the way a written slot goes: made whole
//! with room, else from their small levels (`VICTORY_SMALL_WHEN_FULL=1`) or
//! held there until there is room. Nothing else would make them again: no
//! draw reads them through a table and nothing asks for their host copy.

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};

/// Since the start: host copies let go and their bytes; slots put back to
/// waiting; copies made again after an eviction, and of them those back
/// within [`FAST_BACK_MS`] (let go too soon), and the tenths of a second they
/// were away, summed; textures kept at the last moment as a slot was busy or
/// had changed, as a draw used them meanwhile, and (aside) at their second
/// look; of those let go, small copies (`VICTORY_SMALL_WHEN_FULL`).
pub(crate) static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// As of the last pass: whether eviction is on (between its two lines, on
/// the way down), what was counted against the lines, the start line, the
/// stop line and the queue's line (bytes) and the bytes to let go; of the
/// last look, the idle-looking copies found, those skipped as back within
/// the protect time and as held by a list, then of the copies a slot showed,
/// those kept as a draw's table showed them lately and those blocked by a
/// dynamic slot and by a slot shaders pick by index.
pub(crate) static STATE: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// Since the start, of the looks aside: looks, their microseconds, the
/// longest look's; textures let go at the next sweep, those kept at their
/// second look, and the longest carrying out (microseconds).
static ASIDE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A texture back within this time was a bad victim; one that came back
/// is not a victim again for [`PROTECT_MS`] (10 s over the budget).
const FAST_BACK_MS: u64 = 2_000;
const PROTECT_MS: u64 = 60_000;

/// The title textures looked at under one hold of the table's lock.
const LOOK_PART: usize = 4096;

/// On between the lines on the way down ([`plan`]).
static EVICTING: AtomicBool = AtomicBool::new(false);

/// No pass before this ([`backoff_ms`]).
static NEXT_MS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_SLOT_EVICT=1` (off by default; upstream's launcher turns it on):
/// the start line `VICTORY_SLOT_EVICT_PERCENT` of the card's budget (85, 50
/// to 97), the stop line `VICTORY_SLOT_EVICT_LOW_PERCENT` (the start line
/// less 10, 40 to the start line less 1), and at most
/// `VICTORY_SLOT_EVICT_MB` (256, 16 to 2048; 768 at least over the budget)
/// let go a pass. Both lines are kept under the texture queue's line
/// ([`lines`]).
fn settings() -> Option<(u64, u64, u64)> {
    static S: std::sync::OnceLock<Option<(u64, u64, u64)>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        crate::switch::on("VICTORY_SLOT_EVICT").then(|| {
            let high = num("VICTORY_SLOT_EVICT_PERCENT").unwrap_or(85).clamp(50, 97);
            let low = num("VICTORY_SLOT_EVICT_LOW_PERCENT");
            let low = low.unwrap_or(high - 10).clamp(40, high - 1);
            let cap = num("VICTORY_SLOT_EVICT_MB").unwrap_or(256).clamp(16, 2048) << 20;
            tracing::info!(
                high,
                low,
                cap_mb = cap >> 20,
                "VICTORY_SLOT_EVICT=1: idle host copies of textures that slots show are let go \
                 under pressure"
            );
            (high, low, cap)
        })
    })
}

/// [`by_index`]'s settings: `any` (`=2`: any title slot picked by index,
/// else one a table showed once), the idle time asked of such a texture,
/// the hold (`None`: the job's protect time) and the longest hold while the
/// card is over the stop line (0: none).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ByIndex {
    pub(crate) any: bool,
    pub(crate) idle_ms: u64,
    pub(crate) hold_ms: Option<u64>,
    pub(crate) max_ms: u64,
}

/// `VICTORY_SLOT_EVICT_BY_INDEX` (off unless set and not `0`; only with
/// `VICTORY_SLOT_EVICT=1`; see the module's text):
/// `VICTORY_SLOT_EVICT_BY_INDEX_IDLE_MS` (15,000, 3,000 to 600,000),
/// `VICTORY_SLOT_EVICT_BY_INDEX_HOLD_MS` (the protect time unless said; 1,000
/// to 600,000) and `VICTORY_SLOT_EVICT_BY_INDEX_HOLD_MAX_MS` (120,000; 0:
/// held while the card is over the stop line however long).
pub(crate) fn by_index() -> Option<ByIndex> {
    static S: std::sync::OnceLock<Option<ByIndex>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok());
        settings()?;
        if !crate::switch::on("VICTORY_SLOT_EVICT_BY_INDEX") {
            return None;
        }
        let any = std::env::var("VICTORY_SLOT_EVICT_BY_INDEX").is_ok_and(|v| v.trim() == "2");
        let idle_ms = num("VICTORY_SLOT_EVICT_BY_INDEX_IDLE_MS").unwrap_or(15_000);
        let idle_ms = idle_ms.clamp(3_000, 600_000);
        let hold_ms = num("VICTORY_SLOT_EVICT_BY_INDEX_HOLD_MS").map(|v| v.clamp(1_000, 600_000));
        let max_ms = num("VICTORY_SLOT_EVICT_BY_INDEX_HOLD_MAX_MS").unwrap_or(120_000);
        tracing::info!(
            any,
            idle_ms,
            hold_ms = hold_ms.unwrap_or(0),
            max_ms,
            "VICTORY_SLOT_EVICT_BY_INDEX: textures shown by slots shaders pick by index may be let \
             go too; their slots show grey and go back into the queue after a hold"
        );
        Some(ByIndex { any, idle_ms, hold_ms, max_ms })
    })
}

/// Since the start, with [`by_index`]: textures let go that slots picked by
/// index showed and their bytes; such slots made grey and held, and put back
/// into the queue, of them after the longest hold (the card still over the
/// stop line); textures of those made again, of them within [`FAST_BACK_MS`]
/// and within their hold (asked for while grey), and the tenths of a second
/// they were away, summed.
static BY_INDEX: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// As of the last look, with [`by_index`]: textures slots picked by index
/// showed that may go by their rule (before the idle time), of them those
/// asked for too lately, those kept as let go so once already
/// (`Look::once`), and those chosen.
static BY_INDEX_LOOK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A slot picked by index held out of the queue ([`by_index_back`]): the
/// moment it was let go (milliseconds, `crate::host::now_ms`), its hold, and
/// its title texture with that texture's bytes (what making it again costs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hold {
    since: u64,
    hold: u64,
    at: usize,
    bytes: u64,
}

/// The holds by (heap identity, slot).
type Held = std::collections::HashMap<(u64, u32), Hold>;

/// [`HELD`]: the holds; the slots whose hold is over, by heap, until that
/// heap's queue takes them; and the bytes handed back since a moment
/// (milliseconds), against the room under the start line ([`ROOM_MS`]).
#[derive(Default)]
struct Holds {
    held: Held,
    due: std::collections::HashMap<u64, Vec<u32>>,
    since: u64,
    handed: u64,
}
static HELD: std::sync::Mutex<Option<Holds>> = std::sync::Mutex::new(None);

/// How many [`HELD`] holds, how many slots wait for their heap's queue, and
/// the first moment a hold may be over.
static HELD_N: AtomicU64 = AtomicU64::new(0);
static DUE_N: AtomicU64 = AtomicU64::new(0);
static HELD_FIRST_MS: AtomicU64 = AtomicU64::new(u64::MAX);

/// Under the stop line, held slots go back as much as half the room under
/// the start line covers in this time: the uploads they bring show in the
/// counted bytes a while later.
const ROOM_MS: u64 = 2_000;

/// Textures let go with slots picked by index (title texture), and their
/// hold, until they are made again ([`came_back`]); cleared past
/// [`AWAY_MOST`] (a texture freed meanwhile stays in it).
static AWAY: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> =
    std::sync::Mutex::new(None);
static AWAY_N: AtomicU64 = AtomicU64::new(0);
const AWAY_MOST: usize = 1 << 16;

/// Whether the card was at or under the stop line at the last pass.
fn below_stop() -> bool {
    STATE[1].load(Relaxed) <= STATE[3].load(Relaxed)
}

/// Whether a texture whose slots are `slots`, its host copy last asked for
/// at `used` (tenths of a second, as [`crate::host::moment`] counts them),
/// may go at `now`: one any slot picked by index shows only once not asked
/// for in `idle_ms` (which a shader's pick by index never does: see the
/// module's text).
fn idle_for_by_index(
    slots: &[crate::descriptor::EvictionSlot],
    used: u64,
    now: u64,
    idle_ms: u64,
) -> bool {
    !slots.iter().any(|s| s.by_index) || now.saturating_sub(used) * 100 >= idle_ms
}

/// What [`release`] took out of the holds: their (heap, slot) in order, how
/// many went by the longest hold, the bytes of their textures, and whether a
/// hold that is over stays (for the stop line or the room).
#[derive(Debug, Default, PartialEq, Eq)]
struct Released {
    back: Vec<(u64, u32)>,
    by_max: u64,
    bytes: u64,
    waiting: bool,
}

/// The holds of `held` that are over at `now_ms`, taken out: their hold
/// passed and the card at or under the stop line (`below_stop`), as many as
/// `room` covers with the `handed` bytes handed back already (the longest
/// held first, a texture's bytes once for all its slots; the first always
/// while nothing was handed: else a texture bigger than the room stayed
/// grey), or (the card over it) `max_ms` passed too (0: never), whatever the
/// room.
fn release(
    held: &mut Held,
    now_ms: u64,
    below_stop: bool,
    max_ms: u64,
    room: u64,
    handed: u64,
) -> Released {
    let mut over: Vec<((u64, u32), Hold, bool)> = held
        .iter()
        .filter_map(|(&key, &h)| {
            let away = now_ms.saturating_sub(h.since);
            let by_max = !below_stop && max_ms != 0 && away >= max_ms.max(h.hold);
            (away >= h.hold && (below_stop || by_max)).then_some((key, h, by_max))
        })
        .collect();
    over.sort_unstable_by_key(|&(key, h, _)| (h.since, h.at, key));
    let mut out = Released::default();
    let mut charged = std::collections::HashSet::new();
    let mut refused = std::collections::HashSet::new();
    for (key, h, by_max) in over {
        if !by_max && refused.contains(&h.at) {
            continue;
        }
        let cost = if charged.contains(&h.at) { 0 } else { h.bytes };
        let sum = handed.saturating_add(out.bytes);
        if !by_max && cost > 0 && sum > 0 && sum.saturating_add(cost) > room {
            refused.insert(h.at);
            continue;
        }
        charged.insert(h.at);
        out.bytes += cost;
        out.by_max += u64::from(by_max);
        out.back.push(key);
        held.remove(&key);
    }
    out.back.sort_unstable();
    out.waiting = held.values().any(|h| now_ms.saturating_sub(h.since) >= h.hold);
    out
}

/// The first moment a hold of `held` may be over.
fn first_open(held: &Held) -> u64 {
    held.values().map(|h| h.since.saturating_add(h.hold)).min().unwrap_or(u64::MAX)
}

/// [`HELD_N`] and [`DUE_N`] from `holds`.
fn held_counts(holds: &Holds) {
    HELD_N.store(holds.held.len() as u64, Relaxed);
    DUE_N.store(holds.due.values().map(|d| d.len() as u64).sum(), Relaxed);
}

/// The texture queue of heap `heap` asks, before it hands out the due slots
/// (`HostHeap::texture_slots_due`): its slots picked by index whose texture
/// slot eviction let go and whose hold is over, which it puts back as
/// written now. Every heap's holds are looked at together ([`release`]) and
/// the slots kept by heap until that heap's queue asks: one heap's asking
/// first does not shut out another's. Nothing but two loads while nothing
/// is held or due.
pub(crate) fn by_index_back(heap: u64) -> Vec<u32> {
    let (held_n, due_n) = (HELD_N.load(Relaxed), DUE_N.load(Relaxed));
    if held_n == 0 && due_n == 0 {
        return Vec::new();
    }
    let now_ms = crate::host::now_ms();
    let open = held_n != 0 && now_ms >= HELD_FIRST_MS.load(Relaxed);
    if !open && due_n == 0 {
        return Vec::new();
    }
    let Some(b) = by_index() else {
        return Vec::new();
    };
    let mut holds = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(h) = holds.as_mut() else {
        return Vec::new();
    };
    if open {
        if now_ms.saturating_sub(h.since) >= ROOM_MS {
            (h.since, h.handed) = (now_ms, 0);
        }
        let room = STATE[2].load(Relaxed).saturating_sub(STATE[1].load(Relaxed)) / 2;
        let out = release(&mut h.held, now_ms, below_stop(), b.max_ms, room, h.handed);
        h.handed = h.handed.saturating_add(out.bytes);
        for &(id, index) in &out.back {
            h.due.entry(id).or_default().push(index);
        }
        // Holds over but for the stop line or the room are looked at four
        // times a second.
        let first = first_open(&h.held);
        HELD_FIRST_MS.store(if out.waiting { now_ms.saturating_add(250) } else { first }, Relaxed);
        BY_INDEX[3].fetch_add(out.back.len() as u64, Relaxed);
        BY_INDEX[4].fetch_add(out.by_max, Relaxed);
    }
    let back = h.due.remove(&heap).unwrap_or_default();
    held_counts(h);
    back
}

/// Heap `heap` is gone: its holds and its slots due go with it (its
/// identity is never another heap's).
pub(crate) fn by_index_heap_gone(heap: u64) {
    if HELD_N.load(Relaxed) == 0 && DUE_N.load(Relaxed) == 0 {
        return;
    }
    let mut holds = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(h) = holds.as_mut() else {
        return;
    };
    h.held.retain(|&(id, _), _| id != heap);
    h.due.remove(&heap);
    held_counts(h);
}

/// Title texture `at` was let go (`bytes`), some slots picked by index
/// showing it: `reset`, those of them put back to waiting
/// (`crate::descriptor::evict_slots`), are held out of the queue for the
/// hold ([`by_index_back`]), and the texture noted for [`came_back`].
fn by_index_let_go(
    at: usize,
    bytes: u64,
    reset: &[crate::descriptor::EvictionSlot],
    protect_ms: u64,
) {
    let Some(b) = by_index() else {
        return;
    };
    let hold = b.hold_ms.unwrap_or(protect_ms);
    let now_ms = crate::host::now_ms();
    BY_INDEX[0].fetch_add(1, Relaxed);
    BY_INDEX[1].fetch_add(bytes, Relaxed);
    {
        let mut away = AWAY.lock().unwrap_or_else(|e| e.into_inner());
        let away = away.get_or_insert_default();
        if away.len() >= AWAY_MOST {
            away.clear();
        }
        away.insert(at, hold);
        AWAY_N.store(away.len() as u64, Relaxed);
    }
    if reset.is_empty() {
        return;
    }
    let mut holds = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let h = holds.get_or_insert_default();
    for slot in reset {
        h.held.insert((slot.heap_id, slot.index), Hold { since: now_ms, hold, at, bytes });
    }
    held_counts(h);
    HELD_FIRST_MS.fetch_min(now_ms.saturating_add(hold), Relaxed);
    drop(holds);
    BY_INDEX[2].fetch_add(reset.len() as u64, Relaxed);
}

/// Whether a pass's look runs on a thread of its own
/// (`VICTORY_SLOT_EVICT_ASIDE`, on unless `0`; upstream, another project):
/// the look walks every title texture and every slot of every heap, 28-104
/// ms on upstream's cards. Aside, the choice is carried out at the next
/// submission's sweep ([`ready`]), each texture looked at again first.
fn aside() -> bool {
    crate::toggled!("VICTORY_SLOT_EVICT_ASIDE")
}

/// What a pass asks for: the bytes to let go, how long and for how many
/// frames a copy must have been unused, the frame of the pass and the frame
/// `idle_ms` before it, how long a texture that came back is not taken
/// again, and whether the card was over its budget.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Job {
    pub(crate) need: u64,
    pub(crate) idle_ms: u64,
    pub(crate) frames: u64,
    pub(crate) frame: u64,
    pub(crate) cutoff: u64,
    pub(crate) protect_ms: u64,
    pub(crate) over: bool,
}

/// What the look found: the idle copies (title texture, last use, bytes),
/// the host texture of each (raw pointer to title texture), the counts of
/// those skipped as back within the protect time and as held by a list, and
/// (`once`) those of them let go with slots picked by index before and made
/// again since: with [`by_index`] such a texture is not let go so again, as
/// nothing tells whether shaders still sample it (the module's text).
#[derive(Default)]
pub(crate) struct Look {
    pub(crate) copies: Vec<(usize, u64, u64)>,
    pub(crate) raws: std::collections::HashMap<usize, usize>,
    pub(crate) protected: u64,
    pub(crate) listed: u64,
    pub(crate) once: std::collections::HashSet<usize>,
}

/// A texture [`choose`] picked: its title texture, its host texture (raw
/// pointer) and the slots that show it.
#[derive(Debug)]
pub(crate) struct Victim {
    pub(crate) at: usize,
    pub(crate) raw: usize,
    pub(crate) slots: Vec<crate::descriptor::EvictionSlot>,
}

/// After the sweep (`crate::resource::let_go_idle`), with the card's
/// `memory` and the sweep's idle time: a pass, if the switch is on and the
/// card is over the start line (or on the way down to the stop line).
pub(crate) fn pass(memory: Option<[u64; 4]>, idle_ms: u64, frames: u64) {
    let Some((high, low, cap)) = settings() else {
        return;
    };
    let Some([budget, used, ..]) = memory else {
        return;
    };
    let now_ms = crate::host::now_ms();
    let frame = crate::frame::current();
    let over = used >= budget;
    // (Within the ring's two minutes; 739f8339.)
    let idle_ms = if over { 3_000 } else { idle_ms.clamp(4_000, 15_000) };
    let cutoff = record_frame_ring(frame, now_ms, idle_ms);
    // (Under `VICTORY_TEXTURE_BUDGET_MB`: the textures' bytes against that
    // limit, as the queue weighs them.)
    let (of, counted, line, align) = crate::resource::evict_counted(budget, used);
    let (start, stop) = lines(of, (high, low), line, align);
    let cap = if over { cap.max(768 << 20) } else { cap };
    let (on, need) = plan(EVICTING.load(Relaxed), counted, start, stop, cap);
    EVICTING.store(on, Relaxed);
    for (s, v) in STATE.iter().zip([u64::from(on), counted, start, stop, line, need]) {
        s.store(v, Relaxed);
    }
    if need == 0 {
        return;
    }
    // Not yet a frame `idle_ms` back: nothing is known idle by its slots.
    let Some(cutoff) = cutoff else {
        return;
    };
    if now_ms < NEXT_MS.load(Relaxed) {
        return;
    }
    let protect_ms = if over { 10_000 } else { PROTECT_MS };
    let job = Job { need, idle_ms, frames, frame, cutoff, protect_ms, over };
    if aside() {
        look_aside(job);
        return;
    }
    let victims = choose(look(&job), &job);
    let (n, _) = apply(victims, &job, false);
    NEXT_MS.store(now_ms.saturating_add(backoff_ms(n, over)), Relaxed);
}

/// Milliseconds to wait before the next pass (upstream 156e3567, Harnoor
/// Singh): 15 s after one that let nothing go (its look over every slot of
/// every heap gains nothing then), else 2 s over the budget and 5 s under.
fn backoff_ms(evicted: u64, over: bool) -> u64 {
    match (evicted, over) {
        (0, _) => 15_000,
        (_, true) => 2_000,
        (_, false) => 5_000,
    }
}

/// Whether eviction is on from here (`evicting`: it was on after the last
/// pass) and how many bytes to let go now, with `used` counted against the
/// lines: it starts once over `high`, then lets go of the excess over `low`,
/// at most `cap` a pass, until it reaches `low`, and stops: the card does
/// not sit on one line, freeing and making copies again every second.
fn plan(evicting: bool, used: u64, high: u64, low: u64, cap: u64) -> (bool, u64) {
    if !evicting && used <= high {
        return (false, 0);
    }
    match used.saturating_sub(low) {
        0 => (false, 0),
        need => (true, need.min(cap)),
    }
}

/// The start and stop lines in bytes of a budget of `budget`, from the
/// percentages `high` and `low`, under the texture queue's line `line`
/// (upstream, another project). `align`: the queue refuses at its byte
/// line, so eviction starts at it (`high` at most a byte under it) and stops
/// 6 % of the budget under the start. Else by percentages, the start at most
/// the line's (50 to 97) and the stop 6 under the start (40 at least).
fn lines(budget: u64, (high, low): (u64, u64), line: u64, align: bool) -> (u64, u64) {
    let percent = budget / 100;
    if align && line > 0 {
        let high = (percent * high).min(line - 1);
        let low = (percent * low).min(high.saturating_sub(percent * 6));
        (high, low)
    } else {
        let line_pct = (line * 100 / budget.max(1)).clamp(50, 97);
        let high = high.min(line_pct);
        let low = low.min(high.saturating_sub(6).max(40));
        (percent * high, percent * low)
    }
}

/// [`plan`] with [`lines`].
#[cfg(test)]
fn plan_for_queue(
    evicting: bool,
    budget: u64,
    counted: u64,
    (high, low, cap): (u64, u64, u64),
    line: u64,
    align: bool,
) -> (bool, u64) {
    let (high, low) = lines(budget, (high, low), line, align);
    plan(evicting, counted, high, low, cap)
}

/// The latest frame of `ring` (frame, milliseconds, oldest first) at or
/// before `at_ms`; `None` if the ring does not reach back that far.
fn frame_at(ring: &std::collections::VecDeque<(u64, u64)>, at_ms: u64) -> Option<u64> {
    ring.iter().rev().find(|&&(_, ms)| ms <= at_ms).map(|&(frame, _)| frame)
}

/// Notes `(frame, now_ms)`, at most a point a second and two minutes of
/// them, and gives the frame `idle_ms` ago.
fn record_frame_ring(frame: u64, now_ms: u64, idle_ms: u64) -> Option<u64> {
    static RING: std::sync::Mutex<std::collections::VecDeque<(u64, u64)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    if ring.back().is_none_or(|&(_, ms)| now_ms >= ms + 1000) {
        ring.push_back((frame, now_ms));
    }
    while ring.len() > 120 {
        ring.pop_front();
    }
    frame_at(&ring, now_ms.saturating_sub(idle_ms))
}

/// The addresses of the oldest of `copies` (address, last use, bytes),
/// sorted, whose bytes first cover `need`.
fn oldest_covering(mut copies: Vec<(usize, u64, u64)>, need: u64) -> Vec<usize> {
    copies.sort_by_key(|&(_, used, _)| used);
    let mut sum = 0u64;
    let mut out: Vec<usize> = copies
        .into_iter()
        .take_while(|&(_, _, bytes)| {
            let more = sum < need;
            sum += bytes;
            more
        })
        .map(|(at, ..)| at)
        .collect();
    out.sort_unstable();
    out
}

/// Up to `most` entries of the table `all` from `from` on, and where the
/// next part begins (`None`: that was the last).
pub(crate) fn table_part(
    all: &std::collections::BTreeSet<usize>,
    from: usize,
    most: usize,
) -> (Vec<usize>, Option<usize>) {
    let part: Vec<usize> = all.range(from..).take(most).copied().collect();
    let next = match part.last() {
        Some(&last) if part.len() == most => last.checked_add(1),
        _ => None,
    };
    (part, next)
}

/// The look: every title texture, [`LOOK_PART`] at a time
/// (`crate::resource::evict_look_part`).
fn look(job: &Job) -> Look {
    let mut look = Look::default();
    let mut from = 0usize;
    while let Some(next) = crate::resource::evict_look_part(from, LOOK_PART, job, &mut look) {
        from = next;
    }
    look
}

/// Of what the look found, the textures whose slots may all be let go
/// (`crate::descriptor::evictable_slots`), the oldest first, until their
/// bytes cover the job's need. (The slots after the table: a thread making a
/// slot takes the table under the slot's lock; 739f8339.)
fn choose(look: Look, job: &Job) -> Vec<Victim> {
    let Look { mut copies, raws, protected, listed, once } = look;
    for (s, v) in STATE[6..].iter().zip([copies.len() as u64, protected, listed, 0, 0, 0]) {
        s.store(v, Relaxed);
    }
    for s in &BY_INDEX_LOOK {
        s.store(0, Relaxed);
    }
    if copies.is_empty() {
        return Vec::new();
    }
    let (mut slots, showing) = crate::descriptor::evictable_slots(&raws, job.frame, job.cutoff);
    STATE[9].store(showing.seen, Relaxed);
    STATE[10].store(showing.dynamic, Relaxed);
    STATE[11].store(showing.indexed, Relaxed);
    copies.retain(|&(at, ..)| slots.contains_key(&at));
    // Shown by slots picked by index: only once not asked for in longer,
    // and not again once made again after such an eviction.
    let by_index_on = by_index();
    if let Some(b) = by_index_on {
        let now = crate::host::moment() & 0xffff_ffff;
        let before = copies.len();
        copies.retain(|&(at, used, _)| {
            slots.get(&at).is_none_or(|s| idle_for_by_index(s, used, now, b.idle_ms))
        });
        let fresh = before - copies.len();
        let before = copies.len();
        copies.retain(|&(at, ..)| !once.contains(&at) || !shown_by_index(slots.get(&at)));
        BY_INDEX_LOOK[0].store(showing.taken, Relaxed);
        BY_INDEX_LOOK[1].store(fresh as u64, Relaxed);
        BY_INDEX_LOOK[2].store((before - copies.len()) as u64, Relaxed);
    }
    let raw_of: std::collections::HashMap<usize, usize> =
        raws.iter().map(|(&raw, &at)| (at, raw)).collect();
    let victims: Vec<Victim> = oldest_covering(copies, job.need)
        .into_iter()
        .filter_map(|at| Some(Victim { at, raw: *raw_of.get(&at)?, slots: slots.remove(&at)? }))
        .collect();
    if by_index_on.is_some() {
        let chosen = victims.iter().filter(|v| shown_by_index(Some(&v.slots))).count();
        BY_INDEX_LOOK[3].store(chosen as u64, Relaxed);
    }
    victims
}

/// Whether some slot picked by index is among `slots`.
fn shown_by_index(slots: Option<&Vec<crate::descriptor::EvictionSlot>>) -> bool {
    slots.is_some_and(|s| s.iter().any(|s| s.by_index))
}

/// The choice of the last look aside, waiting for the next sweep.
static READY: std::sync::Mutex<Option<(Job, Vec<Victim>)>> = std::sync::Mutex::new(None);
static HAS_READY: AtomicBool = AtomicBool::new(false);

/// A look aside is running (one at a time).
static LOOKING: AtomicBool = AtomicBool::new(false);

/// Begins the look on a thread of its own, unless one runs or a choice
/// waits to be carried out.
fn look_aside(job: Job) {
    if HAS_READY.load(Acquire) || LOOKING.swap(true, AcqRel) {
        return;
    }
    let walk = move || {
        // Cleared however the look ends, a panic included: else no look
        // would run again (40e39dbf).
        struct Done;
        impl Drop for Done {
            fn drop(&mut self) {
                LOOKING.store(false, Release);
            }
        }
        let _done = Done;
        let began = std::time::Instant::now();
        let victims = choose(look(&job), &job);
        let us = began.elapsed().as_micros() as u64;
        ASIDE[0].fetch_add(1, Relaxed);
        ASIDE[1].fetch_add(us, Relaxed);
        ASIDE[2].fetch_max(us, Relaxed);
        if victims.is_empty() {
            NEXT_MS.store(crate::host::now_ms().saturating_add(backoff_ms(0, job.over)), Relaxed);
        } else {
            *READY.lock().unwrap_or_else(|e| e.into_inner()) = Some((job, victims));
            HAS_READY.store(true, Release);
        }
    };
    if std::thread::Builder::new().name("victory-slot-look".into()).spawn(walk).is_err() {
        LOOKING.store(false, Release);
    }
}

/// At every submission's sweep: carries out the choice a look aside made,
/// if one waits. Nothing but a load with the switch off.
pub(crate) fn ready() {
    if !HAS_READY.load(Acquire) || !HAS_READY.swap(false, AcqRel) {
        return;
    }
    let Some((job, victims)) = READY.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let began = std::time::Instant::now();
    let (n, _) = apply(victims, &job, true);
    ASIDE[5].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    NEXT_MS.store(crate::host::now_ms().saturating_add(backoff_ms(n, job.over)), Relaxed);
}

/// Whether `victim`, chosen by a look aside a while ago, may still be let
/// go: its texture as the look found it (`crate::resource::evict_still`)
/// and every one of its slots still showing it and still safe to put back
/// to waiting (`crate::descriptor::slots_still_evictable`).
fn still_victim(victim: &Victim, job: &Job) -> bool {
    crate::resource::evict_still(victim.at, victim.raw, job.idle_ms, job.frames)
        && crate::descriptor::slots_still_evictable(
            victim.raw,
            &victim.slots,
            crate::frame::current(),
            job.cutoff,
        )
}

/// Lets go of the host copies of `victims` with their slots; how many and
/// their bytes. `again`: chosen aside a while ago, each is looked at once
/// more first ([`still_victim`]). A texture one of whose slots is busy or
/// changed keeps its copy, and the slots already reset are made again
/// before the next submission (8c82f6e4, 846517fd); so is one used
/// meanwhile.
pub(crate) fn apply(victims: Vec<Victim>, job: &Job, again: bool) -> (u64, u64) {
    let (mut n, mut bytes) = (0u64, 0u64);
    for victim in victims {
        if again && !still_victim(&victim, job) {
            ASIDE[4].fetch_add(1, Relaxed);
            COUNTS[8].fetch_add(1, Relaxed);
            continue;
        }
        let Victim { at, raw, slots } = victim;
        let (reset, changed, held) = crate::descriptor::evict_slots(at, raw, &slots);
        COUNTS[2].fetch_add(reset, Relaxed);
        if changed {
            COUNTS[6].fetch_add(1, Relaxed);
            if reset > 0 {
                crate::descriptor::texture_made(at);
            }
            continue;
        }
        let by_index = slots.iter().any(|s| s.by_index);
        match crate::resource::evict_take(at, raw, job.idle_ms, job.frames, by_index) {
            Some(Some((b, small))) => {
                COUNTS[0].fetch_add(1, Relaxed);
                COUNTS[1].fetch_add(b, Relaxed);
                COUNTS[9].fetch_add(u64::from(small), Relaxed);
                ASIDE[3].fetch_add(u64::from(again), Relaxed);
                if by_index {
                    by_index_let_go(at, b, &held, job.protect_ms);
                }
                n += 1;
                bytes += b;
            }
            Some(None) => {
                COUNTS[7].fetch_add(1, Relaxed);
                crate::descriptor::texture_made(at);
            }
            None => {}
        }
    }
    if n > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {n} host copies let go with their slots under pressure ({} KiB)",
                bytes >> 10
            )
        });
    }
    (n, bytes)
}

/// A host copy of title texture `at` was made (`crate::resource` `hosted`,
/// under its lock): if slot eviction had let the one before go (`evicted`
/// its moment), counted as made again, and protected a while (`returned`);
/// one let go with slots picked by index counted for those too.
pub(crate) fn came_back(at: usize, evicted: &AtomicU64, returned: &AtomicU64) {
    if evicted.load(Relaxed) == 0 {
        return;
    }
    let evicted = evicted.swap(0, Relaxed);
    if evicted == 0 {
        return;
    }
    let now = crate::host::moment();
    let soon = u64::from(!crate::host::long_ago(evicted, FAST_BACK_MS, 0));
    let away = now.wrapping_sub(evicted) & 0xffff_ffff;
    COUNTS[3].fetch_add(1, Relaxed);
    COUNTS[4].fetch_add(soon, Relaxed);
    COUNTS[5].fetch_add(away, Relaxed);
    returned.store(now.max(1), Relaxed);
    if AWAY_N.load(Relaxed) == 0 {
        return;
    }
    let hold = {
        let mut map = AWAY.lock().unwrap_or_else(|e| e.into_inner());
        let hold = map.as_mut().and_then(|m| m.remove(&at));
        AWAY_N.store(map.as_ref().map_or(0, |m| m.len() as u64), Relaxed);
        hold
    };
    if let Some(hold) = hold {
        BY_INDEX[5].fetch_add(1, Relaxed);
        BY_INDEX[6].fetch_add(soon, Relaxed);
        BY_INDEX[7].fetch_add(u64::from(!crate::host::long_ago(evicted, hold, 0)), Relaxed);
        BY_INDEX[8].fetch_add(away, Relaxed);
    }
}

/// With the memory lines (about every 5 s), with `VICTORY_SLOT_EVICT=1`:
/// what slot eviction did since the line before and where its lines are.
pub(crate) fn line() {
    if settings().is_none() {
        return;
    }
    static LAST: std::sync::Mutex<[u64; 10]> = std::sync::Mutex::new([0; 10]);
    let counts = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        delta(&mut last, COUNTS.each_ref().map(|c| c.load(Relaxed)))
    };
    let state = STATE.each_ref().map(|c| c.load(Relaxed));
    let aside = ASIDE.each_ref().map(|c| c.load(Relaxed));
    let by_index = by_index().map(|b| {
        static LAST: std::sync::Mutex<[u64; 9]> = std::sync::Mutex::new([0; 9]);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let counts = delta(&mut last, BY_INDEX.each_ref().map(|c| c.load(Relaxed)));
        let [may, fresh, once, chosen] = BY_INDEX_LOOK.each_ref().map(|c| c.load(Relaxed));
        let held_now = HELD_N.load(Relaxed) + DUE_N.load(Relaxed);
        (counts, [may, fresh, once, chosen, held_now], b)
    });
    tracing::info!("{}{}", text(counts, state, aside), by_index.map_or(String::new(), by_index_text));
}

/// [`line`]'s part for [`by_index`]: [`BY_INDEX`] since the line before,
/// [`BY_INDEX_LOOK`] and the slots held now (or due, not yet taken by their
/// heap's queue).
fn by_index_text((counts, look, b): ([u64; 9], [u64; 5], ByIndex)) -> String {
    let [may, fresh, once, chosen, held_now] = look;
    let [gone, bytes, held, back, by_max, again, soon, in_hold, away] = counts;
    let away = if again == 0 { 0.0 } else { away as f64 / 10.0 / again as f64 };
    let hold = match b.hold_ms {
        Some(ms) => format!("{} s", ms / 1000),
        None => "the protect time".into(),
    };
    let most = match b.max_ms {
        0 => "no longest hold".into(),
        ms => format!("at most {} s over it", ms / 1000),
    };
    format!(
        ". By index (VICTORY_SLOT_EVICT_BY_INDEX={}, host copy not asked for in {} s at least, \
         which a pick by index never does; each texture once): {gone} host copies of textures \
         slots picked by index showed let go ({:.1} MB); {held} such slots made grey and held \
         out of the queue of textures picked by index (a hold of {hold}, then while the card \
         is over the stop line, {most}), {back} put back into it ({by_max} at the longest \
         hold), {held_now} held now; {again} of those textures made again, {soon} of them \
         within {} s and {in_hold} within their hold (asked for while grey), away {away:.1} s \
         on average. The last look: {may} textures shown by slots picked by index that may go, \
         {fresh} of them asked for too lately, {once} kept as let go so before, {chosen} \
         chosen",
        if b.any { 2 } else { 1 },
        b.idle_ms / 1000,
        bytes as f64 / 1e6,
        FAST_BACK_MS / 1000,
    )
}

/// The counts since `last` (the totals then), and `last` the totals now.
fn delta<const N: usize>(last: &mut [u64; N], totals: [u64; N]) -> [u64; N] {
    let before = std::mem::replace(last, totals);
    std::array::from_fn(|i| totals[i].wrapping_sub(before[i]))
}

/// [`line`]'s text from [`COUNTS`] since the line before, [`STATE`] and
/// [`ASIDE`].
fn text(counts: [u64; 10], state: [u64; 12], aside: [u64; 6]) -> String {
    let [gone, bytes, reset, back, soon, away, busy, used, second, small] = counts;
    let [on, counted, start, stop, line, need, idle, protected, listed, seen, dynamic, indexed] =
        state;
    // Tenths of a second, summed over the textures made again.
    let away = if back == 0 { 0.0 } else { away as f64 / 10.0 / back as f64 };
    let mb = |b: u64| b >> 20;
    format!(
        "slot eviction since the last line (VICTORY_SLOT_EVICT=1): {gone} host copies of \
         textures let go though slots showed them ({:.1} MB, {small} of them small copies), \
         {reset} slots put back to waiting; {back} let go before and made again (churn), \
         {soon} of them within {} s (let go too soon), away {away:.1} s on average; kept at \
         the last moment: {busy} a slot busy or changed, {used} used meanwhile, {second} \
         changed by their second look. The last look: {idle} idle-looking copies; skipped \
         {protected} made again within the protect time, {listed} held by a list, {seen} \
         shown by a draw's table lately, {dynamic} shown by a dynamic slot, {indexed} shown \
         by a slot shaders pick by index. Evicting: {}; counted {} MB, start above {} MB, \
         stop at {} MB, the queue's line {} MB, to let go {} MB; looks aside: {}, {:.1} ms \
         each, the longest {:.1} ms, carrying out at most {:.2} ms",
        bytes as f64 / 1e6,
        FAST_BACK_MS / 1000,
        if on != 0 { "yes" } else { "no" },
        mb(counted),
        mb(start),
        mb(stop),
        mb(line),
        mb(need),
        aside[0],
        aside[1] as f64 / 1e3 / aside[0].max(1) as f64,
        aside[2] as f64 / 1e3,
        aside[5] as f64 / 1e3,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line counts since the line before and says what eviction did and
    /// where its lines are (upstream 9f4a81a8, 0b6f6a5d, fd47ef4f).
    #[test]
    fn the_slot_eviction_line_tells_what_eviction_did() {
        let mut last = [0; 10];
        let cumulative = [3, 12_000_000, 7, 2, 1, 50, 1, 4, 5, 1];
        assert_eq!(delta(&mut last, cumulative), cumulative);
        assert_eq!(delta(&mut last, cumulative), [0; 10]);
        assert_eq!(last, cumulative);
        let mb = |v: u64| v << 20;
        let state = [1, mb(5365), mb(5271), mb(4857), mb(5272), mb(256), 40, 6, 3, 5, 2, 9];
        // 50 tenths of a second away for the two made again.
        let text = text(cumulative, state, [2, 30_000, 20_000, 1, 1, 1_500]);
        for part in [
            "3 host copies",
            "(12.0 MB, 1 of them small copies)",
            "7 slots put back",
            "2 let go before and made again",
            "1 of them within 2 s",
            "away 2.5 s",
            "1 a slot busy or changed",
            "4 used meanwhile",
            "5 changed by their second look",
            "40 idle-looking",
            "6 made again within the protect time",
            "3 held by a list",
            "5 shown by a draw's table",
            "2 shown by a dynamic slot",
            "9 shown by a slot shaders pick by index",
            "Evicting: yes",
            "counted 5365 MB, start above 5271 MB, stop at 4857 MB, the queue's line 5272 MB",
            "to let go 256 MB",
            "looks aside: 2, 15.0 ms each, the longest 20.0 ms, carrying out at most 1.50 ms",
        ] {
            assert!(text.contains(part), "{part:?} in {text:?}");
        }
        assert!(super::text([0; 10], [0; 12], [0; 6]).contains("Evicting: no"));
    }

    /// Between the lines nothing starts; over the high one eviction starts
    /// and takes the excess over the low one, a capped step at a time, until
    /// the card is under the low one.
    #[test]
    fn slot_eviction_starts_high_and_stops_low() {
        let (high, low, cap) = (850, 750, 50);
        assert_eq!(plan(false, 800, high, low, cap), (false, 0));
        assert_eq!(plan(false, 850, high, low, cap), (false, 0));
        assert_eq!(plan(false, 900, high, low, cap), (true, 50));
        assert_eq!(plan(false, 860, high, low, cap), (true, 50));
        assert_eq!(plan(true, 800, high, low, cap), (true, 50));
        assert_eq!(plan(true, 770, high, low, cap), (true, 20));
        assert_eq!(plan(true, 750, high, low, cap), (false, 0));
        assert_eq!(plan(false, 840, high, low, cap), (false, 0));
    }

    /// #3829's figures (RTX 4060 Ti 8 GB, budget 6,910 MB): the queue said
    /// "no room" at 5,365 MB against its line of 5,272 MB while eviction,
    /// without what is kept for card copies and render targets (744 MB),
    /// saw 4,621 MB and never started. Counted as the queue counts it, it
    /// starts (upstream, another project).
    #[test]
    fn slot_eviction_starts_where_the_queue_says_no_room() {
        let mb = |v: u64| v << 20;
        let (budget, used, free, kept) = (mb(6910), mb(5494), mb(873), mb(115 + 629));
        let line = mb(5272);
        let settings = (85, 75, mb(256));
        let queue = used - free + kept;
        assert_eq!(queue, mb(5365));
        assert!(queue >= line, "the queue says no room");
        let (on, _) = plan_for_queue(false, budget, used - free, settings, line, false);
        assert!(!on, "without what is kept, eviction stays off");
        let (on, need) = plan_for_queue(false, budget, queue, settings, line, true);
        assert!(on, "counted as the queue counts it, eviction starts");
        assert_eq!(need, mb(256), "capped at a pass's bytes");
    }

    /// With the queue's byte line: off a byte under it, on at it (the queue
    /// refuses at equality), and down to 6 % of the budget under the start
    /// (upstream, another project). A 50 % line is under the percentage
    /// plan's 50 % floor once something is taken off it.
    #[test]
    fn slot_eviction_can_open_room_at_the_exact_byte_line() {
        let mb = |n: u64| n << 20;
        let budget = mb(6910);
        let line = budget / 100 * 50 - mb(256);
        let settings = (85, 75, mb(256));
        assert_eq!(plan_for_queue(false, budget, line, settings, line, false), (false, 0));
        assert_eq!(plan_for_queue(false, budget, line - 1, settings, line, true), (false, 0));
        assert_eq!(plan_for_queue(false, budget, line, settings, line, true), (true, mb(256)));
        let stop = line - 1 - budget / 100 * 6;
        let on = plan_for_queue(true, budget, stop + mb(32), settings, line, true);
        assert_eq!(on, (true, mb(32)));
        assert_eq!(plan_for_queue(true, budget, stop, settings, line, true), (false, 0));
    }

    /// Under `VICTORY_TEXTURE_BUDGET_MB` (3,000 MB on a 16 GB card): the
    /// queue refuses once the textures' own bytes reach the limit, with the
    /// card at 60 % of its budget. Weighed as the queue weighs them
    /// (`crate::resource::evict_counted`: the limit for the budget and the
    /// line, the textures' bytes counted), eviction starts at 85 % of the
    /// limit and stops at 75 %; by the card's use it never started.
    #[test]
    fn slot_eviction_starts_under_a_texture_budget_limit() {
        let mb = |v: u64| v << 20;
        let (budget, used, limit) = (mb(16_000), mb(9_600), mb(3_000));
        let settings = (85, 75, mb(256));
        let by_use = plan_for_queue(false, budget, used, settings, budget / 100 * 90, false);
        assert_eq!(by_use, (false, 0), "by the card's use, eviction stays off");
        let (on, need) = plan_for_queue(false, limit, limit, settings, limit, true);
        assert!(on, "by the textures' bytes against the limit, it starts");
        assert_eq!(need, mb(256), "capped at a pass's bytes");
        assert_eq!(lines(limit, (85, 75), limit, true), (limit / 100 * 85, limit / 100 * 75));
        let stop = limit / 100 * 75;
        assert_eq!(plan_for_queue(true, limit, stop, settings, limit, true), (false, 0));
    }

    /// At the default 90 % line the start is 85 % (under the line) and the
    /// stop 75 %; with the line at 80 % the start is a byte under it and the
    /// stop 6 % under that.
    #[test]
    fn the_lines_stay_under_the_queues_line() {
        let budget = 10_000u64 << 20;
        let percent = budget / 100;
        let line = percent * 90;
        assert_eq!(lines(budget, (85, 75), line, true), (percent * 85, percent * 75));
        let line = percent * 80;
        assert_eq!(lines(budget, (85, 75), line, true), (line - 1, line - 1 - percent * 6));
        // By percentages: the start at the line's, the stop 6 under it.
        assert_eq!(lines(budget, (85, 75), line, false), (percent * 80, percent * 74));
    }

    #[test]
    fn empty_passes_back_off() {
        assert_eq!(backoff_ms(0, false), 15_000);
        assert_eq!(backoff_ms(0, true), 15_000);
        assert_eq!(backoff_ms(10, true), 2_000);
        assert_eq!(backoff_ms(10, false), 5_000);
    }

    #[test]
    fn the_frame_ring_says_the_frame_at_a_time_back() {
        let ring: std::collections::VecDeque<(u64, u64)> =
            [(100, 1_000), (114, 2_000), (130, 3_000)].into();
        assert_eq!(frame_at(&ring, 2_500), Some(114));
        assert_eq!(frame_at(&ring, 3_000), Some(130));
        assert_eq!(frame_at(&ring, 999), None, "the ring does not reach back that far");
    }

    /// The oldest copies go first, until their bytes cover the need; the
    /// answer is sorted by address.
    #[test]
    fn the_oldest_copies_covering_the_need_go() {
        let copies = vec![(0x300, 30, 10), (0x100, 10, 10), (0x200, 20, 10), (0x400, 40, 10)];
        assert_eq!(oldest_covering(copies.clone(), 15), vec![0x100, 0x200]);
        assert_eq!(oldest_covering(copies.clone(), 10), vec![0x100]);
        assert_eq!(oldest_covering(copies.clone(), 0), Vec::<usize>::new());
        assert_eq!(oldest_covering(copies, 1000), vec![0x100, 0x200, 0x300, 0x400]);
    }

    /// The look walks the table a part at a time: every entry once, in
    /// order, whatever the part's size, and an empty table in one part.
    #[test]
    fn the_table_is_walked_in_parts_every_entry_once() {
        let all: std::collections::BTreeSet<usize> =
            (0..10_000).map(|i| 0x1000 + i * 0x40).collect();
        for most in [1, 7, 4096, 10_000, 20_000] {
            let (mut seen, mut from, mut parts) = (Vec::new(), 0usize, 0);
            loop {
                let (part, next) = table_part(&all, from, most);
                assert!(part.len() <= most);
                seen.extend(part);
                parts += 1;
                match next {
                    Some(next) => from = next,
                    None => break,
                }
            }
            assert_eq!(seen, all.iter().copied().collect::<Vec<_>>(), "parts of {most}");
            assert!(parts <= all.len() / most + 1);
        }
        let (part, next) = table_part(&std::collections::BTreeSet::new(), 0, 16);
        assert!(part.is_empty() && next.is_none());
        let top: std::collections::BTreeSet<usize> = [usize::MAX].into();
        assert_eq!(table_part(&top, 0, 1), (vec![usize::MAX], None));
    }

    /// A choice made aside is carried out only for textures still in the
    /// table: one freed since is kept (counted), never read (upstream
    /// 5a1c053f).
    #[test]
    fn a_texture_freed_since_the_look_aside_is_left_alone() {
        let job = Job {
            need: 1 << 20,
            idle_ms: 5000,
            frames: 4,
            frame: 100,
            cutoff: 50,
            protect_ms: PROTECT_MS,
            over: false,
        };
        let kept = ASIDE[4].load(Relaxed);
        // (An address no resource has: it must not be read.)
        let slot = crate::descriptor::EvictionSlot {
            heap: 0x30,
            heap_id: 1,
            index: 1,
            key: 1,
            by_index: false,
        };
        let victim = Victim { at: 0x10, raw: 0x20, slots: vec![slot] };
        assert_eq!(apply(vec![victim], &job, true), (0, 0));
        assert!(ASIDE[4].load(Relaxed) > kept);
    }

    fn slot(index: u32) -> crate::descriptor::EvictionSlot {
        crate::descriptor::EvictionSlot { heap: 0x30, heap_id: 7, index, key: 9, by_index: false }
    }

    /// One slot as `HostHeap::slots_showing` reports it and the by-index
    /// rule judges it: (raw, index, a draw makes it again, a table showed
    /// it lately, picked by index, may go by index).
    fn found(
        (raw, index, ok, lately, by_index, by_index_ok): (usize, u32, bool, bool, bool, bool),
    ) -> crate::descriptor::Found {
        crate::descriptor::Found { raw, slot: slot(index), ok, lately, by_index, by_index_ok }
    }

    /// `VICTORY_SLOT_EVICT_BY_INDEX`'s choice of slots: off (no slot may go
    /// by index), a slot picked by index blocks its texture as before. On, a
    /// texture whose only blockers are slots picked by index that may go is
    /// taken, those slots marked; still never one a dynamic slot shows, one
    /// a draw's table showed lately, or one a slot the rule leaves shows.
    #[test]
    fn slots_picked_by_index_may_go_only_by_their_rule() {
        let a = |id: u32| (0xa0, id, true, false, false, false);
        let off = [a(0), (0xa0, 1, false, false, true, false), (0xb0, 2, true, false, false, false)];
        let (slots, showing) = crate::descriptor::sort_found(off.map(found));
        assert!(!slots.contains_key(&0xa0), "off: a slot picked by index blocks");
        assert_eq!(slots[&0xb0], vec![slot(2)]);
        assert_eq!((showing.indexed, showing.taken, showing.dynamic), (1, 0, 0));
        let on = [
            // Read by a draw's table and picked by index: taken, marked.
            a(0),
            (0xa0, 1, false, false, true, true),
            // Picked by index alone: taken.
            (0xc0, 3, false, false, true, true),
            // And a dynamic slot: kept.
            (0xd0, 4, false, false, true, true),
            (0xd0, 5, false, false, false, false),
            // Shown by a draw's table lately: kept.
            (0xe0, 6, false, true, true, true),
            // A slot the rule leaves (never in a table, `=1`): kept.
            (0xf0, 7, false, false, true, true),
            (0xf0, 8, false, false, true, false),
        ];
        let (slots, showing) = crate::descriptor::sort_found(on.map(found));
        let marked = crate::descriptor::EvictionSlot { by_index: true, ..slot(1) };
        assert_eq!(slots[&0xa0], vec![slot(0), marked]);
        assert_eq!(slots[&0xc0], vec![crate::descriptor::EvictionSlot { by_index: true, ..slot(3) }]);
        for kept in [0xd0, 0xe0, 0xf0] {
            assert!(!slots.contains_key(&kept), "{kept:#x} kept");
        }
        assert_eq!(slots.len(), 2);
        assert_eq!((showing.taken, showing.dynamic, showing.indexed, showing.seen), (2, 1, 1, 1));
    }

    /// A texture a slot picked by index shows goes only once unused for the
    /// longer idle time; one only a draw's table showed, by the job's alone.
    #[test]
    fn a_texture_picked_by_index_must_be_idle_longer() {
        let tabled = [slot(0)];
        let by_index = [slot(0), crate::descriptor::EvictionSlot { by_index: true, ..slot(1) }];
        // Used 4 s ago (40 tenths), 15 s asked.
        assert!(idle_for_by_index(&tabled, 1_000, 1_040, 15_000));
        assert!(!idle_for_by_index(&by_index, 1_000, 1_040, 15_000));
        assert!(!idle_for_by_index(&by_index, 1_000, 1_149, 15_000));
        assert!(idle_for_by_index(&by_index, 1_000, 1_150, 15_000));
        assert!(!idle_for_by_index(&by_index, 2_000, 1_000, 15_000), "a later use is no idle time");
    }

    fn hold(since: u64, at: usize, bytes: u64) -> Hold {
        Hold { since, hold: 10_000, at, bytes }
    }

    /// A held slot goes back into the queue only after its hold and with the
    /// card at or under the stop line; over it, only after the longest hold
    /// (none with 0). Every heap's holds are looked at together; one that
    /// went is gone.
    #[test]
    fn a_slot_picked_by_index_is_held_before_it_comes_back() {
        let mut held: Held = [
            ((7, 3), hold(1_000, 0xa0, 1)),
            ((7, 1), hold(5_000, 0xb0, 1)),
            ((8, 3), hold(1_000, 0xc0, 1)),
        ]
        .into_iter()
        .collect();
        assert_eq!(first_open(&held), 11_000);
        let back = |held: &mut Held, now, below, max| {
            let out = release(held, now, below, max, u64::MAX, 0);
            (out.back, out.by_max)
        };
        // Within the hold: nothing, under the line or over it.
        assert_eq!(back(&mut held, 10_999, true, 120_000), (vec![], 0));
        assert_eq!(back(&mut held, 10_999, false, 0), (vec![], 0));
        // The hold over, the card over the stop line: held, and said so.
        assert_eq!(back(&mut held, 60_000, false, 120_000), (vec![], 0));
        assert!(release(&mut held, 60_000, false, 120_000, u64::MAX, 0).waiting);
        assert_eq!(back(&mut held, 500_000, false, 0), (vec![], 0), "no longest hold");
        // Under the line: back, those whose hold is over, every heap's.
        assert_eq!(back(&mut held, 14_000, true, 120_000), (vec![(7, 3), (8, 3)], 0));
        assert_eq!(held.len(), 1);
        // Over the line, past the longest hold: back, counted so.
        assert_eq!(back(&mut held, 125_000, false, 120_000), (vec![(7, 1)], 1));
        assert_eq!(back(&mut held, 125_000, true, 120_000), (vec![], 0), "gone");
        // The longest hold is never under the hold itself.
        let mut long: Held =
            [((7, 2), Hold { hold: 200_000, ..hold(0, 0xa0, 1) })].into_iter().collect();
        assert_eq!(back(&mut long, 150_000, false, 120_000), (vec![], 0));
        assert_eq!(back(&mut long, 200_000, false, 120_000), (vec![(7, 2)], 1));
        assert_eq!(first_open(&long), u64::MAX);
    }

    /// Under the stop line the holds that are over go back as far as the
    /// room covers, the longest held first, a texture's bytes once for all
    /// its slots; the first even if bigger than the room while nothing was
    /// handed back; the rest wait (said so). Past the longest hold, whatever
    /// the room.
    #[test]
    fn held_slots_go_back_as_far_as_the_room_covers() {
        let mut held: Held = [
            ((7, 1), hold(1_000, 0xa0, 40)),
            ((7, 2), hold(1_000, 0xa0, 40)),
            ((8, 1), hold(2_000, 0xb0, 50)),
            ((7, 3), hold(3_000, 0xc0, 30)),
        ]
        .into_iter()
        .collect();
        // Room 100: 0xa0 (40, two slots) and 0xb0 (50); 0xc0 would make 120.
        let out = release(&mut held, 20_000, true, 120_000, 100, 0);
        assert_eq!(out.back, vec![(7, 1), (7, 2), (8, 1)]);
        assert_eq!((out.bytes, out.by_max, out.waiting), (90, 0, true));
        // 90 handed already in this time: 0xc0 waits.
        let out = release(&mut held, 20_000, true, 120_000, 100, 90);
        assert_eq!((out.back.len(), out.waiting), (0, true));
        // Nothing handed yet: the first goes though bigger than the room.
        let out = release(&mut held, 20_000, true, 120_000, 10, 0);
        assert_eq!((out.back, out.bytes, out.waiting), (vec![(7, 3)], 30, false));
        // Past the longest hold over the line: whatever the room.
        let mut held: Held =
            [((7, 1), hold(0, 0xa0, 40)), ((7, 2), hold(0, 0xb0, 40))].into_iter().collect();
        let out = release(&mut held, 130_000, false, 120_000, 0, 500);
        assert_eq!((out.back.len(), out.by_max, out.bytes), (2, 2, 80));
    }

    /// The line's part for slots picked by index.
    #[test]
    fn the_by_index_line_tells_what_eviction_did() {
        let b = ByIndex { any: false, idle_ms: 15_000, hold_ms: None, max_ms: 120_000 };
        let counts = [4, 8_000_000, 6, 5, 1, 3, 1, 2, 90];
        let text = by_index_text((counts, [40, 7, 3, 2, 2], b));
        for part in [
            "VICTORY_SLOT_EVICT_BY_INDEX=1, host copy not asked for in 15 s at least",
            "each texture once",
            "4 host copies",
            "(8.0 MB)",
            "6 such slots made grey",
            "a hold of the protect time",
            "at most 120 s over it",
            "5 put back into it (1 at the longest hold), 2 held now",
            "3 of those textures made again, 1 of them within 2 s and 2 within their hold",
            "(asked for while grey)",
            "away 3.0 s",
            "40 textures shown by slots picked by index that may go, 7 of them asked for too \
             lately, 3 kept as let go so before, 2 chosen",
        ] {
            assert!(text.contains(part), "{part:?} in {text:?}");
        }
        let b = ByIndex { any: true, hold_ms: Some(30_000), max_ms: 0, ..b };
        let text = by_index_text(([0; 9], [0; 5], b));
        assert!(text.contains("=2") && text.contains("a hold of 30 s") && text.contains("no longest hold"));
        assert!(text.contains("away 0.0 s"));
    }
}
