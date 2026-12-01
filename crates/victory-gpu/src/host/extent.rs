//! Learned write extents of heap-wide declared writes
//! (`VICTORY_WRITE_EXTENT=observe|1`, off by default; [`mode`]).
//!
//! The title's raw view of its whole 174 MB heap, through which eleven
//! skinning dispatches a frame write at places they read out of job records,
//! is declared written as a whole: every CPU read of that heap while one of
//! those flights is in the air waits for it (or, with the fill gate, is
//! gated behind it), and so does the title's ring of constants in the same
//! heap, which those passes do not write. A third of the fill waits were
//! behind such declarations and on pages no shader wrote in 600 frames (the
//! fill gate's B0 run).
//!
//! The landing knows what changed: the card's compare flags the 64 KiB
//! pieces of each declared range in the card's memory that differ after the
//! submission ([`landed`], next to `CardPlan::picked_found`). From those, per
//! declared range of 16 MiB or more (a key: the copy, the range), the span
//! of what was written over the last 300 to 600 frames is kept. With `1`,
//! a flight's declared range of a key seen landed 30 times or more is taken
//! as that span, widened by a piece each side, where the line's hazard
//! ranges are built (`Line::written`, which CPU reads are checked against,
//! [`narrow`]) and where submissions are joined (`joinable`). Nothing else
//! changes: the copies' pending ranges (what refreshes leave alone), the
//! compare and copy-back ranges (how shaders' writes reach title memory at
//! all) and the ranges memory-value waits and steps on the card look at stay
//! as declared, so a wrong span costs stale bytes read on the CPU, never
//! lost shader writes.
//!
//! A key is narrowed only for a flight whose landing checks it: its card
//! plan compares that range as declared (not when the compare's room is
//! full, the range was left out of it or joined with another, or the flight
//! has no plan); else it is withheld, counted. Where a part is joined to the
//! submission ahead (`joinable`) that plan is not made yet: a key is
//! narrowed there only if the last flight that declared it had its landing
//! check it, and the reads of a part only narrowing let through are kept as
//! spared ones (below), counted. The keys such a join narrowed go with the
//! joined flight: if its own plan does not compare one, a miss there could
//! never be found, so the key is taken whole from then on (with E1: E1 is
//! turned off), counted ("join narrowed, landing did not check").
//!
//! A wrong span: at a flight's landing a flagged piece of a key that lies
//! outside the hazard ranges used for that flight. The key is then taken
//! whole from there on ("wild"), counted and said once, and every flight
//! still in the air that was narrowed before is taken as declared too
//! ([`stale`], [`epoch`]). A miss is found only at the landing: CPU reads
//! that narrowing let through while that flight was in the air may have read
//! old bytes. Those reads are kept ([`spared`]) and a miss on one of them is
//! counted as a stale read, the measure to judge `1` by. With `observe` the
//! spans are learned and checked the same way, nothing is narrowed, and the
//! line tells how many waits narrowing would have spared (and of those, how
//! many the fill gate took anyway and how many waited, for how long) and how
//! many reads would have been stale.
//!
//! Why that is the console's model: the console reads constants when the
//! card runs, and the title orders its reuse with its own fences
//! (notes\04-d3d12x-api-toolchain.md, P8; notes\02-memory.md, PRIORITY P3).
//! "May write the whole heap" is our CPU read's own hazard, not a console
//! one; the span is what the shaders were seen to write.
//!
//! `VICTORY_PROTECT_EXTENT=1` (off by default; [`protect_on`]), engine-hooks
//! E1, the same place by another rule: memory whose console protection gives
//! the GPU no write right (`0x8404` GPU execute-read, the constant ring's
//! part of the 32-bit block; `0x1004`/`0x1404` GPU read-only, never `0x801`:
//! `crate::engine_census::no_write_protect`) is taken off shader views'
//! declared writes where the hazard ranges are built and where submissions
//! are joined, with the same filter: only a range its flight's landing
//! compares as declared (at a join: the last flight's that declared it
//! did), never a range a title buffer copy done on the card declares (its
//! destination stays exact). Compare and copy-back ranges stay as declared,
//! so a piece flagged there is still found: any piece a landing's compare
//! flags in that memory turns E1 off for the run (warned once, counted,
//! flights in the air taken as declared through [`epoch`]), but a piece that
//! a title buffer copy done on the card in that flight wrote into: the copy
//! is the write the compare sees there (counted apart; a shader write in the
//! same 64 KiB piece cannot be told from it). It works with or
//! without `VICTORY_WRITE_EXTENT` (it sets this file's [`mode`] to `1`;
//! learned spans are used only with `VICTORY_WRITE_EXTENT=1`).

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{CardPlan, Declared, HostList, Step, torn};

/// What `VICTORY_WRITE_EXTENT` asks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    /// Learn and check, count what narrowing would spare; narrow nothing.
    Observe,
    /// Narrow the hazard ranges.
    On,
}

/// How the hazard ranges are built: what `VICTORY_WRITE_EXTENT` asks
/// (`observe`, `1`, or off), but `1` with `VICTORY_PROTECT_EXTENT=1`.
pub(super) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| effective(spans_mode(), protect_on()))
}

/// What `VICTORY_WRITE_EXTENT` asks of the learned spans.
fn spans_mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse(std::env::var("VICTORY_WRITE_EXTENT").ok().as_deref()))
}

/// [`mode`] of the learned spans' mode and `VICTORY_PROTECT_EXTENT`.
fn effective(spans: Mode, protect: bool) -> Mode {
    if protect { Mode::On } else { spans }
}

/// `VICTORY_PROTECT_EXTENT=1` (engine-hooks E1; off by default): memory
/// with no GPU write right is taken off shader views' declared writes (see
/// the file).
pub(crate) fn protect_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PROTECT_EXTENT").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_PROTECT_EXTENT=1: memory whose console protection gives the GPU no write right (0x8404, 0x1004, \
                 0x1404) is taken off shader views' declared writes where their landing checks them"
            );
        }
        on
    })
}

/// A landing's compare flagged a piece of memory with no GPU write right:
/// E1 is off for the run.
static PROTECT_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether E1 takes memory off now: switched on, not turned off.
fn protect_active() -> bool {
    protect_on() && !PROTECT_OFF.load(Ordering::SeqCst)
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("observe") => Mode::Observe,
        Some("1") => Mode::On,
        _ => Mode::Off,
    }
}

/// A declared range this wide or wider is learned.
pub(super) const WIDE: usize = 16 << 20;

/// A learned span is widened by this much each side when used.
const MARGIN: usize = 64 << 10;

/// Landings a key is seen in before its span is used.
const SEEN: u64 = 30;

/// Frames a generation of a key's span lasts: the span used is the
/// current generation's and the last one's, so 300 to 600 frames.
const HALF: u64 = 300;

/// A declared range of a copy in the card's memory: the copy's number, the
/// range (title addresses).
pub(super) type Key = (u64, usize, usize);

/// What is known of a key.
#[derive(Clone, Copy, Debug)]
struct Learned {
    /// The span written this generation and the last one (`lo >= hi`:
    /// nothing).
    now: (usize, usize),
    before: (usize, usize),
    /// The frame this generation began at.
    since: u64,
    /// Landings seen.
    seen: u64,
    /// A flagged piece lay outside what was used: whole from then on.
    wild: bool,
    /// The last flight that declared it had its landing check it
    /// ([`narrow`]): what `joinable` asks before it narrows the key, whose
    /// joined flight's plan is not made yet ([`narrowed_declared`]).
    checked: bool,
}

const NOTHING: (usize, usize) = (usize::MAX, 0);

fn union(a: (usize, usize), b: (usize, usize)) -> (usize, usize) {
    (a.0.min(b.0), a.1.max(b.1))
}

impl Learned {
    fn new(frame: u64) -> Learned {
        Learned {
            now: NOTHING,
            before: NOTHING,
            since: frame,
            seen: 0,
            wild: false,
            checked: false,
        }
    }

    /// A new generation, if this one is old at `frame`.
    fn roll(&mut self, frame: u64) {
        if frame >= self.since + HALF {
            // Nothing landed for a whole generation: forgotten too.
            self.before = if frame >= self.since + 2 * HALF {
                NOTHING
            } else {
                self.now
            };
            self.now = NOTHING;
            self.since = frame;
        }
    }

    /// The span to take a declared range `(from, to)` of this key as, if it
    /// is to be narrowed: seen often enough, not wild, something learned.
    fn narrowed(&self, (from, to): (usize, usize)) -> Option<(usize, usize)> {
        if self.wild || self.seen < SEEN {
            return None;
        }
        let (lo, hi) = union(self.now, self.before);
        if lo >= hi {
            return None;
        }
        let narrowed = (
            from.max(lo.saturating_sub(MARGIN)),
            to.min(hi.saturating_add(MARGIN)),
        );
        (narrowed.0 < narrowed.1).then_some(narrowed)
    }
}

/// The keys learned.
static KEYS: Mutex<Option<HashMap<Key, Learned>>> = Mutex::new(None);

/// What was used for a flight's declared writes ([`narrow`]): the keys
/// narrowed and the span each was taken as; the flight's hazard ranges (all
/// its declared writes as used, in order and joined), which every piece of a
/// narrowed key that its landing finds written must lie in; and its number
/// among the flights narrowed ([`FLIGHTS`]), for the reads spared while it
/// was in the air ([`spared`]).
///
/// Also the destinations of its title buffer copies done on the card (in
/// order, joined): a flagged piece there was written by the copy
/// ([`protect_landed`]).
#[derive(Default)]
pub(super) struct Used {
    keys: Vec<(Key, (usize, usize))>,
    hazard: Vec<(usize, usize)>,
    seq: u64,
    copied: Vec<(usize, usize)>,
}

impl Used {
    /// What a flight's landing needs with nothing narrowed (the switches
    /// off, the engine census on): its title buffer copies done on the card
    /// (`copies`, the ranges they declared).
    pub(super) fn copies_only(copies: &[Key]) -> Used {
        Used {
            copied: copied_of(copies),
            ..Used::default()
        }
    }
}

/// The ranges of `copies`, in order and joined.
fn copied_of(copies: &[Key]) -> Vec<(usize, usize)> {
    let mut copied = Vec::new();
    super::join_ranges(&mut copied, copies.iter().map(|&(_, from, to)| (from, to)));
    copied
}

/// What a join narrowed that let the joined part through
/// ([`narrowed_declared`], `joinable`), kept with the joined flight for its
/// plan ([`narrow`]): the keys taken as learned spans, the keys E1 took
/// memory off, and the part's CPU reads in what the part ahead may write as
/// declared.
#[derive(Default, Debug)]
pub(crate) struct JoinNarrowed {
    spans: Vec<Key>,
    protected: Vec<Key>,
    reads: Vec<(usize, usize)>,
}

impl JoinNarrowed {
    /// Whether anything was narrowed.
    pub(super) fn any(&self) -> bool {
        !self.spans.is_empty() || !self.protected.is_empty()
    }

    /// The part's reads that only narrowing let through ([`join_spared`]).
    pub(super) fn with_reads(mut self, reads: Vec<(usize, usize)>) -> JoinNarrowed {
        self.reads = reads;
        self
    }

    /// `more` too (several parts joined to one flight).
    pub(super) fn add(&mut self, more: JoinNarrowed) {
        self.spans.extend(more.spans);
        self.protected.extend(more.protected);
        self.reads.extend(more.reads);
    }
}

/// Flights narrowed so far (or would be, with `observe`): a read recorded
/// at `n` happened after the flights numbered below `n` were sent.
static FLIGHTS: AtomicU64 = AtomicU64::new(0);

/// Bumped (under the keys' lock) each time a key goes wild: a flight
/// narrowed at an earlier value may hold the wrong span ([`stale`]).
static EPOCH: AtomicU64 = AtomicU64::new(0);

/// How many keys have gone wild (and E1 turned off, and memory left the
/// set with no GPU write right, `crate::engine_census::generation`): a
/// flight narrowed at an earlier value is [`stale`].
pub(super) fn epoch() -> u64 {
    // Memory leaving the set matters only to what E1 narrowed.
    EPOCH.load(Ordering::SeqCst)
        + if protect_on() {
            crate::engine_census::generation()
        } else {
            0
        }
}

/// Whether a flight narrowed at `at` ([`epoch`] then) was narrowed before a
/// key went wild: its hazard ranges are then taken as declared until it
/// lands (cheaper than knowing which keys it narrowed; misses are rare).
pub(super) fn stale(at: u64) -> bool {
    at < epoch()
}

/// CPU reads (the reads' number in [`FLIGHTS`], from, to) of submissions
/// narrowing spared (would spare, with `observe`), the newest at the back:
/// those with a number above a landing flight's were made while it was in
/// the air ([`landed`]). At most [`MOST_SPARED`].
static SPARED_READS: Mutex<std::collections::VecDeque<(u64, usize, usize)>> =
    Mutex::new(std::collections::VecDeque::new());
const MOST_SPARED: usize = 4096;
/// Reads kept of one submission at most.
const MOST_SPARED_ONE: usize = 256;

/// Since the last frame line: keys' landings seen, flagged pieces outside
/// what was used (misses), flights with a key narrowed, bytes declared over
/// narrowed keys and bytes taken instead; submissions found blocked (by
/// what flights may write, as used), of those that the other set would not
/// have blocked (observe: narrowing would spare them; on: narrowing spared
/// them, counted among submissions not blocked).
///
/// Then: ranges a learned span was withheld from because the flight's
/// landing would not check them ([`narrow`]); missed pieces a spared read
/// lay on (stale reads; observe: would have been); landings not learned,
/// the keys' table full; of the spared (observe), those the fill gate took
/// anyway, those that waited and their microseconds; flights in the air
/// taken as declared at a rebuild of the line, after a miss ([`stale`]);
/// parts of submissions joined to the one ahead that narrowing let through
/// ([`join_spared`]); keys a join narrowed that the joined flight's landing
/// did not check (taken whole, or E1 off, from then on).
static STATS: [AtomicU64; ALL] = [const { AtomicU64::new(0) }; ALL];
const SEEN_N: usize = 0;
const MISSES: usize = 1;
const NARROWED: usize = 2;
const DECLARED_BYTES: usize = 3;
const USED_BYTES: usize = 4;
const BLOCKED: usize = 5;
const SPARED: usize = 6;
const WITHHELD: usize = 7;
const STALE_READS: usize = 8;
const NOT_LEARNED: usize = 9;
const SPARED_GATED: usize = 10;
const SPARED_WAITED: usize = 11;
const SPARED_WAITED_US: usize = 12;
const FELL_BACK: usize = 13;
const JOIN_SPARED: usize = 14;
// E1 ([`protect_on`]): flights with memory taken off, the bytes taken off,
// joined parts with memory taken off, ranges over that memory left as
// declared (a copy's destination, or not checked by their landing), pieces
// a landing's compare flagged in that memory outside the flight's title
// buffer copies done on the card, and of those on a CPU read made while the
// flight was in the air; pieces flagged there that such a copy wrote into.
const PROTECTED: usize = 15;
const PROTECT_BYTES: usize = 16;
const PROTECT_JOINS: usize = 17;
const PROTECT_LEFT: usize = 18;
const PROTECT_FLAGS: usize = 19;
const PROTECT_STALE: usize = 20;
const JOIN_UNCHECKED: usize = 21;
const PROTECT_FLAGS_COPY: usize = 22;
const ALL: usize = 23;
/// Run totals of [`PROTECT_FLAGS`] and [`PROTECT_FLAGS_COPY`] (never reset:
/// one in a window rounds to 0.00 per frame).
static PROTECT_RUN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Of declared ranges over memory with no GPU write right: whether the last
/// flight that declared each had its landing check it, kept for joins
/// ([`narrowed_declared`]), as [`Learned::checked`] for learned keys.
static PROTECT_CHECKED: Mutex<Option<HashMap<Key, bool>>> = Mutex::new(None);

fn add(what: usize, n: u64) {
    if n > 0 {
        STATS[what].fetch_add(n, Ordering::Relaxed);
    }
}

/// A flight's declared writes `back` as the line's hazard ranges take them
/// (not in order, not joined): each range of a learned key taken as its
/// span ([`Learned::narrowed`]) if `card`, the flight's card plan, compares
/// that range as declared, so that its landing checks the span ([`landed`]);
/// the others as declared (a span withheld is counted). With E1
/// ([`protect_on`]) a range so checked and not among `copies` (the declared
/// ranges of title buffer copies done on the card) is taken without memory
/// with no GPU write right. Also [`epoch`] now, and what was used ([`Used`]),
/// for its landing. With the switch off (not called then), nothing learned,
/// or no plan, the ranges as declared.
///
/// `joined`: what joins to this flight narrowed ([`JoinNarrowed`]). A key
/// of it that this plan does not compare is taken whole from now on (E1's:
/// E1 is turned off) before this flight's ranges are built, and the epoch
/// moves (flights in the air narrowed before are taken as declared),
/// counted; the part's reads are kept as made while this flight is in the
/// air.
pub(super) fn narrow(
    back: &[Declared],
    card: Option<&CardPlan>,
    copies: &[Key],
    joined: JoinNarrowed,
) -> (Vec<(usize, usize)>, u64, Used) {
    let mut ranges = Vec::new();
    let mut used = Used {
        seq: FLIGHTS.fetch_add(1, Ordering::Relaxed),
        copied: copied_of(copies),
        ..Used::default()
    };
    // What its landing checks: the plan's compared ranges, as their keys
    // (learned spans are of 16 MiB or more: `taken_as`).
    let checked: HashSet<Key> = card
        .map(|card| {
            card.ranges
                .iter()
                .filter(|r| r.compared && !r.picked)
                .map(|r| (r.shadow.id(), r.declared.0, r.declared.1))
                .collect()
        })
        .unwrap_or_default();
    let copies: HashSet<Key> = copies.iter().copied().collect();
    let spans = spans_mode() == Mode::On;
    // Before the keys' lock: the lock order is SPARED_READS then KEYS, as
    // in `landed`, so the spared reads are never taken under KEYS.
    if !joined.reads.is_empty() {
        keep(&joined.reads, used.seq + 1);
    }
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    // Before the epoch is taken: a key made whole here moves it.
    join_checked(keys.as_mut(), &joined, &checked);
    // Under the keys' lock: a key goes wild under it.
    let epoch = epoch();
    // After the epoch: E1 is turned off before the epoch moves for it.
    let protect = protect_active();
    let mut taken_off = 0usize;
    let mut protect_checked = Vec::new();
    for (shadow, declared) in back {
        for &(from, to) in declared {
            let key = (shadow.id(), from, to);
            let is_checked = checked.contains(&key);
            let (narrowed, withheld) = if spans {
                taken_as(keys.as_ref(), key, shadow.carded(), &checked)
            } else {
                (None, false)
            };
            if let Some(keys) = keys.as_mut() {
                note_checked(keys, key, is_checked);
            }
            if withheld {
                add(WITHHELD, 1);
            }
            let (lo, hi) = match narrowed {
                Some(span) => {
                    add(DECLARED_BYTES, (to - from) as u64);
                    add(USED_BYTES, (span.1 - span.0) as u64);
                    used.keys.push((key, span));
                    span
                }
                None => (from, to),
            };
            if protect && crate::engine_census::touches_no_write(from, to) {
                protect_checked.push((key, is_checked));
                let before = ranges.len();
                if !is_checked || copies.contains(&key) {
                    add(PROTECT_LEFT, 1);
                } else if crate::engine_census::without_no_write(lo, hi, &mut ranges) {
                    let kept: usize = ranges[before..].iter().map(|r| r.1 - r.0).sum();
                    taken_off += (hi - lo) - kept;
                    continue;
                }
            }
            ranges.push((lo, hi));
        }
    }
    drop(keys);
    if !used.keys.is_empty() {
        add(NARROWED, 1);
    }
    if taken_off > 0 {
        add(PROTECTED, 1);
        add(PROTECT_BYTES, taken_off as u64);
    }
    if !protect_checked.is_empty() {
        let mut noted = PROTECT_CHECKED.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.get_or_insert_with(HashMap::new);
        if noted.len() >= 4 * MOST_KEYS {
            noted.clear();
        }
        noted.extend(protect_checked);
    }
    let mut hazard = Vec::new();
    super::join_ranges(&mut hazard, ranges.iter().copied());
    used.hazard = hazard;
    (ranges, epoch, used)
}

/// What a declared range `key` of a copy (in the card's memory if `carded`)
/// is taken as, of the keys learned `keys`, when its landing checks the keys
/// `checked`: the span, if narrowed; and whether a span was withheld (learned
/// and usable, but its landing would not check it).
fn taken_as(
    keys: Option<&HashMap<Key, Learned>>,
    key: Key,
    carded: bool,
    checked: &HashSet<Key>,
) -> (Option<(usize, usize)>, bool) {
    let (_, from, to) = key;
    let learned = (to - from >= WIDE && carded)
        .then(|| keys?.get(&key)?.narrowed((from, to)))
        .flatten();
    let narrowed = learned.filter(|_| checked.contains(&key));
    (narrowed, learned.is_some() && narrowed.is_none())
}

/// The keys joins to a flight narrowed (`joined`) that its plan does not
/// compare (`checked`): a learned one is taken whole, E1's turns E1 off; the
/// epoch moves; counted, and said once. Whether any was not compared.
fn join_checked(
    keys: Option<&mut HashMap<Key, Learned>>,
    joined: &JoinNarrowed,
    checked: &HashSet<Key>,
) -> bool {
    let spans: Vec<Key> = joined
        .spans
        .iter()
        .filter(|k| !checked.contains(*k))
        .copied()
        .collect();
    let protected = joined
        .protected
        .iter()
        .filter(|k| !checked.contains(*k))
        .count();
    if spans.is_empty() && protected == 0 {
        return false;
    }
    add(JOIN_UNCHECKED, (spans.len() + protected) as u64);
    if let Some(keys) = keys {
        for key in &spans {
            if let Some(learned) = keys.get_mut(key) {
                learned.wild = true;
            }
        }
    }
    if protected > 0 {
        PROTECT_OFF.store(true, Ordering::SeqCst);
    }
    EPOCH.fetch_add(1, Ordering::SeqCst);
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            spans = spans.len(),
            protected,
            "a range narrowed where a part was joined to the submission ahead is not compared by the joined flight's \
             landing: a miss there could not be found, so it is taken whole from now on (with VICTORY_PROTECT_EXTENT: \
             E1 is off for the run); flights in the air are taken as declared (said once; counted on the write extent \
             line)"
        );
    });
    true
}

/// A flight declaring `key` was planned: whether its landing checks it
/// (`checked`), kept for [`for_join`].
fn note_checked(keys: &mut HashMap<Key, Learned>, key: Key, checked: bool) {
    if let Some(learned) = keys.get_mut(&key) {
        learned.checked = checked;
    }
}

/// What a declared range `key` of a copy (in the card's memory if `carded`)
/// of a submission not yet prepared is taken as where the next part is
/// joined to it (`joinable`): the span as [`taken_as`] would take it, but
/// the plan its landing checks by is not made yet, so it is the last
/// flight's that declared the key that must have checked it
/// ([`Learned::checked`]); else as declared.
fn for_join(
    keys: Option<&HashMap<Key, Learned>>,
    key: Key,
    carded: bool,
) -> Option<(usize, usize)> {
    let (_, from, to) = key;
    (to - from >= WIDE && carded)
        .then(|| {
            let learned = keys?.get(&key)?;
            learned.checked.then(|| learned.narrowed((from, to)))?
        })
        .flatten()
}

/// A submission narrowing spared (observe: would spare): its CPU reads of
/// title memory that lie in `raw` (what flights may write, as declared), up
/// to [`MOST_SPARED_ONE`], are kept for the landings of the flights in the
/// air ([`landed`]).
pub(super) fn spared(runs: &[&HostList], raw: &[(usize, usize)]) {
    keep_reads(runs, raw, FLIGHTS.load(Ordering::Relaxed));
}

/// A part of a submission joined to the one ahead of it (`joinable`) that
/// only narrowing let through (its CPU reads lie in `raw`, what that one may
/// write as declared): counted, and those reads given back, to be kept as
/// [`spared`] keeps them but as made while the joined flight is in the air
/// (they are done when it is prepared, before it is sent): numbered at the
/// joined flight's own [`narrow`] ([`JoinNarrowed`]), so a flight of
/// another queue sent between does not take them.
pub(super) fn join_spared(runs: &[&HostList], raw: &[(usize, usize)]) -> Vec<(usize, usize)> {
    add(JOIN_SPARED, 1);
    reads_of(runs, raw)
}

/// [`spared`], the reads numbered `at`.
fn keep_reads(runs: &[&HostList], raw: &[(usize, usize)], at: u64) {
    keep(&reads_of(runs, raw), at);
}

/// `reads` kept, numbered `at`.
fn keep(reads: &[(usize, usize)], at: u64) {
    let mut kept = SPARED_READS.lock().unwrap_or_else(|e| e.into_inner());
    kept.extend(reads.iter().map(|&(from, to)| (at, from, to)));
    while kept.len() > MOST_SPARED {
        kept.pop_front();
    }
}

/// The CPU reads of `runs`' steps that lie in `raw`, up to
/// [`MOST_SPARED_ONE`].
fn reads_of(runs: &[&HostList], raw: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut reads = Vec::new();
    let mut keep = |from: usize, to: usize| {
        if reads.len() < MOST_SPARED_ONE && from < to && super::touches(raw, from, to) {
            reads.push((from, to));
        }
    };
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    keep(src, src + len);
                    keep(dst, dst + len);
                }
                &Step::Fill(_, src, len, ..) => keep(src, src + len),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    keep(at, at + len);
                }
                Step::Placed(p) => {
                    keep(p.src, p.src + p.len);
                    keep(p.dst, p.dst + p.len);
                }
                &Step::Host(_, (from, to)) => keep(from, to),
                _ => {}
            }
        }
    }
    reads
}

/// A submission narrowing would have spared (observe) was then `gated` by
/// the fill gate, or `waited` for `us`: counted (from the fill gate's
/// count of what became of it).
pub(super) fn spared_was(gated: bool, waited: bool, us: u64) {
    if gated {
        add(SPARED_GATED, 1);
    } else if waited {
        add(SPARED_WAITED, 1);
        add(SPARED_WAITED_US, us);
    }
}

/// `n` flights in the air were taken as declared at a rebuild of the line,
/// narrowed before a miss ([`stale`]).
pub(super) fn fell_back(n: usize) {
    add(FELL_BACK, n as u64);
}

/// Whether `[lo, hi)` lies on a read kept in `reads` numbered above `seq`
/// (made while the flight numbered `seq` was in the air).
fn read_on(
    reads: &std::collections::VecDeque<(u64, usize, usize)>,
    seq: u64,
    lo: usize,
    hi: usize,
) -> bool {
    reads
        .iter()
        .any(|&(at, from, to)| at > seq && from < hi && to > lo)
}

/// Declared writes `declared` as `joinable` takes them: with the switch at
/// `1`, narrowed only where the landing was seen to check the range
/// ([`for_join`]: the joined flight's plan is not made yet); with E1, a
/// range the last flight that declared it had checked and not among
/// `copies` (title buffer copies done on the card) without memory with no
/// GPU write right; else as they are. Also what was narrowed (the keys).
pub(super) fn narrowed_declared(
    declared: &[Declared],
    copies: &[Key],
) -> (Vec<(usize, usize)>, JoinNarrowed) {
    let all = || {
        declared
            .iter()
            .flat_map(|(_, ranges)| ranges.iter().copied())
    };
    let mut narrowed = JoinNarrowed::default();
    if mode() != Mode::On {
        return (all().collect(), narrowed);
    }
    let copies: HashSet<Key> = copies.iter().copied().collect();
    let spans = spans_mode() == Mode::On;
    let keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let protect = protect_active();
    let noted = protect.then(|| PROTECT_CHECKED.lock().unwrap_or_else(|e| e.into_inner()));
    let mut out = Vec::new();
    for (shadow, ranges) in declared {
        for &(from, to) in ranges {
            let key = (shadow.id(), from, to);
            let span = spans
                .then(|| for_join(keys.as_ref(), key, shadow.carded()))
                .flatten();
            if span.is_some() {
                narrowed.spans.push(key);
            }
            let (lo, hi) = span.unwrap_or((from, to));
            let checked = noted
                .as_ref()
                .and_then(|n| n.as_ref()?.get(&key).copied())
                .unwrap_or(false);
            if checked
                && !copies.contains(&key)
                && crate::engine_census::without_no_write(lo, hi, &mut out)
            {
                narrowed.protected.push(key);
                continue;
            }
            out.push((lo, hi));
        }
    }
    if !narrowed.protected.is_empty() {
        add(PROTECT_JOINS, 1);
    }
    (out, narrowed)
}

/// Whether `[from, to)` lies wholly in `ranges` (in order, joined).
fn covered(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 <= from && r.1 >= to)
}

/// A plan's flight has run and its compare's results are `differs`: per
/// compared range of 16 MiB or more, the pieces flagged (a missing result
/// counts as flagged) are learned for its key, and any of them outside what
/// was used for the flight makes the key wild (counted; said once).
pub(super) fn landed(plan: &CardPlan, differs: &[u32]) {
    let census = crate::engine_census::on();
    if census || protect_on() {
        protect_landed(plan, differs, census);
    }
    if spans_mode() == Mode::Off {
        if mode() != Mode::Off {
            // E1 alone: the reads kept, as below.
            let seq = plan.extent.seq;
            SPARED_READS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|&(at, ..)| at > seq);
        }
        return;
    }
    let frame = crate::frame::current();
    let mut reads = SPARED_READS.lock().unwrap_or_else(|e| e.into_inner());
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(HashMap::new);
    for r in plan.ranges.iter().filter(|r| !r.picked && r.compared) {
        let (from, to) = r.declared;
        if to - from < WIDE {
            continue;
        }
        let key = (r.shadow.id(), from, to);
        let narrowed = plan.extent.keys.iter().any(|(k, _)| *k == key);
        let start = r.shadow.span().0 as usize;
        let (mut span, mut missed) = (NOTHING, 0u64);
        for p in 0..r.span.pieces {
            if differs
                .get((r.at + p) as usize)
                .is_none_or(|&d| torn::flagged(d))
            {
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                let (lo, hi) = (start + lo, start + hi);
                if lo >= hi {
                    continue;
                }
                span = union(span, (lo, hi));
                if narrowed && !covered(&plan.extent.hazard, lo, hi) {
                    missed += 1;
                    if read_on(&reads, plan.extent.seq, lo, hi) {
                        add(STALE_READS, 1);
                    }
                }
            }
        }
        learn(keys, key, span, missed, frame);
    }
    // Reads made before this flight was sent matter to no flight still in
    // the air (those were sent after it).
    let seq = plan.extent.seq;
    reads.retain(|&(at, ..)| at > seq);
}

/// The pieces `(lo, hi, flagged)` of a compared range that are flagged and
/// lie on memory with no GPU write right `no_write` (in order).
fn flagged_in(
    pieces: impl Iterator<Item = (usize, usize, bool)>,
    no_write: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    pieces
        .filter(|&(lo, hi, flagged)| {
            flagged && lo < hi && no_write.iter().any(|&(a, b)| a < hi && lo < b)
        })
        .map(|(lo, hi, _)| (lo, hi))
        .collect()
}

/// At a plan's landing (with the engine census, `census`, or E1): every
/// piece its compare compared and whether it flagged it, by class of memory,
/// apart where a title buffer copy done on the card in the flight wrote
/// into the piece, and the bytes of ranges it did not compare (census,
/// C0.8). Flagged pieces in memory with no GPU write right are counted; with
/// E1 the first not written into by such a copy turns it off for the run
/// (warned once; the epoch moves, so flights in the air are taken as
/// declared).
fn protect_landed(plan: &CardPlan, differs: &[u32], census: bool) {
    if !census && !crate::engine_census::any_no_write() {
        return;
    }
    let copied = &plan.extent.copied;
    for r in plan.ranges.iter().filter(|r| !r.picked) {
        if !r.compared {
            if census {
                crate::engine_census::landing_uncompared(r.declared.0, r.declared.1);
            }
            continue;
        }
        let start = r.shadow.span().0 as usize;
        let pieces = || {
            (0..r.span.pieces).map(move |p| {
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                let flagged = differs
                    .get((r.at + p) as usize)
                    .is_none_or(|&d| torn::flagged(d));
                (start + lo, start + hi, flagged)
            })
        };
        if census {
            for (lo, hi, flagged) in pieces() {
                if lo < hi {
                    crate::engine_census::landing_piece(
                        lo,
                        flagged,
                        flagged && super::touches(copied, lo, hi),
                    );
                }
            }
        }
        let no_write = crate::engine_census::no_write_in(r.declared.0, r.declared.1);
        if no_write.is_empty() {
            continue;
        }
        for (lo, hi) in flagged_in(pieces(), &no_write) {
            if super::touches(copied, lo, hi) {
                // The flight's own copy wrote there (its destination stays
                // exact in the hazard ranges).
                add(PROTECT_FLAGS_COPY, 1);
                PROTECT_RUN[1].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            add(PROTECT_FLAGS, 1);
            PROTECT_RUN[0].fetch_add(1, Ordering::Relaxed);
            let stale = read_on(
                &SPARED_READS.lock().unwrap_or_else(|e| e.into_inner()),
                plan.extent.seq,
                lo,
                hi,
            );
            if stale {
                add(PROTECT_STALE, 1);
            }
            if protect_on() && !PROTECT_OFF.swap(true, Ordering::SeqCst) {
                EPOCH.fetch_add(1, Ordering::SeqCst);
                tracing::warn!(
                    copy = r.shadow.id(),
                    declared =
                        format_args!("{:#x}+{:#x}", r.declared.0, r.declared.1 - r.declared.0),
                    piece = format_args!("{lo:#x}..{hi:#x}"),
                    stale,
                    "a landing's compare flagged a piece of memory whose console protection gives the GPU no write right \
                     (VICTORY_PROTECT_EXTENT): it is not taken off declared writes any more this run, flights in the air \
                     are taken as declared; CPU reads there may have read old bytes once (said once; counted on the \
                     protection extent line)"
                );
            }
        }
    }
}

/// The most keys kept: a root view declares from its address to its
/// buffer's end, so a new key may come with each new address. When full,
/// those not landed for two generations go (but those taken whole after a
/// miss); while still full a new key is not learned (its ranges stay as
/// declared).
const MOST_KEYS: usize = 256;

/// A landing of `key` found `span` written (`NOTHING`: nothing), `missed`
/// pieces of it outside what was used, at `frame`.
fn learn(
    keys: &mut HashMap<Key, Learned>,
    key: Key,
    span: (usize, usize),
    missed: u64,
    frame: u64,
) {
    if keys.len() >= MOST_KEYS && !keys.contains_key(&key) {
        keys.retain(|_, l| l.wild || frame < l.since + 2 * HALF);
        if keys.len() >= MOST_KEYS {
            add(NOT_LEARNED, 1);
            return;
        }
    }
    let learned = keys.entry(key).or_insert_with(|| Learned::new(frame));
    learned.roll(frame);
    if span.0 < span.1 {
        learned.now = union(learned.now, span);
    }
    learned.seen += 1;
    add(SEEN_N, 1);
    if missed > 0 {
        add(MISSES, missed);
        if !learned.wild {
            learned.wild = true;
            // Flights in the air narrowed before now are taken as declared.
            EPOCH.fetch_add(1, Ordering::SeqCst);
            let (lo, hi) = union(learned.now, learned.before);
            tracing::warn!(
                copy = key.0,
                declared = format_args!("{:#x}+{:#x}", key.1, key.2 - key.1),
                learned = format_args!("{lo:#x}..{hi:#x}"),
                written = format_args!("{:#x}..{:#x}", span.0, span.1),
                "a flight's shaders wrote outside the span learned for a heap-wide declared write (VICTORY_WRITE_EXTENT): it is \
                 taken whole from now on; CPU reads there may have read old bytes once"
            );
        }
    }
}

/// A submission was found blocked by what flights may write, as used
/// (`blocked`), and whether the other set (observe: narrowed; on: as
/// declared) would have blocked it (`other`): counted for the line.
pub(super) fn blocked(blocked: bool, other: bool) {
    if blocked {
        add(BLOCKED, 1);
    }
    if blocked != other {
        add(SPARED, 1);
    }
}

/// For the frame-rate line, with `VICTORY_WRITE_EXTENT` set: its own line,
/// and what to append to the fill gate's dry run line (`None` without it).
pub(super) fn line(frames: f64) -> Option<String> {
    let mode = mode();
    if mode == Mode::Off {
        return None;
    }
    let s: [f64; ALL] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64);
    let f = |i: usize| s[i] / frames;
    let label = label(spans_mode(), protect_on());
    if protect_on() {
        let state = if PROTECT_OFF.load(Ordering::SeqCst) {
            "off for the run: a landing's compare flagged a piece of that memory"
        } else if crate::engine_census::any_no_write() {
            "on"
        } else {
            "no such memory known yet"
        };
        tracing::info!(
            "protection extent per frame (VICTORY_PROTECT_EXTENT=1, {state}): {:.2} flights with memory whose console \
             protection gives the GPU no write right (0x8404/0x1004/0x1404) taken off their shader views' declared writes \
             ({:.1} MB taken off), {:.2} parts of submissions joined with it taken off, {:.2} ranges over it left as \
             declared (a copy's destination, or their landing would not check them); {:.2} pieces the landings' compare \
             flagged in that memory outside their flight's title buffer copies done on the card (run total {}; must be 0: \
             one turns this off for the run), {:.2} of them on a CPU read made while their flight was in the air; {:.2} \
             flagged where such a copy wrote into the piece (run total {}; the copy's write, kept exact: not turned off)",
            f(PROTECTED),
            s[PROTECT_BYTES] / 1e6 / frames,
            f(PROTECT_JOINS),
            f(PROTECT_LEFT),
            f(PROTECT_FLAGS),
            PROTECT_RUN[0].load(Ordering::Relaxed),
            f(PROTECT_STALE),
            f(PROTECT_FLAGS_COPY),
            PROTECT_RUN[1].load(Ordering::Relaxed),
        );
    }
    let (keys, usable, wild) = {
        let keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
        let all: Vec<&Learned> = keys
            .as_ref()
            .map(|k| k.values().collect())
            .unwrap_or_default();
        (
            all.len(),
            all.iter()
                .filter(|l| {
                    !l.wild && l.seen >= SEEN && l.now.0.min(l.before.0) < l.now.1.max(l.before.1)
                })
                .count(),
            all.iter().filter(|l| l.wild).count(),
        )
    };
    // Of those narrowing would spare (observe): what the fill gate made of
    // them, so the share that would have waited is told.
    let split = if mode == Mode::Observe {
        format!(
            " (of which {:.2} the fill gate took anyway, {:.2} would have waited, {:.2} ms)",
            f(SPARED_GATED),
            f(SPARED_WAITED),
            s[SPARED_WAITED_US] / 1e3 / frames,
        )
    } else {
        String::new()
    };
    tracing::info!(
        "write extent per frame ({}): {keys} heap-wide declared ranges learned ({usable} usable, {wild} \
         taken whole after a miss), {:.2} of their landings seen; {:.2} flights with one {} ({:.1} MB declared there, {:.1} MB \
         as learned); of {:.2} submissions found blocked by what flights may write, {:.2} that narrowing {}{}; {:.2} pieces \
         written outside what was used (misses), {:.2} of them on a CPU read narrowing {} (stale reads{}); {:.2} ranges \
         whose span was withheld (their landing would not check it), {:.2} flights in the air taken as declared after a \
         miss, {:.2} landings not learned (the table of keys full), {:.2} parts of submissions joined to the one ahead \
         that narrowing let through, {:.2} ranges such a join narrowed that the joined flight's landing did not check \
         (join narrowed, landing did not check: taken whole from then on)",
        label,
        f(SEEN_N),
        f(NARROWED),
        if mode == Mode::On {
            "narrowed"
        } else {
            "that would be narrowed"
        },
        s[DECLARED_BYTES] / 1e6 / frames,
        s[USED_BYTES] / 1e6 / frames,
        f(BLOCKED),
        f(SPARED),
        if mode == Mode::On {
            "spared (not counted among them)"
        } else {
            "would spare"
        },
        split,
        f(MISSES),
        f(STALE_READS),
        if mode == Mode::On {
            "let through"
        } else {
            "would let through"
        },
        if mode == Mode::On {
            ""
        } else {
            " it would have made"
        },
        f(WITHHELD),
        f(FELL_BACK),
        f(NOT_LEARNED),
        f(JOIN_SPARED),
        f(JOIN_UNCHECKED),
    );
    Some(format!(
        "; write extent ({}): {:.2} submissions found blocked by what flights may write, {:.2} that \
         narrowing {}{}, {:.2} misses, {:.2} stale reads",
        label,
        f(BLOCKED),
        f(SPARED),
        if mode == Mode::On {
            "spared"
        } else {
            "would spare"
        },
        split,
        f(MISSES),
        f(STALE_READS),
    ))
}

/// The switches as the lines name them.
fn label(spans: Mode, protect: bool) -> String {
    let spans = match spans {
        Mode::On => "VICTORY_WRITE_EXTENT=1",
        Mode::Observe if protect => "VICTORY_WRITE_EXTENT=observe, learning only",
        Mode::Observe => "VICTORY_WRITE_EXTENT=observe",
        Mode::Off => "",
    };
    match (protect, spans.is_empty()) {
        (false, _) => spans.to_owned(),
        (true, true) => "VICTORY_PROTECT_EXTENT=1".to_owned(),
        (true, false) => format!("VICTORY_PROTECT_EXTENT=1, {spans}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_observe_one_or_off() {
        assert_eq!(parse(Some("observe")), Mode::Observe);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(None), Mode::Off);
        // As the environment says (the tests run without it: nothing is
        // learned or narrowed).
        assert_eq!(
            mode(),
            effective(
                parse(std::env::var("VICTORY_WRITE_EXTENT").ok().as_deref()),
                std::env::var_os("VICTORY_PROTECT_EXTENT").is_some_and(|v| v == "1")
            )
        );
        // E1 builds the hazard ranges as `1` does, whatever the spans ask.
        assert_eq!(effective(Mode::Off, true), Mode::On);
        assert_eq!(effective(Mode::Observe, true), Mode::On);
        assert_eq!(effective(Mode::Observe, false), Mode::Observe);
        assert_eq!(label(Mode::On, false), "VICTORY_WRITE_EXTENT=1");
        assert_eq!(label(Mode::Observe, false), "VICTORY_WRITE_EXTENT=observe");
        assert_eq!(label(Mode::Off, true), "VICTORY_PROTECT_EXTENT=1");
        assert_eq!(
            label(Mode::On, true),
            "VICTORY_PROTECT_EXTENT=1, VICTORY_WRITE_EXTENT=1"
        );
    }

    /// E1 at the landing: a flagged piece on memory with no GPU write right
    /// is found, one beside it or not flagged is not.
    #[test]
    fn a_flagged_piece_on_memory_with_no_gpu_write_right_is_found() {
        const P: usize = 64 << 10;
        let no_write = [(4 * P, 8 * P)];
        let pieces = (0..12).map(|i| (i * P, (i + 1) * P, i % 2 == 1));
        assert_eq!(
            flagged_in(pieces, &no_write),
            vec![(5 * P, 6 * P), (7 * P, 8 * P)]
        );
        let beside = [
            (3 * P, 4 * P, true),
            (8 * P, 9 * P, true),
            (6 * P, 7 * P, false),
        ];
        assert!(flagged_in(beside.into_iter(), &no_write).is_empty());
        assert!(
            flagged_in([(5 * P, 5 * P, true)].into_iter(), &no_write).is_empty(),
            "an empty piece"
        );
    }

    /// A span is used only once seen 30 times, widened by a piece each side
    /// within the declared range, never once wild; it lasts 300 to 600
    /// frames without a landing writing there.
    #[test]
    fn a_learned_span_is_used_once_seen_enough_and_never_once_wild() {
        let declared = (0x1000_0000, 0x1000_0000 + 0x0ae0_0000);
        let mut l = Learned::new(0);
        l.now = (0x1100_0000, 0x1102_0000);
        l.seen = SEEN - 1;
        assert_eq!(l.narrowed(declared), None);
        l.seen = SEEN;
        assert_eq!(
            l.narrowed(declared),
            Some((0x1100_0000 - MARGIN, 0x1102_0000 + MARGIN))
        );
        // Cut to the declared range.
        l.now = (declared.0, declared.0 + 0x1_0000);
        assert_eq!(
            l.narrowed(declared),
            Some((declared.0, declared.0 + 0x1_0000 + MARGIN))
        );
        // Nothing learned: as declared.
        let mut empty = Learned::new(0);
        empty.seen = SEEN;
        assert_eq!(empty.narrowed(declared), None);
        l.wild = true;
        assert_eq!(l.narrowed(declared), None);
        // Generations.
        let mut g = Learned::new(0);
        g.seen = SEEN;
        g.now = (0x1100_0000, 0x1101_0000);
        g.roll(HALF);
        assert_eq!(
            g.narrowed(declared).map(|s| s.0),
            Some(0x1100_0000 - MARGIN)
        );
        g.roll(2 * HALF);
        assert_eq!(g.narrowed(declared), None);
        let mut gone = Learned::new(0);
        gone.now = (1, 2);
        gone.roll(2 * HALF);
        assert_eq!((gone.now, gone.before), (NOTHING, NOTHING));
    }

    /// A miss is a written piece not wholly in what was used.
    #[test]
    fn a_piece_counts_as_covered_only_wholly_inside() {
        let hazard = [(0x1000, 0x3000), (0x8000, 0x9000)];
        assert!(covered(&hazard, 0x1000, 0x2000));
        assert!(covered(&hazard, 0x2000, 0x3000));
        assert!(!covered(&hazard, 0x2800, 0x3800));
        assert!(!covered(&hazard, 0x4000, 0x5000));
        assert!(covered(&hazard, 0x8000, 0x9000));
        assert!(!covered(&[], 0, 1));
    }

    #[test]
    fn a_landing_with_a_miss_takes_its_key_whole() {
        let key = (7, 0x1000_0000, 0x1000_0000 + WIDE);
        let mut keys = HashMap::new();
        for frame in 0..SEEN {
            learn(&mut keys, key, (0x1000_0000, 0x1001_0000), 0, frame);
        }
        assert!(keys[&key].narrowed((key.1, key.2)).is_some());
        learn(&mut keys, key, (0x1100_0000, 0x1101_0000), 1, SEEN);
        assert!(keys[&key].wild);
        assert_eq!(keys[&key].narrowed((key.1, key.2)), None);
    }

    /// A learned span is used only for a range its flight's landing checks;
    /// else it is withheld (and said so). Not learned, too narrow, or not in
    /// the card's memory: as declared, nothing withheld.
    #[test]
    fn a_span_is_used_only_where_the_landing_checks_it() {
        let key = (7, 0x1000_0000, 0x1000_0000 + WIDE);
        let mut keys = HashMap::new();
        for frame in 0..SEEN {
            learn(&mut keys, key, (0x1000_0000, 0x1001_0000), 0, frame);
        }
        let span = keys[&key].narrowed((key.1, key.2));
        assert!(span.is_some());
        let set = |k: &[Key]| k.iter().copied().collect::<HashSet<Key>>();
        assert_eq!(taken_as(Some(&keys), key, true, &set(&[key])), (span, false));
        assert_eq!(taken_as(Some(&keys), key, true, &set(&[])), (None, true));
        let other = (7, key.1, key.2 + 0x1000);
        assert_eq!(taken_as(Some(&keys), key, true, &set(&[other])), (None, true));
        assert_eq!(taken_as(Some(&keys), key, false, &set(&[key])), (None, false));
        assert_eq!(taken_as(None, key, true, &set(&[key])), (None, false));
        let small = (7, 0x1000_0000, 0x1000_0000 + WIDE - 1);
        assert_eq!(taken_as(Some(&keys), small, true, &set(&[small])), (None, false));
    }

    /// Where a part is joined to the submission ahead (`joinable`), whose
    /// plan is not made yet, a learned span is used only if the last flight
    /// that declared the range had its landing check it; else as declared.
    #[test]
    fn a_join_narrows_only_a_range_the_last_landing_checked() {
        let key = (7, 0x1000_0000, 0x1000_0000 + WIDE);
        let mut keys = HashMap::new();
        for frame in 0..SEEN {
            learn(&mut keys, key, (0x1000_0000, 0x1001_0000), 0, frame);
        }
        let span = keys[&key].narrowed((key.1, key.2));
        assert!(span.is_some());
        assert_eq!(for_join(Some(&keys), key, true), None, "never seen checked");
        note_checked(&mut keys, key, true);
        assert_eq!(for_join(Some(&keys), key, true), span);
        assert_eq!(for_join(Some(&keys), key, false), None);
        assert_eq!(for_join(None, key, true), None);
        note_checked(&mut keys, key, false);
        assert_eq!(
            for_join(Some(&keys), key, true),
            None,
            "the last landing did not check it"
        );
        // Not learned: nothing noted.
        let other = (8, key.1, key.2);
        note_checked(&mut keys, other, true);
        assert!(!keys.contains_key(&other));
        // Wild: as declared, checked or not.
        note_checked(&mut keys, key, true);
        keys.get_mut(&key).unwrap().wild = true;
        assert_eq!(for_join(Some(&keys), key, true), None);
    }

    /// A key a join narrowed that the joined flight's plan does not compare
    /// is taken whole (the epoch moves); one it compares stays, and nothing
    /// moves.
    #[test]
    fn a_join_narrowed_key_its_flight_does_not_check_is_taken_whole() {
        let key = (11, 0x3000_0000, 0x3000_0000 + WIDE);
        let other = (11, 0x5000_0000, 0x5000_0000 + WIDE);
        let mut keys = HashMap::new();
        for frame in 0..SEEN {
            learn(&mut keys, key, (0x3000_0000, 0x3001_0000), 0, frame);
            learn(&mut keys, other, (0x5000_0000, 0x5001_0000), 0, frame);
        }
        let joined = JoinNarrowed {
            spans: vec![key, other],
            ..JoinNarrowed::default()
        };
        let checked: HashSet<Key> = [other].into_iter().collect();
        let before = EPOCH.load(Ordering::SeqCst);
        assert!(join_checked(Some(&mut keys), &joined, &checked));
        assert!(keys[&key].wild, "not checked: whole from now on");
        assert!(!keys[&other].wild, "checked: still narrowed");
        assert!(EPOCH.load(Ordering::SeqCst) > before);
        let all: HashSet<Key> = [key, other].into_iter().collect();
        assert!(!join_checked(Some(&mut keys), &joined, &all));
        assert!(!join_checked(
            Some(&mut keys),
            &JoinNarrowed::default(),
            &checked
        ));
    }

    /// A key going wild moves the epoch: flights narrowed before are stale
    /// (taken as declared), those narrowed after are not.
    #[test]
    fn a_key_going_wild_makes_the_flights_narrowed_before_it_stale() {
        let key = (9, 0x2000_0000, 0x2000_0000 + WIDE);
        let mut keys = HashMap::new();
        learn(&mut keys, key, (0x2000_0000, 0x2001_0000), 0, 0);
        let before = epoch();
        assert!(!stale(before));
        learn(&mut keys, key, (0x2100_0000, 0x2101_0000), 1, 1);
        assert!(stale(before));
        assert!(!stale(epoch()));
        // Wild once: a later miss of it does not move it again.
        let now = epoch();
        learn(&mut keys, key, (0x2100_0000, 0x2101_0000), 1, 2);
        assert!(epoch() >= now);
    }

    /// A miss counts as a stale read where it lies on a read kept after the
    /// flight was sent (numbered above it), not on one before, nor beside.
    #[test]
    fn a_miss_on_a_read_made_while_its_flight_flew_is_a_stale_read() {
        let reads: std::collections::VecDeque<(u64, usize, usize)> =
            [(3, 0x1000, 0x1100), (5, 0x8000, 0x8040)]
                .into_iter()
                .collect();
        assert!(read_on(&reads, 4, 0x8000, 0x1_0000));
        assert!(
            !read_on(&reads, 5, 0x8000, 0x1_0000),
            "made before it was sent"
        );
        assert!(
            !read_on(&reads, 4, 0x1000, 0x2000),
            "made before it was sent"
        );
        assert!(read_on(&reads, 2, 0x0, 0x1001));
        assert!(!read_on(&reads, 2, 0x1100, 0x8000), "beside");
    }

    /// Keys are kept to a bound: those not landed for two generations go
    /// when it is reached, those taken whole stay; past it a new one is not
    /// learned.
    #[test]
    fn keys_are_kept_to_a_bound() {
        let mut keys = HashMap::new();
        let key = |i: usize| (1, i << 24, (i << 24) + WIDE);
        for i in 0..MOST_KEYS {
            learn(&mut keys, key(i), NOTHING, u64::from(i == 0), 0);
        }
        assert!(keys[&key(0)].wild);
        learn(&mut keys, key(MOST_KEYS), NOTHING, 0, 1);
        assert_eq!(keys.len(), MOST_KEYS);
        assert!(!keys.contains_key(&key(MOST_KEYS)));
        learn(&mut keys, key(MOST_KEYS), NOTHING, 0, 2 * HALF);
        assert_eq!(keys.len(), 2);
        assert!(keys.contains_key(&key(0)) && keys.contains_key(&key(MOST_KEYS)));
    }
}
