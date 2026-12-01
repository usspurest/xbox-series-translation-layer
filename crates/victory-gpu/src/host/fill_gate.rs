//! The fill gate (`VICTORY_FILL_GATE=1`, off by default; [`on`]), and what
//! it would do, counted with it off (`B0` of the fill gate's plan): with the
//! switch off nothing here changes what is waited for, read or sent.
//!
//! A submission that reads title memory on the CPU which flights in the air
//! may write waits for them ([`super::late_blocked`]). Nearly all of those
//! waits are for fills of upload memory. A gate would leave the blocked fills
//! to the thread that lands flights, done once the flights ahead of them have
//! landed, and hold the card with a wait on a fence of ours instead of the
//! submitting thread. Before that is built this tells, for every submission
//! that waits:
//!
//! - whether a gate could have taken it ([`dry_run`], which looks only), and
//!   if not why;
//! - how many of the fills it would have done read pages held back lazily
//!   just then (the relay doing those would ask the drawing queue, which the
//!   gate holds: a hang);
//! - how long after the card passed the last flight ahead the relay took it,
//!   and how long it was landing it (what the card would stand for a gate);
//! - the milliseconds of every "title memory read" wait by what read first:
//!   a fill under joined declared writes of 16 MiB or more or under smaller
//!   ones (each of those also by whether shaders wrote its pages lately, and
//!   by what the fill was for), a buffer copy, a texture, a copy at its place;
//! - the fills done on the CPU at submission by what they are for.
//!
//! The counting itself is timed (on the submitting thread), and takes no
//! lock: atomics and buffers of the thread's own kept from one submission to
//! the next.
//!
//! With the switch on, the gate does it ([`hold_back`], [`Gate`]): the blocked
//! fills are left out at submission, the drawing queue waits on a fence of
//! ours ahead of the submission's lists, and the relay does the fills when it
//! meets the gate in the line (`Late::Gate`, ahead of the submission's
//! flight: every flight ahead of it has landed then) and signals the fence
//! from the CPU. The bytes are those the fill would have read after the wait;
//! only the submitting thread no longer stands for them.
//!
//! What it needs is in [`refusal`]; without it the gate stays off, said once,
//! and fills wait as before (lazy copy-back among it, unless its read-backs
//! keep off the drawing queue, [`lazy_behind`]: else they wait there, V1 of
//! the gate's review). Every wait has a bound: the
//! card's at a gate is the watchdog's ([`watch`]: from when the card passed
//! the flights ahead with the relay's landing not moving), and a signal's for
//! the gates before it, or a write's for a gate's fills, waits at most
//! [`bound`], after which the gates are done in their order.
//!
//! Why that is the console's order and not a looser one:
//! - On the console ExecuteCommandLists flushes nothing at its boundary, and
//!   the card reads descriptors, constant buffers and memory when it runs
//!   them, in queue order; the title orders reuse of memory in flight with
//!   its own fences (notes\04-d3d12x-api-toolchain.md, P8: the
//!   ExecuteCommandLists, descriptor, Signal and Wait rows).
//! - There is one physical copy, and the card reads the very bytes the CPU
//!   wrote, when it runs (notes\02-memory.md, PRIORITY, P3). A constant a
//!   compute pass writes is read by a later draw because the draw runs later
//!   on the queue, not because anything copied it at submission.
//!
//! Reading the bytes on the CPU at submission is ours, and it is what makes us
//! wait for the flights ahead; reading them just before the card runs the
//! submission is no earlier than the console reads them. What the gate needs
//! beyond that comes from our running the title's buffer copies on the CPU at
//! submission, earlier than the console would: a CPU write of a later
//! submission must not overtake a gated fill's read (G1, [`keep_behind`]), and
//! a CPU write of the same submission into a gated source refuses the gate
//! (G2, [`behind`]).

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize};

use super::*;

/// `VICTORY_GATE_EARLY=1` (off by default): the relay does a gate before it
/// lands the batch of flights the gate is in (`Host::relay_land`), when none
/// of what that landing writes into title memory ahead of the gate (the
/// flights' writes as the hazard ranges take them, their read-backs, the
/// values written when they ran) touches what the gate's fills read or its
/// copies write: those bytes are what they will be after the landing. Gates
/// held the card 12 to 14.5 ms a frame, 11 of them, each for the whole
/// landing of the flight ahead (fetching and merging card copies, 0.5 to
/// 1 ms), while the card ran some 30 ms behind our sending, so every
/// millisecond it stood was one more before the fence the title waits for
/// (2026-11-30). The first gate that does not qualify ends it: gates are
/// done in their order.
pub(super) fn early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_GATE_EARLY").is_some_and(|v| v == "1");
        if on {
            tracing::info!("fill gates are done ahead of their batch's landing where it cannot change their bytes (VICTORY_GATE_EARLY=1)");
        }
        on
    })
}

/// Gates done ahead of their batch's landing ([`early`]), and those that
/// could not be, since the start.
pub(super) static EARLY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// What read first, of a submission that waits for flights ([`blocked_by`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum First {
    /// A fill under a declared write: whether the joined range of declared
    /// writes it lies in is 16 MiB or more, whether shaders wrote its pages
    /// in the last 600 frames, and what it is for.
    Fill {
        wide: bool,
        lately: bool,
        what: FillFor,
    },
    Copy,
    Texture,
    /// A copy at its place that takes its source on the CPU.
    Placed,
    /// A step that reads what a copy at its place writes.
    PlacedRead,
    /// Work of ours that reads title memory on the CPU (counted with
    /// [`First::Other`] by kind, and on its own besides).
    Host,
    /// Nothing named (a host copy of what a copy done on the card wrote, or
    /// a wait of another place for title memory read).
    Other,
}

impl First {
    fn kind(self) -> usize {
        match self {
            First::Fill { wide: true, .. } => 0,
            First::Fill { wide: false, .. } => 1,
            First::Copy => 2,
            First::Texture => 3,
            First::Placed => 4,
            First::PlacedRead => 5,
            First::Host | First::Other => 6,
        }
    }
}

const KINDS: usize = 7;

/// A joined range of declared writes this wide or wider holds the title's
/// heap as a whole.
const WIDE: usize = 16 << 20;

/// The buffers [`dry_run`] works in, kept with their room from one
/// submission to the next: the sources of the fills a gate would take (in
/// step order, for [`waited_for`]), and the same in order, joined; the fills
/// themselves (upload memory, title memory, bytes) and their places (run,
/// step), for [`hold_back`].
///
/// With [`copies_on`] the title buffer copies a gate takes are among the
/// fills (in step order): `copies` names their places in `fills`, `dsts`
/// holds their destinations, and `joined` the destinations too.
struct Scratch {
    sources: Vec<(usize, usize)>,
    joined: Vec<(usize, usize)>,
    fills: Vec<(usize, usize, usize)>,
    places: Vec<(usize, usize)>,
    copies: Vec<usize>,
    dsts: Vec<(usize, usize)>,
}

impl Scratch {
    const fn new() -> Scratch {
        Scratch {
            sources: Vec::new(),
            joined: Vec::new(),
            fills: Vec::new(),
            places: Vec::new(),
            copies: Vec::new(),
            dsts: Vec::new(),
        }
    }
}

/// Whether the gate takes the title's buffer copies that flights in the air
/// stop, too (`VICTORY_FILL_GATE_COPY=1`, off by default; only with the gate
/// on): the relay does them in step order with the fills, once the flights
/// ahead have landed, and their destinations count as written by flights
/// until it has ([`Gate::copy_dsts`], `Line::written`). Without it such a copy
/// refuses the gate (about one a frame: the copy into the title's ring of
/// constants, `card_steps.rs`).
///
/// Why that is the console's order: the title's CopyBufferRegion runs on the
/// card's timeline, behind the submissions ahead of it (notes\04, P8); done
/// on the CPU at submission it was earlier than that, and so had to wait for
/// what flights ahead write. The relay does it when they have landed, before
/// the card runs the submission (it stands at the gate's wait). What changes
/// is who may see title memory between the submission and then:
/// - this submission: refused if any other step of it reads or writes the
///   destination or writes the source, other than the gate's own fills and
///   copies, which the relay does in step order, or if the destination lies
///   in a host copy in the card's memory, whose card side this submission's
///   sends bring up to date only for a copy done on the CPU before them
///   ([`copies_kept`]; so the ring of constants, in the carded 174 MB heap,
///   keeps the old wait with the default `VICTORY_SEND_OWN`, as does every
///   copy into memory with a card side, [`carded_ranges`]);
/// - later submissions: CPU readers of the destination find it under flights'
///   writes (they are gated behind it, or wait); a refresh, a shader write or
///   a copy at its place over it waits for the gate's copy first
///   ([`keep_reads_behind`]), and a CPU write into it or the source waits so
///   as not to overtake the copy (G1, [`keep_behind`]);
/// - the title: it is told of the submission only after its landing, behind
///   the gate.
///
/// The relay does the copies only behind the merge of the flights ahead: a
/// gate done before (the watchdog) leaves them owed to the relay, and is
/// not done for later readers and writers until then ([`Gate::fill`]).
pub(super) fn copies_on() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| crate::switch::on("VICTORY_FILL_GATE_COPY")) && on()
}

thread_local! {
    /// What read first in the submission this thread prepares, if it waits.
    static FIRST: Cell<First> = const { Cell::new(First::Other) };
    /// Whether this thread waited for flights since [`begin`] ([`waited`]).
    static WAITED: Cell<bool> = const { Cell::new(false) };
    /// The microseconds of those waits, for title memory read.
    static WAITED_US: Cell<u64> = const { Cell::new(0) };
    static SCRATCH: RefCell<Scratch> = const { RefCell::new(Scratch::new()) };
}

/// Since the last frame line. Of the dry run, over the submissions that
/// waited for flights for title memory read: those submissions, those a gate
/// would have taken, their fills and bytes, of those fills the ones that read
/// lazily held pages after the wait and the submissions they were in; the
/// refused and why (one count for each reason found, [`Refused`]). Of the
/// relay: the gates measured, microseconds from the card passing the last
/// flight ahead to the relay taking it, microseconds landing that batch,
/// gates whose pass was seen only after the take, gates whose last flight was
/// being landed already, gates lost to a newer one. Submissions found blocked
/// that did not wait (the flights had landed meanwhile), and those that
/// waited for a step of ours. Of the waits: per [`First::kind`] microseconds
/// and waits; of fills, by under a wide declared write or not (0, 1),
/// microseconds and waits on pages shaders wrote lately, and microseconds by
/// [`FillFor`]. Fills done on the CPU at submission by [`FillFor`], and their
/// bytes. Waits whose first reader was a step of ours that reads title
/// memory ([`First::Host`]). Nanoseconds of this counting.
static STATS: [AtomicU64; ALL] = [const { AtomicU64::new(0) }; ALL];
const BLOCKED: usize = 0;
const GATES: usize = 1;
const FILLS: usize = 2;
const BYTES: usize = 3;
const LAZY_FILLS: usize = 4;
const LAZY_GATES: usize = 5;
const REFUSED: usize = 6;
/// Each reason of [`Refused`], from here on.
const REASONS: usize = 7;
const MEASURED: usize = REASONS + Refused::ALL;
const LAG_US: usize = MEASURED + 1;
const LAND_US: usize = MEASURED + 2;
const SEEN_LATE: usize = MEASURED + 3;
const BEING_LANDED: usize = MEASURED + 4;
const LOST: usize = MEASURED + 5;
const NOT_WAITED: usize = MEASURED + 6;
const FOR_RUN: usize = MEASURED + 7;
const WAIT_US: usize = MEASURED + 8;
const WAITS: usize = WAIT_US + KINDS;
/// Two each: under a wide declared write, under smaller ones.
const LATELY_US: usize = WAITS + KINDS;
const LATELY_WAITS: usize = LATELY_US + 2;
/// Two of [`FILL_KINDS`]: under a wide declared write, under smaller ones.
const FOR_US: usize = LATELY_WAITS + 2;
const DONE_FILLS: usize = FOR_US + 2 * FILL_KINDS;
const DONE_BYTES: usize = DONE_FILLS + FILL_KINDS;
const HOST_READS: usize = DONE_BYTES + FILL_KINDS;
const COUNTING_NS: usize = HOST_READS + 1;
const ALL: usize = COUNTING_NS + 1;

/// The kinds of [`FillFor`].
const FILL_KINDS: usize = 3;

fn add(what: usize, n: u64) {
    if n > 0 {
        STATS[what].fetch_add(n, Ordering::Relaxed);
    }
}

impl FillFor {
    /// Its place among [`FILL_KINDS`].
    pub(super) fn index(self) -> usize {
        match self {
            FillFor::Table => 0,
            FillFor::Root => 1,
            FillFor::Footprint => 2,
        }
    }
}

/// Why a gate would not take a submission that waits (bits).
struct Refused;

impl Refused {
    /// A title buffer copy reads or writes what flights may write (with
    /// [`copies_on`]: and another step of the submission touches what it
    /// reads or writes, [`copies_kept`]).
    const COPY: u32 = 1 << 0;
    const TEXTURE: u32 = 1 << 1;
    /// A copy at its place takes its source on the CPU from it.
    const PLACED: u32 = 1 << 2;
    const PLACED_READ: u32 = 1 << 3;
    /// A copy done on the CPU writes the source of a fill it would gate.
    const BEHIND: u32 = 1 << 4;
    /// A step of ours reads what flights may write (it cannot be moved).
    const HOST: u32 = 1 << 5;
    /// A step of ours that may write title memory anywhere.
    const RUN: u32 = 1 << 6;
    /// A host copy of what a copy done on the card wrote is read.
    const CARD: u32 = 1 << 7;
    /// More fills or bytes than a gate takes ([`most`]: 16,384, 8 MiB).
    const MANY: u32 = 1 << 8;
    /// A page of a fill's source is held back lazily (armed, or being
    /// flushed): the relay doing the fill would read it back on the drawing
    /// queue, which the gate holds (V1 of the gate's review). Looked at only
    /// with the gate on (with it off the dry run counts such fills after the
    /// wait, as it did before the gate), and only a guard there: the gate is
    /// refused with lazy copy-back on unless its read-backs keep off the
    /// drawing queue (`VICTORY_LAZY_COPY_QUEUE=1`, [`lazy_behind`]), and
    /// nothing is held back without it.
    const LAZY: u32 = 1 << 9;
    /// A page of a fill's source is shown at another address too: a CPU
    /// write through that address would not be seen to land in the source
    /// (G1 compares addresses). Looked at only with the gate on.
    const ALIASED: u32 = 1 << 10;
    /// Nothing to gate, and no other reason found.
    const NOTHING: u32 = 1 << 11;
    const ALL: usize = 12;
}

/// The thread is to look at whether a submission waits for flights: what
/// read first and whether it waited are forgotten.
pub(super) fn begin() {
    FIRST.set(First::Other);
    WAITED.set(false);
    WAITED_US.set(0);
}

/// The thread preparing a submission found `first` reading first.
pub(super) fn first(first: First) {
    FIRST.set(first);
}

/// [`first`] for a fill of `len` bytes at `src` for `what`, under `written`
/// (in order, joined: "wide" is said of the joined range, which neighbouring
/// small declared writes can make wide too).
pub(super) fn first_fill(written: &[(usize, usize)], src: usize, len: usize, what: FillFor) {
    let at = written.partition_point(|r| r.1 <= src);
    let wide = written.get(at).is_some_and(|r| r.1 - r.0 >= WIDE);
    let lately = crate::watch::landed_lately(src, len, 600);
    FIRST.set(First::Fill { wide, lately, what });
}

/// A wait for flights of `why` took `us`: counted by what read first, if it
/// was a wait for title memory read. (Added where the frame line's waits by
/// why are, so that those for title memory read sum to theirs.)
pub(super) fn waited(why: usize, us: u64) {
    WAITED.set(true);
    if why != WHY_READ {
        return;
    }
    WAITED_US.set(WAITED_US.get() + us);
    let first = FIRST.get();
    add(WAIT_US + first.kind(), us);
    add(WAITS + first.kind(), 1);
    if first == First::Host {
        add(HOST_READS, 1);
    }
    if let First::Fill { wide, lately, what } = first {
        let narrow = usize::from(!wide);
        if lately {
            add(LATELY_US + narrow, us);
            add(LATELY_WAITS + narrow, 1);
        }
        add(FOR_US + narrow * FILL_KINDS + what.index(), us);
    }
}

/// Fills of upload memory done on the CPU at a submission, by what they are
/// for ([`FillFor::index`]): how many, and bytes.
pub(super) fn fills_done(done: &[(u64, u64); FILL_KINDS]) {
    for (k, &(fills, bytes)) in done.iter().enumerate() {
        add(DONE_FILLS + k, fills);
        add(DONE_BYTES + k, bytes);
    }
}

/// What [`dry_run`] found for a submission that waits for flights; the
/// sources of the fills a gate would take stay with the thread, for
/// [`waited_for`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Dry {
    /// Why the submission waits (the `WHY_` places).
    why: usize,
    /// [`Refused`] bits, 0 if a gate would take it.
    refused: u32,
    fills: u64,
    bytes: u64,
    /// The fence of the last flight ahead of it.
    last: u64,
    /// The gate took it ([`hold_back`]): it does not wait.
    gated: bool,
    /// What read first ([`first`]), for a gate done in place ([`in_place`]).
    first: First,
    /// With [`copies_on`]: whether a buffer copy it would take kept the
    /// old wait, and why ([`copies_kept`]). (The copies are not in `fills`
    /// and `bytes`.)
    copy_kept: Option<Kept>,
    /// With [`copies_on`]: it was found blocked only by the destinations of
    /// gated copies not done yet (flights' writes alone would not block it,
    /// [`Dry::blocked_by_copies`]).
    by_copies: bool,
    /// With `VICTORY_WRITE_EXTENT=observe`: narrowing would have spared it
    /// ([`Dry::spared_by_extent`]).
    spared: bool,
}

impl Dry {
    /// A submission that waits for a step of ours that may write title
    /// memory anywhere: no gate takes it, nothing is looked at.
    pub(super) fn for_run(why: usize) -> Dry {
        Dry {
            why,
            refused: Refused::RUN,
            fills: 0,
            bytes: 0,
            last: 0,
            gated: false,
            first: First::Other,
            copy_kept: None,
            by_copies: false,
            spared: false,
        }
    }

    fn gates(&self) -> bool {
        self.why == WHY_READ && self.refused == 0
    }

    /// It was found blocked only by the destinations of gated buffer copies
    /// not done yet ([`copies_on`]): counted, by whether it was then gated
    /// or waited, at [`waited_for`].
    pub(super) fn blocked_by_copies(&mut self) {
        self.by_copies = true;
    }

    /// Learned write extents would have spared it
    /// (`VICTORY_WRITE_EXTENT=observe`): counted, by whether it was then
    /// gated or waited, at [`waited_for`] (`super::extent::spared_was`).
    pub(super) fn spared_by_extent(&mut self) {
        self.spared = true;
    }
}

/// Why a gated buffer copy kept the old wait ([`copies_kept`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kept {
    /// Another step of its submission touches what it reads or writes.
    Touched,
    /// Its destination lies in a host copy in the card's memory: what the
    /// copy puts there goes to the card's side when the submission is sent
    /// (`send_copied` and the submission's dirty lists), which the relay's
    /// copy would come after.
    Carded,
}

/// Whether a gate would take `runs`, which wait for flights that may write
/// `written` because of title memory read, `card_read` whether they read a
/// host copy of what a copy done on the card wrote, and `last` the fence of
/// the last flight ahead of them. As the gate would plan it, over every step
/// (not stopping at the first that waits). Looks only: nothing is counted
/// until [`waited_for`], when it is known that the submission waited.
pub(super) fn dry_run(
    written: &[(usize, usize)],
    card_read: impl FnOnce() -> bool,
    runs: &[&HostList],
    last: u64,
) -> Dry {
    let began = std::time::Instant::now();
    let mut dry = SCRATCH.with_borrow_mut(|s| plan(s, written, card_read(), runs, last));
    dry.first = FIRST.get();
    add(COUNTING_NS, began.elapsed().as_nanos() as u64);
    dry
}

/// The most fills and bytes of them a gate takes for one submission; one
/// with more waits for the flights as before ([`Refused::MANY`]).
/// `VICTORY_FILL_GATE_MOST=<fills>[,<KiB>]`; 16,384 fills and 8 MiB unless
/// said, which bound what the relay copies while the card stands at the gate.
/// (4,096 fills until the drive below; without the ray tracing no submission
/// came near that, with it one a frame has 5,850 to 6,570 fills of 1.6 MiB.)
///
/// With the title's own ray tracing (`VICTORY_BVH_BUILDER=1`) one submission
/// a frame was past them and waited for every flight, the card's ray work
/// among them: 50 ms a frame at 960p inside, 23 ms at 720p (drives x-rt-real
/// and x-rt-perf: "too many 1.00"), none without it. With that submission
/// gated too (x-rt-perf-gatemost) the frame at 7,000 draws went from 74.4 to
/// 67.2 ms and the shown frames from 23.8 to 27.3 a second.
fn most() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    *MOST.get_or_init(|| {
        let set = std::env::var("VICTORY_FILL_GATE_MOST").ok();
        let most = most_of(set.as_deref());
        if set.is_some() {
            tracing::info!(
                fills = most.0,
                kib = most.1 >> 10,
                "VICTORY_FILL_GATE_MOST: the most a gate takes for one submission"
            );
        }
        most
    })
}

/// [`most`] of the switch's text: fills, then KiB, with a comma or a colon
/// between (a launcher that takes its switches as a comma list passes the
/// colon); what is missing or does not read as a number above zero keeps
/// its default.
fn most_of(set: Option<&str>) -> (usize, usize) {
    let mut parts = set.unwrap_or("").split([',', ':']).map(|p| p.trim().parse::<usize>().ok().filter(|&n| n > 0));
    let fills = parts.next().flatten().unwrap_or(16384);
    let bytes = parts.next().flatten().map_or(8 << 20, |kib| kib.saturating_mul(1024));
    (fills, bytes)
}

/// Since the last line of the log: the most fills and bytes a submission's
/// plan had, and the most of one refused as too many ([`most`]).
static LARGEST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`LARGEST`], taken, for the log.
fn largest_line(frames: f64) {
    let [fills, bytes, refused_fills, refused_bytes] = LARGEST.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if fills == 0 || frames <= 0.0 {
        return;
    }
    let (most_fills, most_bytes) = most();
    tracing::info!(
        "fill gate, the largest submission planned since the last line: {fills} fills, {} KiB; the largest refused as too \
         many: {refused_fills} fills, {} KiB (VICTORY_FILL_GATE_MOST={most_fills},{}: fills, KiB)",
        bytes >> 10,
        refused_bytes >> 10,
        most_bytes >> 10,
    );
}

fn plan(s: &mut Scratch, written: &[(usize, usize)], card_read: bool, runs: &[&HostList], last: u64) -> Dry {
    s.sources.clear();
    s.fills.clear();
    s.places.clear();
    s.copies.clear();
    s.dsts.clear();
    let steps = |f: &mut dyn FnMut(usize, usize, &Step)| each_step(runs, f);
    let (mut refused, placed, bytes) = look(s, written, &steps, copies_on());
    if card_read {
        refused |= Refused::CARD;
    }
    if placed && place::read_by(runs, written, false) {
        refused |= Refused::PLACED_READ;
    }
    let mut copy_kept = None;
    if !s.sources.is_empty() {
        s.joined.clear();
        s.joined.extend_from_slice(&s.sources);
        s.joined.extend_from_slice(&s.dsts);
        join_in_place(&mut s.joined);
        if behind(&s.joined, written, &steps) {
            refused |= Refused::BEHIND;
            count_behind(s, written, &steps);
        }
        if !s.copies.is_empty() {
            let carded = if send::own() {
                carded_ranges()
            } else {
                Vec::new()
            };
            copy_kept = copies_kept(s, &steps, &carded);
            if copy_kept.is_some() {
                refused |= Refused::COPY;
            }
        }
    }
    let fills = s.sources.len();
    LARGEST[0].fetch_max(fills as u64, Ordering::Relaxed);
    LARGEST[1].fetch_max(bytes as u64, Ordering::Relaxed);
    let (most_fills, most_bytes) = most();
    if fills > most_fills || bytes > most_bytes {
        refused |= Refused::MANY;
        LARGEST[2].fetch_max(fills as u64, Ordering::Relaxed);
        LARGEST[3].fetch_max(bytes as u64, Ordering::Relaxed);
    }
    let copies = s.copies.len();
    let fills = fills - copies;
    let copy_bytes: usize = s.copies.iter().map(|&i| s.fills[i].2).sum();
    let bytes = bytes - copy_bytes;
    if refused == 0 && fills + copies == 0 {
        refused = Refused::NOTHING;
    }
    // Only with the gate on, so that with it off the dry run counts as it did
    // before the gate. V1 (b): looked at last, and again by [`hold_back`]
    // once the gate's sources are registered.
    if refused == 0 && on() {
        if lazily_held(&s.joined) {
            refused |= Refused::LAZY;
        }
        if shown_elsewhere(&s.joined) {
            refused |= Refused::ALIASED;
        }
    }
    Dry {
        why: WHY_READ,
        refused,
        fills: fills as u64,
        bytes: bytes as u64,
        last,
        gated: false,
        first: First::Other,
        copy_kept,
        by_copies: false,
        spared: false,
    }
}

/// The host copies in the card's memory (title addresses, in order and
/// joined), for [`copies_kept`]: the registry `send_copied` brings up to
/// date after a copy done on the CPU, so that a gated copy is kept where
/// that path would have sent its bytes up with this submission. Every copy
/// made with a card side is in it from its making (`register_carded`;
/// windows' card sides too), so with the card's copies on (the default,
/// `VICTORY_CARD_BUFFERS`) and `VICTORY_SEND_OWN` every gated copy into
/// such memory is refused: deliberate, since a submission's sends are
/// taken out of the CPU sides when it is prepared (`send::take`), before
/// the relay could do the copy, and which of the copy's bytes its shaders
/// read is not known. What the gate takes is then a copy into memory whose
/// shaders' side is the PC's (no card side). Taking the others needs
/// the relay to send the destination up itself, behind the gate's wait.
fn carded_ranges() -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = crate::shadow::carded_copies()
        .iter()
        .map(|c| {
            let (start, len) = c.span();
            (start as usize, (start + len) as usize)
        })
        .collect();
    join_in_place(&mut ranges);
    ranges
}

/// With [`copies_on`], whether a buffer copy `s` takes must keep the old
/// wait: another step of the submission (not one the gate takes: the relay
/// does those in step order) reads or writes its destination, or writes its
/// source, which done on the CPU at submission would come before the copy
/// done by the relay whatever their order; a refresh or a shader write of
/// it (what the card reads or writes of this submission there would be
/// prepared before the copy); or it writes descriptors of a shader-visible
/// heap (read when lists are recorded) ([`Kept::Touched`]). Or its
/// destination lies in `carded`, the host copies in the card's memory
/// ([`Kept::Carded`]): on the CPU at submission the copy's bytes go to the
/// card's side with this submission's sends, ahead of its lists; done by the
/// relay they would go only with a later one (and not at all where this
/// submission's shaders are declared to write, which sends leave alone), so
/// the card would run this submission's draws on the old bytes.
fn copies_kept(s: &Scratch, steps: Steps, carded: &[(usize, usize)]) -> Option<Kept> {
    let mut dsts = s.dsts.clone();
    join_in_place(&mut dsts);
    if dsts.iter().any(|&(from, to)| touches(carded, from, to)) {
        return Some(Kept::Carded);
    }
    let mut srcs: Vec<(usize, usize)> = s
        .copies
        .iter()
        .map(|&i| (s.fills[i].1, s.fills[i].1 + s.fills[i].2))
        .collect();
    join_in_place(&mut srcs);
    if s.copies
        .iter()
        .any(|&i| crate::descriptor::in_shader_heap(s.fills[i].0, s.fills[i].2))
    {
        return Some(Kept::Touched);
    }
    let reads = |from: usize, len: usize| touches(&dsts, from, from + len);
    let writes =
        |at: usize, len: usize| touches(&dsts, at, at + len) || touches(&srcs, at, at + len);
    let mut kept = false;
    steps(&mut |run, i, step| {
        if kept || s.places.binary_search(&(run, i)).is_ok() {
            return;
        }
        kept = match step {
            &Step::Fill(_, src, len, ..) => reads(src, len),
            &Step::Copy(dst, src, len) => reads(src, len) || writes(dst, len),
            Step::Placed(p) => reads(p.src, p.len) || writes(p.dst, p.len),
            Step::Texture(staging) => {
                let (at, len) = staging.memory();
                reads(at, len)
            }
            &Step::Host(_, (from, to)) => reads(from, to - from),
            &Step::Refresh(_, at, len) => reads(at, len),
            &Step::GpuWrite(_, at, len) => writes(at, len),
            Step::Run(_) => true,
        };
    });
    kept.then_some(Kept::Touched)
}

/// Whether a page of `ranges` (in order, joined) is shown at another address
/// too ([`Refused::ALIASED`]).
fn shown_elsewhere(ranges: &[(usize, usize)]) -> bool {
    ranges
        .iter()
        .any(|&(from, to)| crate::watch::has_aliases(from, to - from))
}

/// Every step of a submission, in order: its run, its place in the run's
/// list, the step ([`each_step`]; a test's own steps in the tests).
type Steps<'a> = &'a dyn Fn(&mut dyn FnMut(usize, usize, &Step));

/// The steps of `runs`, one list's lock at a time (a list may be in `runs`
/// twice).
fn each_step(runs: &[&HostList], f: &mut dyn FnMut(usize, usize, &Step)) {
    for (run, list) in runs.iter().enumerate() {
        for (i, step) in list.deferred().copies.iter().enumerate() {
            f(run, i, step);
        }
    }
}

/// The first look of [`plan`], over every step (not stopping at the first
/// that waits): the fills a gate would take go into `s`, in step order, and
/// with `copies` ([`copies_on`]) the buffer copies flights stop as well.
/// Gives the [`Refused`] bits found, whether a copy at its place waits only
/// if a step reads it, and the gated fills' and copies' bytes.
fn look(
    s: &mut Scratch,
    written: &[(usize, usize)],
    steps: Steps,
    copies: bool,
) -> (u32, bool, usize) {
    let (mut refused, mut placed, mut bytes) = (0, false, 0);
    steps(&mut |run, i, step| match step {
        &Step::Fill(dst, src, len, ..) => {
            if read_blocked(written, src, len) {
                s.sources.push((src, src + len));
                s.fills.push((dst, src, len));
                s.places.push((run, i));
                bytes += len;
            }
        }
        &Step::Copy(dst, src, len) => {
            if copy_blocked(written, dst, src, len).is_some() {
                if copies {
                    s.copies.push(s.fills.len());
                    s.sources.push((src, src + len));
                    s.dsts.push((dst, dst + len));
                    s.fills.push((dst, src, len));
                    s.places.push((run, i));
                    bytes += len;
                } else {
                    refused |= Refused::COPY;
                }
            }
        }
        Step::Texture(staging) => {
            let (at, len) = staging.memory();
            if touches(written, at, at + len) {
                refused |= Refused::TEXTURE;
            }
        }
        Step::Placed(p) => match p.waits(written) {
            place::Waits::Yes => refused |= Refused::PLACED,
            place::Waits::ForReaders => placed = true,
            place::Waits::No => {}
        },
        Step::Run(_) => refused |= Refused::RUN,
        &Step::Host(_, (from, to)) => {
            if touches(written, from, to) {
                refused |= Refused::HOST;
            }
        }
        Step::Refresh(..) | Step::GpuWrite(..) => {}
    });
    (refused, placed, bytes)
}

/// G2: whether the CPU writes title memory in `joined` (the gated fills'
/// sources, in order) at this submission, ahead of or after the gated fills.
/// In step order such a write comes after a fill ahead of it; under the gate
/// it would come before every gated fill, which would read it. A title
/// buffer copy that does not wait is done on the CPU; a copy at its place is
/// done on the CPU if no flight in the air writes its ends when the steps
/// run, which may be so then although it is not now: any of them counts.
fn behind(joined: &[(usize, usize)], written: &[(usize, usize)], steps: Steps) -> bool {
    let mut behind = false;
    steps(&mut |_, _, step| {
        behind |= match step {
            &Step::Copy(dst, src, len) => {
                copy_blocked(written, dst, src, len).is_none() && touches(joined, dst, dst + len)
            }
            Step::Placed(p) => touches(joined, p.dst, p.dst + p.len),
            _ => false,
        }
    });
    behind
}

/// Since the last line of the log, of the plans [`behind`] refused (G2):
/// those whose CPU writes all come after the gated fills they touch, in step
/// order; those with a write ahead of a gated fill it touches; those with
/// such a write by a copy at its place, and by a title buffer copy.
static BEHIND_ORDER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Counts what [`behind`] refused by the order of its writes and the gated
/// fills they touch ([`BEHIND_ORDER`]). Looks only, for the log: an
/// order-aware G2 could take the plans whose writes all come after (the
/// fills then read what they read in step order, if those writes are kept
/// off the CPU until the fills are done) and must keep refusing the others.
fn count_behind(s: &Scratch, written: &[(usize, usize)], steps: Steps) {
    let (mut after, mut before, mut placed, mut copied) = (false, false, false, false);
    steps(&mut |run, i, step| {
        let (dst, len, at_its_place) = match step {
            &Step::Copy(dst, src, len) if copy_blocked(written, dst, src, len).is_none() => (dst, len, false),
            Step::Placed(p) => (p.dst, p.len, true),
            _ => return,
        };
        for (fill, place) in s.fills.iter().zip(&s.places) {
            let (source, bytes) = (fill.1, fill.2);
            if dst < source + bytes && source < dst + len {
                match order_of(*place, (run, i)) {
                    Order::WriteAfter => after = true,
                    Order::WriteAhead => before = true,
                }
                placed |= at_its_place;
                copied |= !at_its_place;
            }
        }
    });
    let add = |i: usize, on: bool| BEHIND_ORDER[i].fetch_add(u64::from(on), Ordering::Relaxed);
    add(0, after && !before);
    add(1, before);
    add(2, placed);
    add(3, copied);
}

/// Where a CPU write stands to a gated fill it touches, by their places
/// (run, step) in the submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    /// The fill comes first in step order: it reads what was there before.
    WriteAfter,
    /// The write comes first (or at the fill's own place): the fill reads it.
    WriteAhead,
}

fn order_of(fill: (usize, usize), write: (usize, usize)) -> Order {
    if fill < write { Order::WriteAfter } else { Order::WriteAhead }
}

/// [`BEHIND_ORDER`], taken, for the log.
fn behind_line() {
    let [after, ahead, placed, copied] = BEHIND_ORDER.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if after + ahead == 0 {
        return;
    }
    tracing::info!(
        "fill gate, plans refused for a write behind a gated fill since the last line: {after} whose writes all come \
         after the fills they touch, {ahead} with a write ahead of a fill it touches; {placed} with a copy at its place \
         among those writes, {copied} with a title buffer copy"
    );
}

/// Whether a page of `ranges` (in order, joined) may be held back lazily:
/// armed, or being flushed or armed just now. The lock-free filter: it says
/// so of every page that is, and of some that are not.
fn lazily_held(ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(from, to)| crate::shadow::lazy_has_any_in_range(from, to - from))
}

/// `ranges` (non-empty) in order, joined where they overlap or touch, in
/// their own room.
fn join_in_place(ranges: &mut Vec<(usize, usize)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, kept| {
        let join = next.0 <= kept.1;
        if join {
            kept.1 = kept.1.max(next.1);
        }
        join
    });
}

/// The wait for the flights `dry` was found blocked by is over, which is when
/// a gate would have done its fills: counted, if the thread did wait, with
/// those fills that read pages held back lazily now. With the gate on, a
/// submission it took did not wait, and is counted as one that would have,
/// so that the line keeps its meaning.
pub(super) fn waited_for(dry: Dry) {
    let began = std::time::Instant::now();
    FIRST.set(First::Other);
    let waited_us = WAITED_US.replace(0);
    if dry.spared {
        super::extent::spared_was(dry.gated, WAITED.get(), waited_us);
    }
    if dry.by_copies {
        add_gate(G_DST_BLOCKED, 1);
        if dry.gated {
            add_gate(G_DST_GATED, 1);
        } else if WAITED.get() {
            add_gate(G_DST_WAITED, 1);
            add_gate(G_DST_WAITED_US, waited_us);
        }
    }
    if dry.gated {
        WAITED.set(false);
        add(BLOCKED, 1);
        add(GATES, 1);
        add(FILLS, dry.fills);
        add(BYTES, dry.bytes);
    } else if !WAITED.replace(false) {
        add(NOT_WAITED, 1);
    } else if dry.why != WHY_READ {
        add(FOR_RUN, 1);
    } else {
        add(BLOCKED, 1);
        if dry.refused != 0 {
            match dry.copy_kept {
                Some(Kept::Touched) => add_gate(G_COPY_KEPT, 1),
                Some(Kept::Carded) => add_gate(G_COPY_CARDED, 1),
                None => {}
            }
            add(REFUSED, 1);
            for reason in 0..Refused::ALL {
                if dry.refused & (1 << reason) != 0 {
                    add(REASONS + reason, 1);
                }
            }
        } else {
            add(GATES, 1);
            add(FILLS, dry.fills);
            add(BYTES, dry.bytes);
            let lazy = SCRATCH.with_borrow(|s| {
                s.sources.iter().filter(|&&(from, to)| crate::shadow::lazy_has_any_in_range(from, to - from)).count()
            });
            if lazy > 0 {
                add(LAZY_FILLS, lazy as u64);
                add(LAZY_GATES, 1);
            }
        }
    }
    add(COUNTING_NS, began.elapsed().as_nanos() as u64);
}

/// The fence of the last flight ahead of the latest would-be gate, until the
/// relay takes it (0: none).
static ARMED: AtomicU64 = AtomicU64::new(0);
/// When the card passed a fence [`ARMED`] held: microseconds since
/// [`micros`]' base from bit [`FENCE_BITS`] on, the fence's low bits below.
static PASSED: AtomicU64 = AtomicU64::new(0);
/// The highest fence of a flight the relay has taken to land.
static TAKEN: AtomicU64 = AtomicU64::new(0);
const FENCE_BITS: u32 = 24;
const FENCE_MASK: u64 = (1 << FENCE_BITS) - 1;

/// Microseconds since the first ask.
fn micros() -> u64 {
    static BASE: OnceLock<std::time::Instant> = OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The thread that sees the card pass the fences [`probe`] arms, started on
/// the first.
fn prober() -> Option<&'static std::thread::Thread> {
    static PROBER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    PROBER
        .get_or_init(|| match std::thread::Builder::new().name("victory-fill-probe".into()).spawn(probe_thread) {
            Ok(thread) => Some(thread.thread().clone()),
            Err(e) => {
                tracing::warn!(error = %e, "no thread to see when the card passes a flight: the fill gate's relay times stay 0");
                None
            }
        })
        .as_ref()
}

/// A submission found blocked ([`dry_run`]) is about to wait: if a gate would
/// take it, when the card passes the last flight ahead of it, and when the
/// relay takes that flight, are noted. Called before the wait, outside the
/// dry run; atomics only, and a wake of the thread that sees the pass.
pub(super) fn probe(dry: &Dry) {
    let last = dry.last;
    if !dry.gates() || !relay() || last == 0 {
        return;
    }
    let Some(prober) = prober() else {
        return;
    };
    // The relay has it already: the time it took to get there is not known.
    if TAKEN.load(Ordering::SeqCst) >= last {
        add(BEING_LANDED, 1);
        return;
    }
    // The same flight is looked at already (no flight came between two
    // would-be gates): that look goes on.
    if ARMED.load(Ordering::SeqCst) == last {
        return;
    }
    if ARMED.swap(last, Ordering::SeqCst) != 0 {
        add(LOST, 1);
    }
    // The relay may have taken it between the look above and the arming.
    if TAKEN.load(Ordering::SeqCst) >= last {
        if ARMED.compare_exchange(last, 0, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
            add(BEING_LANDED, 1);
        }
        return;
    }
    prober.unpark();
}

/// Waits for the card to pass each fence [`probe`] arms, and notes when it
/// did. Above normal priority, so that it wakes soon after the pass (still,
/// the lag it gives is a lower bound).
fn probe_thread() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    let mut seen = 0;
    loop {
        let target = ARMED.load(Ordering::SeqCst);
        if target == 0 || target == seen {
            std::thread::park();
            continue;
        }
        seen = target;
        // SAFETY: the host's fence and this thread's event.
        let waited = unsafe {
            host.fence.SetEventOnCompletion(target, event).map(|()| {
                WaitForSingleObject(event, INFINITE);
            })
        };
        if waited.is_ok() {
            PASSED.store(micros() << FENCE_BITS | target & FENCE_MASK, Ordering::SeqCst);
        }
    }
}

/// What [`taking`] noted of an armed fence: when the card passed it, if that
/// was seen by then, and when the relay took it (microseconds, [`micros`]).
pub(super) struct Taken {
    passed: Option<u64>,
    taken: u64,
}

/// The relay takes the flights up to fence `last` to land them: the fence
/// [`probe`] armed, if it is among them, is disarmed and its times noted.
/// Atomics only.
pub(super) fn taking(last: u64) -> Option<Taken> {
    let before = TAKEN.fetch_max(last, Ordering::SeqCst);
    let armed = ARMED.load(Ordering::SeqCst);
    if armed == 0 || last < armed {
        return None;
    }
    if ARMED.compare_exchange(armed, 0, Ordering::SeqCst, Ordering::SeqCst).is_err() {
        return None;
    }
    if before >= armed {
        // An earlier batch had it, armed after its take: not this batch's.
        add(BEING_LANDED, 1);
        return None;
    }
    let taken = micros();
    let passed = PASSED.load(Ordering::SeqCst);
    Some(Taken { passed: (passed & FENCE_MASK == armed & FENCE_MASK).then_some(passed >> FENCE_BITS), taken })
}

/// The relay landed what it took with `probed` ([`taking`]).
pub(super) fn landed(probed: Option<Taken>) {
    let Some(Taken { passed, taken }) = probed else {
        return;
    };
    match passed {
        Some(passed) if passed <= taken => add(LAG_US, taken - passed),
        _ => add(SEEN_LATE, 1),
    }
    add(LAND_US, micros().saturating_sub(taken));
    add(MEASURED, 1);
}

/// The milliseconds the card may stand at a gate's wait, from when it passed
/// the last flight ahead of the gate with the relay's landing not moving,
/// before the watchdog does the gate itself (`VICTORY_FILL_GATE_MS`, 2000;
/// 100 at least).
fn limit() -> std::time::Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_FILL_GATE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2000).max(100)
    }))
}

/// How many limits the watchdog lets a landing that goes on take at most,
/// from the card passing the flights ahead of a gate ([`Gate::overdue`]).
const SLOW: u32 = 5;

/// What waits for a gate's turn or fills waits at most: longer than the
/// watchdog may take to do a gate itself, so that it is the watchdog that
/// does a stuck gate (in its order, and counted), not the waiter.
fn bound(limit: std::time::Duration) -> std::time::Duration {
    limit * (SLOW + 2)
}

/// The switches the gate needs ([`refusal`]).
#[derive(Clone, Copy)]
struct Switches {
    /// `VICTORY_GPU_TIMING`: every submission is waited for on its own.
    timing: bool,
    relay: bool,
    /// The relay's second stage.
    exact: bool,
    /// The late wait at its second stage or later: flights' writes are
    /// merged beside the title's (`VICTORY_LATE_WAIT` 2 or more, or unset).
    late_exact: bool,
    /// The relay's fetches on the card's copy queue.
    copy: bool,
    card_steps: u32,
    /// `VICTORY_LAZY_COPYBACK=1`.
    lazy: bool,
    /// `VICTORY_LAZY_COPY_QUEUE=1`: lazy read-backs never stand behind a
    /// gate's wait ([`lazy_behind`]).
    lazy_queue: bool,
}

impl Switches {
    fn now() -> Switches {
        Switches {
            timing: std::env::var_os("VICTORY_GPU_TIMING").is_some(),
            relay: relay(),
            exact: relay_exact(),
            late_exact: late_exact(),
            copy: relay_copy(),
            card_steps: card_steps::stage(),
            lazy: crate::shadow::lazy_copyback(),
            lazy_queue: crate::shadow::lazy_copy_queue(),
        }
    }
}

/// Why the gate cannot be on with these switches, if so. It needs flights
/// (no timing run); the relay at its second stage (the relay does the fills,
/// and only the second stage waits for the flights that declared what is
/// read, which is what a gate stands for); the late wait at its second stage
/// or later (the gate's cost is the merges beside flights' writes, with the
/// 4,096-run budget, not a settle for every refresh under them); the relay's
/// fetches on the card's copy queue (on the drawing queue they would stand
/// behind the gate's wait, which only the relay signals: a hang); no steps
/// given to the card (those leave steps out by the same places); and lazy
/// copy-back off, or its read-backs kept off the drawing queue while the card
/// may stand at a gate's wait (`VICTORY_LAZY_COPY_QUEUE=1`, [`lazy_behind`]):
/// else they go to the drawing queue and wait there, so a title thread or
/// the relay flushing any lazily held page while the queue stands at a
/// gate's wait would wait for the gate, and the relay standing for one (by
/// the lazy table's lock or a page being flushed) could not do the gate (V1
/// of the gate's review).
fn refusal(s: Switches) -> Option<&'static str> {
    if s.timing {
        Some(
            "VICTORY_GPU_TIMING waits for every submission, and there are no flights to gate behind",
        )
    } else if !s.relay {
        Some("the relay is off, and nothing would do the fills (VICTORY_RELAY=2 is needed)")
    } else if !s.exact {
        Some("the relay is at its first stage (VICTORY_RELAY=2 is needed)")
    } else if !s.late_exact {
        Some(
            "flights' writes are not merged beside the title's at this stage of the late wait, so gated submissions would \
             settle for every refresh under them (VICTORY_LATE_WAIT=2 or more, or unset, is needed)",
        )
    } else if !s.copy {
        Some("the relay fetches on the drawing queue, behind the gate's wait (VICTORY_RELAY_COPY=1 is needed)")
    } else if s.card_steps > 0 {
        Some("steps are given to the card, which leave steps out by the same places (VICTORY_CARD_STEPS=0 is needed)")
    } else if s.lazy && !s.lazy_queue {
        Some(
            "lazy copy-back is on, whose read-backs wait on the drawing queue, which stands at a gate's wait \
             (VICTORY_LAZY_COPYBACK=0, or VICTORY_LAZY_COPY_QUEUE=1, is needed)",
        )
    } else {
        None
    }
}

/// Whether `VICTORY_FILL_GATE=1` is set, whatever the other switches say.
fn switch_set() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| crate::switch::on("VICTORY_FILL_GATE"))
}

/// Why the gate is off although it was asked for, for its line: kept by
/// [`asked`] and [`start`].
static OFF: OnceLock<&'static str> = OnceLock::new();

/// Whether `VICTORY_FILL_GATE=1` asks for the gate and the switches allow
/// it; if they do not, said once, with why ([`refusal`]).
pub(super) fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        if !switch_set() {
            return false;
        }
        match refusal(Switches::now()) {
            Some(why) => {
                let _ = OFF.set(why);
                tracing::warn!("VICTORY_FILL_GATE=1 is refused, fills wait for flights as before: {why}");
                false
            }
            None => true,
        }
    })
}

/// The fences of the gates ([`start`]): the one the drawing queue waits on
/// for a gate's value, which the CPU signals; the one the drawing queue
/// signals right behind that wait, which says when the card went on past it
/// (the card's hold, measured by the watchdog); and, with lazy read-backs off
/// the drawing queue ([`lazy_marks`]), the one it signals right ahead of the
/// wait, which says when the card has done everything ahead of the gate (made
/// only then: without them the gate starts as it did before them).
#[derive(Clone)]
struct Fences {
    gate: ID3D12Fence,
    resume: ID3D12Fence,
    ahead: Option<ID3D12Fence>,
}

// SAFETY: fences (free-threaded).
unsafe impl Send for Fences {}
// SAFETY: as above.
unsafe impl Sync for Fences {}

/// What the watchdog watches with: the fences, and an event of its own for
/// each (the card passing the flights ahead, the card going on).
struct Watched {
    fences: Fences,
    passing: HANDLE,
    resuming: HANDLE,
}

// SAFETY: fences, and events used by the watchdog's thread alone.
unsafe impl Send for Watched {}

/// Set once by [`start`]: `None` if the gate stays off.
static READY: OnceLock<Option<Fences>> = OnceLock::new();

/// The watchdog's thread ([`watchdog`]), woken when a gate's wait is queued.
static WATCHDOG: OnceLock<std::thread::Thread> = OnceLock::new();

/// The relay's thread starts, with its fetch made now and not at its first
/// landing (V2 of the gate's review); `copy_queue` says whether the fetch has
/// the card's copy queue. The gate is on from here if it was asked for, the
/// fetch has that queue, and our fences and the watchdog could be made. Else
/// it stays off, said once, and fills wait as before: the fetch never falls
/// back to the drawing queue under a gate.
pub(super) fn start(device: &ID3D12Device, copy_queue: bool) {
    if !asked() || READY.get().is_some() {
        return;
    }
    let off = |why: &'static str| {
        let _ = OFF.set(why);
        None
    };
    let made = (|| {
        if !copy_queue {
            tracing::warn!(
                "VICTORY_FILL_GATE=1 stays off, fills wait for flights as before: the relay's copy queue could not be made, and its \
                 fetches would stand behind the gate's wait on the drawing queue"
            );
            return off("the relay's copy queue could not be made");
        }
        // SAFETY: plain object creation.
        let made = unsafe {
            device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .and_then(|gate| {
                    Ok(Fences {
                        gate,
                        resume: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                        ahead: if lazy_marks() {
                            Some(device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?)
                        } else {
                            None
                        },
                    })
                })
        };
        let fences = match made {
            Ok(fences) => fences,
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_FILL_GATE=1 stays off, fills wait for flights as before: no fences for the gates");
                return off("no fences for the gates");
            }
        };
        // SAFETY: plain events of our own.
        let events = unsafe {
            (
                CreateEventW(None, false, false, None),
                CreateEventW(None, false, false, None),
            )
        };
        let (Ok(passing), Ok(resuming)) = events else {
            tracing::warn!(
                "VICTORY_FILL_GATE=1 stays off, fills wait for flights as before: no events for the watchdog"
            );
            return off("no events for the watchdog");
        };
        let watched = Watched {
            fences: fences.clone(),
            passing,
            resuming,
        };
        match std::thread::Builder::new()
            .name("victory-fill-gate".into())
            .spawn(move || watchdog(watched))
        {
            Ok(thread) => {
                let _ = WATCHDOG.set(thread.thread().clone());
            }
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_FILL_GATE=1 stays off, fills wait for flights as before: no thread for the watchdog");
                return off("no thread for the watchdog");
            }
        }
        tracing::info!(
            limit_ms = limit().as_millis() as u64,
            "fill gate on (VICTORY_FILL_GATE=1): fills of upload memory that flights in the air may write are done by the relay once \
             those flights have landed, and the drawing queue waits for them on a fence of ours; the submitting thread does not stand"
        );
        Some(fences)
    })();
    let _ = READY.set(made);
}

/// Whether the gate is on: asked for, allowed, and started by the relay.
pub(super) fn on() -> bool {
    asked() && READY.get().is_some_and(Option::is_some)
}

fn fences() -> Option<&'static Fences> {
    READY.get()?.as_ref()
}

/// A gate's fills: nobody has taken them, someone is at them, they are done.
const FREE: u8 = 0;
const FILLING: u8 = 1;
const FILLED: u8 = 2;

/// What waits for gates (their turns, their fills) is told by: a lock and
/// a word told under it, so that a waiter who looks under the lock cannot
/// miss a change (V3 of the gate's review). The line's lock and its landed
/// word for the gates ([`GATE_STATE`]); a test's own in the tests.
trait Bell: Sync {
    /// Makes `change` under the lock, then tells every waiter.
    fn ring(&self, change: &mut dyn FnMut());
    /// Waits until `done`, looked at under the lock, for at most `limit`;
    /// whether it is.
    fn wait_until(&self, done: &dyn Fn() -> bool, limit: std::time::Duration) -> bool;
}

/// A [`Bell`] of a lock and a word.
struct Rung<T: 'static>(&'static Mutex<T>, &'static std::sync::Condvar);

impl<T: Send> Bell for Rung<T> {
    fn ring(&self, change: &mut dyn FnMut()) {
        let _held = self.0.lock().unwrap_or_else(|e| e.into_inner());
        change();
        self.1.notify_all();
    }

    fn wait_until(&self, done: &dyn Fn() -> bool, limit: std::time::Duration) -> bool {
        if done() {
            return true;
        }
        let began = std::time::Instant::now();
        let mut held = self.0.lock().unwrap_or_else(|e| e.into_inner());
        while !done() {
            let left = limit.saturating_sub(began.elapsed());
            if left.is_zero() {
                return false;
            }
            held = self
                .1
                .wait_timeout(held, left.min(std::time::Duration::from_millis(50)))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }
}

/// The values of gates done (signalled, or given up before they were sent),
/// as the highest below which every value is done: a value done ahead of its
/// turn waits in `ahead` until the ones before it are (it can be only one
/// given up). So "done" never says a gate is done that is not, and it never
/// goes back.
struct Turns {
    done: AtomicU64,
    ahead: Mutex<Vec<u64>>,
}

impl Turns {
    const fn new() -> Turns {
        Turns {
            done: AtomicU64::new(0),
            ahead: Mutex::new(Vec::new()),
        }
    }

    fn get(&self) -> u64 {
        self.done.load(Ordering::Acquire)
    }

    /// Waits, for at most `limit`, until `value` is done; whether it is.
    fn wait(&self, value: u64, bell: &dyn Bell, limit: std::time::Duration) -> bool {
        bell.wait_until(&|| self.get() >= value, limit)
    }

    /// `value` is done: stored and told under the bell's lock.
    fn mark(&self, value: u64, bell: &dyn Bell) {
        bell.ring(&mut || {
            let mut ahead = self.ahead.lock().unwrap_or_else(|e| e.into_inner());
            let mut done = self.done.load(Ordering::Acquire);
            if value > done {
                ahead.push(value);
                ahead.sort_unstable();
                ahead.dedup();
                while ahead.first() == Some(&(done + 1)) {
                    ahead.remove(0);
                    done += 1;
                }
                self.done.store(done, Ordering::Release);
            }
        });
    }
}

/// The gates not signalled yet, in value order, and how many.
struct Registry {
    gates: Mutex<Vec<Arc<Gate>>>,
    count: AtomicUsize,
}

impl Registry {
    const fn new() -> Registry {
        Registry {
            gates: Mutex::new(Vec::new()),
            count: AtomicUsize::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Arc<Gate>>> {
        self.gates.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn add(&self, gate: Arc<Gate>) {
        let mut gates = self.lock();
        gates.push(gate);
        self.count.store(gates.len(), Ordering::Release);
    }

    fn remove(&self, gate: &Gate) {
        let mut gates = self.lock();
        gates.retain(|g| !std::ptr::eq(&**g, gate));
        self.count.store(gates.len(), Ordering::Release);
    }

    fn empty(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }
}

/// What the gates share: those pending, the values done, the gates whose
/// wait is on the queue (in value order, until the watchdog has seen the card
/// go on past them), the last value given, what waiters are told by, and the
/// limit. [`GATE_STATE`]; a test's own in the tests.
struct Gates {
    pending: Registry,
    done: Turns,
    sent: Mutex<std::collections::VecDeque<Arc<Gate>>>,
    next: AtomicU64,
    bell: &'static dyn Bell,
    limit: fn() -> std::time::Duration,
}

impl Gates {
    const fn new(bell: &'static dyn Bell, limit: fn() -> std::time::Duration) -> Gates {
        Gates {
            pending: Registry::new(),
            done: Turns::new(),
            sent: Mutex::new(std::collections::VecDeque::new()),
            next: AtomicU64::new(0),
            bell,
            limit,
        }
    }
}

/// The line's lock and its landed word: a waiter for landings that looks
/// under the lock sees a gate's turn too (V3).
static LINE_BELL: Rung<Line> = Rung(&LINE, &LINE_LANDED);

/// The gates' shared state.
static GATE_STATE: Gates = Gates::new(&LINE_BELL, limit);

/// The relay's landing has moved on: bumped at each stage of a landing, at
/// each job of its merges and at each thing of the line it does
/// ([`landing_moves`]). The watchdog does a gate only once this has not moved
/// for the limit ([`Gate::overdue`]).
static PROGRESS: AtomicU64 = AtomicU64::new(0);

/// The relay's landing moves on ([`PROGRESS`]).
pub(super) fn landing_moves() {
    PROGRESS.fetch_add(1, Ordering::Relaxed);
}

/// [`PROGRESS`] now, never 0 ([`Gate::gave_up`]).
fn progress_mark() -> u64 {
    PROGRESS.load(Ordering::Relaxed).wrapping_add(1).max(1)
}

/// The fills of upload memory held back from one submission, until the
/// relay meets the gate in the line ([`Gate::run`]), and the value the
/// drawing queue waits for on our fence ahead of the submission's lists.
pub(super) struct Gate {
    value: u64,
    /// The value on the host's fence behind the last flight ahead of it.
    ahead: u64,
    /// Upload memory, title memory, bytes; in step order. With
    /// [`copies_on`] also the title buffer copies it does (title memory,
    /// title memory, bytes), at the places `copies` names.
    fills: Vec<(usize, usize, usize)>,
    /// Their sources, in order and joined (with the copies' destinations).
    sources: Vec<(usize, usize)>,
    /// The places of the copies in `fills`, ascending, and their
    /// destinations, in order and joined ([`Gate::with_copies`]).
    copies: Vec<usize>,
    dsts: Vec<(usize, usize)>,
    /// Its wait is on the queue.
    sent: AtomicBool,
    /// A signal of the resume fence follows its wait on the queue.
    resume: AtomicBool,
    /// [`FREE`], [`FILLING`], [`FILLED`].
    state: AtomicU8,
    /// Its title buffer copies are done (from the start if it has none).
    /// They are done with the fills, in step order, when the flights ahead
    /// have merged; done by another before the relay met the gate, the fills
    /// are done without them and they are `owed`, done by the relay when it
    /// meets the gate, or by the one at the fills if the relay met it
    /// meanwhile ([`Gate::fill`], [`Gate::after_fills`]). Told not done as
    /// soon as that is known, before the fills: a signal meanwhile keeps the
    /// gate pending ([`Gate::settle`]).
    copied: AtomicBool,
    owed: AtomicBool,
    /// Signalled, or given up before it was sent.
    signalled: AtomicBool,
    /// When the relay took it to land ([`micros`]; 0: not yet).
    took: AtomicU64,
    /// When the relay met it in the line: every flight ahead of it had
    /// landed and merged (0: not yet).
    reached: AtomicU64,
    /// The relay (or [`in_place`]) met it and gave its bounded wait for
    /// another at the fills up ([`Gate::wait_filled`]): then the copies owed
    /// are the filler's to do ([`Gate::after_fills`]). [`PROGRESS`] when it
    /// gave up, plus one (0: it did not).
    gave_up: AtomicU64,
    /// When the watchdog saw the card past `ahead` (0: not yet).
    passed: AtomicU64,
    /// The relay's [`PROGRESS`] the watchdog saw last ([`NOT_LOOKED`]
    /// before), and when it saw it move.
    progress: AtomicU64,
    moved: AtomicU64,
}

/// [`Gate::progress`] before the watchdog's first look.
const NOT_LOOKED: u64 = u64::MAX;

#[cfg(test)]
thread_local! {
    /// A test's look in [`Gate::fill`] on this thread, once it is known
    /// whether the copies are done with the fills, before the fills.
    static AT_FILLS: RefCell<Option<Box<dyn Fn(bool)>>> = const { RefCell::new(None) };
    /// A test's look in [`Gate::fill`] on this thread once the fills are done
    /// (and owed told), before `FILLED` is rung.
    static AT_FILLED: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
    /// A test's look in [`Gate::after_fills`] on this thread when it is about
    /// to do the copies owed itself.
    static AT_HANDING: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
}

impl Gate {
    fn new(value: u64, ahead: u64, fills: Vec<(usize, usize, usize)>, sources: Vec<(usize, usize)>) -> Gate {
        Gate {
            value,
            ahead,
            fills,
            sources,
            copies: Vec::new(),
            dsts: Vec::new(),
            sent: AtomicBool::new(false),
            resume: AtomicBool::new(false),
            state: AtomicU8::new(FREE),
            copied: AtomicBool::new(true),
            owed: AtomicBool::new(false),
            signalled: AtomicBool::new(false),
            took: AtomicU64::new(0),
            reached: AtomicU64::new(0),
            gave_up: AtomicU64::new(0),
            passed: AtomicU64::new(0),
            progress: AtomicU64::new(NOT_LOOKED),
            moved: AtomicU64::new(0),
        }
    }

    /// Does the fills unless someone is at them or did them; whether this
    /// call did. Done is told by `bell` (G1 waits for it, [`keep_behind`]).
    ///
    /// The fills are CPU copies of title memory into upload memory
    /// (`copy_mapped`). With lazy copy-back off such a copy flushes nothing
    /// and asks no queue: it takes no lock of ours and ends. With it on (and
    /// its read-backs off the drawing queue, which the gate needs then,
    /// [`refusal`]) no gated source is held back lazily ([`Sources`], and
    /// [`Refused::LAZY`]), and a read-back there would not wait for the gate
    /// ([`lazy_behind`]). Right before them it is looked whether a page of the
    /// sources is held back lazily, which should not be; it would be counted
    /// and said.
    ///
    /// With title buffer copies among them ([`copies_on`]), `merged` (asked
    /// once the fills are taken) says whether the flights ahead have landed
    /// and merged: then the copies are done with the fills, in step order.
    /// If not (the watchdog, or a later gate's signal past its bound, did the
    /// gate before the relay met it) only the fills are done, and the copies
    /// are owed: done by the relay once it has merged those flights
    /// ([`Gate::run`]). Done before, a copy would read a source, or be
    /// overwritten in its destination, by what they merge after it, and
    /// never be done again. The card is let go on without them, as for a
    /// gate done early: the steps of its submission that read or write their
    /// memory kept the old wait ([`copies_kept`]), but its draws read the
    /// destinations when the card runs them (the only copies a gate takes
    /// are into memory whose shaders' side is the PC's, [`Kept::Carded`]),
    /// so they, and those of submissions the card reaches before the relay
    /// meets the gate, may read the old bytes there. Later CPU readers and
    /// writers wait for the copies ([`Gate::done`]). A fill behind a copy
    /// reads what was there before it: the stale bytes of a gate done early,
    /// as for any of its fills.
    fn fill(&self, bell: &dyn Bell, merged: &dyn Fn() -> bool) -> bool {
        if self.state.compare_exchange(FREE, FILLING, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return false;
        }
        let with_copies = self.copies.is_empty() || merged();
        if !with_copies {
            // Before the fills: whoever signals meanwhile keeps the gate
            // pending ([`Gate::settle`]).
            self.copied.store(false, Ordering::SeqCst);
        }
        #[cfg(test)]
        AT_FILLS.with_borrow(|hook| {
            if let Some(hook) = hook {
                hook(with_copies);
            }
        });
        if lazily_held_now(&self.sources) {
            add_gate(G_HELD_AT_FILLS, 1);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(value = self.value, "a gated fill's source is held back lazily at the fills, which should not be (said once)");
            });
        }
        let (mut bytes, mut copied, mut copy_time) = (0, 0, std::time::Duration::ZERO);
        let mut copies = self.copies.iter().peekable();
        for (i, &(dst, src, len)) in self.fills.iter().enumerate() {
            if copies.next_if_eq(&&i).is_some() {
                if with_copies {
                    let began = std::time::Instant::now();
                    title_copy(dst, src, len);
                    copy_time += began.elapsed();
                    copied += len as u64;
                }
            } else {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
                bytes += len as u64;
            }
        }
        // Upload memory is write-combined: the fills' last stores are drained
        // (a full fence) before anything can tell the card to read them.
        std::sync::atomic::fence(Ordering::SeqCst);
        if !with_copies {
            self.owed.store(true, Ordering::SeqCst);
        }
        #[cfg(test)]
        AT_FILLED.with_borrow(|hook| {
            if let Some(hook) = hook {
                hook();
            }
        });
        bell.ring(&mut || self.state.store(FILLED, Ordering::SeqCst));
        add_gate(G_FILLS, (self.fills.len() - self.copies.len()) as u64);
        add_gate(G_BYTES, bytes);
        if with_copies {
            add_gate(G_COPIES, self.copies.len() as u64);
            add_gate(G_COPY_BYTES, copied);
            add_gate(G_COPY_US, copy_time.as_micros() as u64);
        } else {
            add_gate(G_COPY_OWED, self.copies.len() as u64);
        }
        true
    }

    /// The relay, having merged the flights ahead (or the one at the fills,
    /// once the relay has, [`Gate::after_fills`]): the title buffer copies
    /// owed ([`Gate::fill`]), in step order, then they are told done, and a
    /// gate signalled meanwhile is no longer pending (it stays so until its
    /// copies are done: a later write of their memory, or read of their
    /// destinations, finds it there and waits, [`Gate::settle`]). Whether
    /// this call did them (one call does).
    fn copy_owed(&self, gates: &Gates) -> bool {
        if !self.owed.swap(false, Ordering::SeqCst) {
            return false;
        }
        let began = std::time::Instant::now();
        let mut copied = 0;
        for &i in &self.copies {
            let (dst, src, len) = self.fills[i];
            title_copy(dst, src, len);
            copied += len as u64;
        }
        gates
            .bell
            .ring(&mut || self.copied.store(true, Ordering::SeqCst));
        self.settle(gates);
        add_gate(G_COPIES, self.copies.len() as u64);
        add_gate(G_COPY_BYTES, copied);
        add_gate(G_COPY_US, began.elapsed().as_micros() as u64);
        true
    }

    /// This thread did the fills ([`Gate::fill`] returned true). If it did
    /// them without the copies and the relay has met the gate meanwhile and
    /// given its bounded wait for the fills up ([`Gate::gave_up`],
    /// [`Gate::wait_filled`]: it went on, or goes on, before they were owed),
    /// the copies are this thread's to do now: the relay marks the gate met
    /// only once the flights ahead have merged. Else the relay finds them
    /// owed when it meets the gate, or once its wait sees the fills done, and
    /// does them before it signals. (`owed` is stored before `gave_up` is
    /// asked here, and `gave_up` before the relay asks `owed`: one of the two
    /// sees the other.) A copy done here after the relay's landing moved on
    /// may land after the title was told of it, over a CPU write of the
    /// title's to its destination since: counted apart. Then the gate leaves
    /// the pending ones if it is signalled and done ([`Gate::settle`]).
    fn after_fills(&self, gates: &Gates) {
        let gave_up = self.gave_up.load(Ordering::SeqCst);
        if self.owed.load(Ordering::SeqCst) && gave_up != 0 && {
            #[cfg(test)]
            AT_HANDING.with_borrow(|hook| {
                if let Some(hook) = hook {
                    hook();
                }
            });
            self.copy_owed(gates)
        } {
            add_gate(G_COPY_HANDED, 1);
            if progress_mark() != gave_up {
                add_gate(G_COPY_AFTER_TOLD, 1);
            }
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    value = self.value,
                    "a gate's buffer copies were done by the thread at its fills: the relay met the gate and went on \
                     before they were owed to it (said once; counted on the gate's line)"
                );
            });
        }
        self.settle(gates);
    }

    /// The gate leaves the pending ones once it is signalled, no one is at
    /// its fills (they are done: a signal comes only after them, or after a
    /// bounded wait for another at them, [`Gate::wait_filled`]) and its
    /// copies are done (asked by each of the three after its own part: the
    /// last of them sees the other two).
    fn settle(&self, gates: &Gates) {
        if self.signalled.load(Ordering::SeqCst)
            && self.state.load(Ordering::SeqCst) != FILLING
            && self.copied.load(Ordering::SeqCst)
        {
            gates.pending.remove(self);
        }
    }

    /// Its fills are done, and its title buffer copies: what a later
    /// writer of their memory, or reader of the copies' destinations, waits
    /// for ([`keep_behind`], [`keep_reads_behind`], [`keep_behind_remap`]).
    fn done(&self) -> bool {
        self.state.load(Ordering::Acquire) == FILLED && self.copied.load(Ordering::Acquire)
    }

    /// With [`copies_on`]: the places in [`Gate::fills`] of the title
    /// buffer copies it does, ascending, and their destinations (in order,
    /// joined), which count as written by flights until it has done them.
    fn with_copies(mut self, copies: Vec<usize>, dsts: Vec<(usize, usize)>) -> Gate {
        self.copies = copies;
        self.dsts = dsts;
        self
    }

    /// The destinations of the title buffer copies it does ([`copies_on`]),
    /// in order and joined: flights' writes until the relay has met the gate
    /// in the line (`Line::written`).
    pub(super) fn copy_dsts(&self) -> &[(usize, usize)] {
        &self.dsts
    }

    /// Waits while another thread is at the fills ([`Gate::fill`]): CPU
    /// copies, which end; with title buffer copies among them
    /// ([`copies_on`]) those take locks of ours (the lazy table, the
    /// journal, the copies in the card's memory) and may wait. So the wait
    /// is then bounded ([`bound`] of `limit`): past it, counted and said, the
    /// caller goes on and signals, and the card may read fills still being
    /// written (stale bytes in one submission, as for a gate done early,
    /// beat a title that hangs). The gate stays pending until they are done,
    /// and copies owed meanwhile are done by the one at the fills
    /// ([`Gate::after_fills`]). Else the gate is never signalled before.
    /// Whether it gave up.
    fn wait_filled(&self, limit: std::time::Duration) -> bool {
        let began = std::time::Instant::now();
        let most = bound(limit);
        let mut said = false;
        // Bounded with `copies_on()`, as before, and for a gate with copies
        // (a test's, without the switch).
        let bounded = copies_on() || !self.copies.is_empty();
        while self.state.load(Ordering::Acquire) == FILLING {
            if !said && began.elapsed() >= limit {
                said = true;
                tracing::warn!(
                    value = self.value,
                    "a gate's fills have taken past the limit: its signal waits for them"
                );
            }
            if bounded && began.elapsed() >= most {
                add_gate(G_FILL_LATE, 1);
                tracing::warn!(
                    value = self.value,
                    "a gate's fills were not done within the bound: it is signalled anyway, and the card may read fills \
                     still being written"
                );
                return true;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        false
    }

    /// The gate is met behind the flights ahead, merged (the relay, or
    /// [`in_place`] once they landed): it is marked met, then its fills with
    /// the copies; or, if another is at them or did them, a wait for them and
    /// the copies owed. A wait given up hands the copies to the one at the
    /// fills ([`Gate::gave_up`], told before `owed` is asked here). When it
    /// was met.
    fn meet(&self, gates: &Gates) -> u64 {
        let reached = micros().max(1);
        self.reached.store(reached, Ordering::SeqCst);
        if self.fill(gates.bell, &|| true) {
            self.after_fills(gates);
        } else if self.wait_filled((gates.limit)()) {
            self.gave_up.store(progress_mark(), Ordering::SeqCst);
        }
        // Done without the copies before the gate was met: they are done now,
        // behind the flights ahead merged (unless the one at the fills owes
        // them still: then it does them).
        self.copy_owed(gates);
        reached
    }

    /// Whether any of `ranges` (start, end; any order) overlaps what the
    /// gate's fills read or its title buffer copies write ([`early`]).
    pub(super) fn touches(&self, ranges: &[(usize, usize)]) -> bool {
        self.sources
            .iter()
            .chain(&self.dsts)
            .any(|&(a, b)| ranges.iter().any(|&(c, d)| a < d && c < b))
    }

    /// The relay meets the gate in the line (`Host::relay_land`): every
    /// flight ahead of it has landed and merged, so title memory holds what
    /// the fills would have read after the wait. The fills, then the signal,
    /// and the card goes on.
    pub(super) fn run(&self) {
        self.run_in(&GATE_STATE);
    }

    fn run_in(&self, gates: &Gates) {
        self.run_with(gates, &signal_fence);
    }

    /// [`Gate::run_in`], with `tell` signalling a value.
    fn run_with(&self, gates: &Gates, tell: &dyn Fn(u64)) {
        // The watchdog may be at the fills, or have done them.
        let reached = self.meet(gates);
        if self.signal_with(gates, tell) {
            add_gate(G_RUN, 1);
            let took = self.took.load(Ordering::Acquire);
            if took > 0 {
                add_gate(G_TAKE_US, reached.saturating_sub(took));
            }
            add_gate(G_FILL_US, micros().saturating_sub(reached));
        }
    }

    /// The gate is done by another than the relay: the watchdog (the card
    /// has stood at the wait past the limit with the landing ahead stalled),
    /// or a later gate's signal that waited past its bound for the gates
    /// before it. The fills unless someone is at them (then they are waited
    /// for), and the signal. If the relay had not met the gate in the line,
    /// the flights ahead of it may not have merged, and the fills may read
    /// old bytes: counted and said. Stale bytes in one submission beat a
    /// title that hangs. Its title buffer copies are then left for the relay
    /// ([`Gate::fill`]).
    fn release(&self, gates: &Gates, tell: &dyn Fn(u64)) {
        if self.reached.load(Ordering::Acquire) == 0 {
            add_gate(G_UNMERGED, 1);
            tracing::warn!(
                value = self.value,
                "a gate is done before the relay met it in the line: the flights ahead of it may not have merged, and its \
                 fills may read old bytes"
            );
        }
        // Asked once the fills are taken: the relay marks the gate met
        // before it takes them.
        if self.fill(gates.bell, &|| self.reached.load(Ordering::SeqCst) != 0) {
            self.after_fills(gates);
        } else {
            self.wait_filled((gates.limit)());
        }
        self.signal_with(gates, tell);
    }

    /// Signals the gate's value on our fence from the CPU, once; whether
    /// this call did.
    fn signal(&self, gates: &Gates) -> bool {
        self.signal_with(gates, &signal_fence)
    }

    /// [`Gate::signal`], with `tell` signalling a value. Only after every
    /// value before it is done (V3 of the gate's review: the fence only goes
    /// up, and a value signalled early would meet an earlier gate's wait
    /// with its fills not done). That is waited for at most [`bound`],
    /// longer than the watchdog takes to do a stuck gate; past it the gates
    /// before are done here, in order, before this one: never signalled
    /// ahead of them. Then the value is done, told under the bell's lock,
    /// and the gate is no longer pending, unless its fills are still being
    /// done by another (a bounded wait gave up) or its title buffer copies
    /// are owed ([`Gate::settle`]: the one that finishes them takes it out).
    fn signal_with(&self, gates: &Gates, tell: &dyn Fn(u64)) -> bool {
        if self.signalled.swap(true, Ordering::SeqCst) {
            return false;
        }
        if !gates
            .done
            .wait(self.value - 1, gates.bell, bound((gates.limit)()))
        {
            add_gate(G_ORDER_LATE, 1);
            tracing::warn!(
                value = self.value,
                "a gate's signal waited past its bound for the gates before it: those are done first, in order"
            );
            let before: Vec<Arc<Gate>> = gates
                .pending
                .lock()
                .iter()
                .filter(|g| g.value < self.value)
                .cloned()
                .collect();
            for gate in before {
                gate.release(gates, tell);
            }
            // A gate before this one that another thread is signalling now was
            // skipped above (its signal was taken): wait for it, bounded, so
            // this value is never signalled while one below is still in
            // flight.
            if !gates.done.wait(self.value - 1, gates.bell, (gates.limit)()) {
                tracing::warn!(
                    value = self.value,
                    "a gate's signal still found a gate before it in flight after doing them: signalled anyway, the fence only goes up"
                );
            }
        }
        tell(self.value);
        gates.done.mark(self.value, gates.bell);
        self.settle(gates);
        true
    }

    /// The watchdog's look, with the host's fence at `completed`, at `now`
    /// ([`micros`]) and the relay's landing at `progress` ([`PROGRESS`]):
    /// whether the gate is overdue. Its clock starts when the card has
    /// passed the last flight ahead (V3: from then on the card stands for
    /// the gate alone; from the submission it would count the card's own
    /// queue ahead, and the watchdog would do the fills before the flights
    /// ahead had landed). It starts again whenever the landing has moved
    /// since the last look: a landing that goes on slowly is let finish,
    /// since the fills would read title memory it is still merging. A stall
    /// is what makes the gate overdue (nothing moved for `limit_us`), or at
    /// most [`SLOW`] limits from the pass.
    fn overdue(&self, completed: u64, now: u64, progress: u64, limit_us: u64) -> bool {
        if completed >= self.ahead {
            let _ = self.passed.compare_exchange(0, now.max(1), Ordering::AcqRel, Ordering::Acquire);
        }
        let passed = self.passed.load(Ordering::Acquire);
        if passed == 0 {
            return false;
        }
        let before = self.progress.swap(progress, Ordering::AcqRel);
        if before != NOT_LOOKED && before != progress {
            self.moved.store(now, Ordering::Release);
        }
        let since = passed.max(self.moved.load(Ordering::Acquire));
        now.saturating_sub(since) >= limit_us
            || now.saturating_sub(passed) >= u64::from(SLOW) * limit_us
    }
}

/// The highest value signalled on our fence from the CPU; held while a
/// signal is made, so CPU signals happen one at a time.
static SIGNALLED: Mutex<u64> = Mutex::new(0);

/// Signals `value` on our fence from the CPU, unless the fence is there
/// already: it never goes back. The check and the signal are one step under
/// [`SIGNALLED`]: with only the fence's completed value checked, two threads
/// (the relay and a gate done in place past its bound) could pass the check
/// for v and v - 1 and signal them in the other order, moving a CPU-signalled
/// fence down (the deadlock re-review's remaining finding).
fn signal_fence(value: u64) {
    let Some(fences) = fences() else {
        return;
    };
    let mut high = SIGNALLED.lock().unwrap_or_else(|e| e.into_inner());
    if *high >= value {
        return;
    }
    // SAFETY: our fence.
    unsafe {
        if fences.gate.GetCompletedValue() >= value {
            *high = value;
            return;
        }
        if let Err(e) = fences.gate.Signal(value) {
            fail(format_args!(
                "the fill gate's fence could not be signalled ({e}, VICTORY_FILL_GATE=1): the card would wait for it for ever"
            ));
        }
    }
    *high = value;
}

/// A title buffer copy a gate does ([`copies_on`]), as the submission's steps
/// do one on the CPU (`Host::run_deferred`): into title memory (lazily held
/// pages are flushed first), the journal told, and the host copies' sides on
/// the card sent anew where they may hold another value. (A copy into a
/// shader-visible descriptor heap is not gated, [`copies_kept`].)
fn title_copy(dst: usize, src: usize, len: usize) {
    copy_mapped(dst as *mut u8, src as *const u8, len, true);
    crate::watch::wrote(dst, len);
    if send::own() {
        crate::shadow::send_copied(dst, len);
    }
}

/// Whether a page of `ranges` is held back lazily now: the filter, then each
/// page it names asked of the lazy table.
fn lazily_held_now(ranges: &[(usize, usize)]) -> bool {
    const PAGE: usize = 64 << 10;
    lazily_held(ranges)
        && ranges.iter().any(|&(from, to)| (from / PAGE..to.div_ceil(PAGE)).any(crate::shadow::is_lazy_deferred_page))
}

/// The pending gates' sources, held: what arms title pages lazily
/// (`Shadow::try_defer_piece`) asks them, and keeps them held until it has
/// reserved the page, which the lazy filter sees from then on.
pub(crate) struct Sources(std::sync::MutexGuard<'static, Vec<Arc<Gate>>>);

impl Sources {
    /// Whether `[from, to)` touches a pending gate's sources: such a page is
    /// copied back at once, not armed (V1 (a) of the gate's review: the relay
    /// doing the fill would otherwise read it back on the drawing queue, which
    /// the gate holds).
    pub(crate) fn overlap(&self, from: usize, to: usize) -> bool {
        overlaps(&self.0, from, to)
    }
}

/// Whether `[from, to)` touches the sources of one of `gates`.
fn overlaps(gates: &[Arc<Gate>], from: usize, to: usize) -> bool {
    gates.iter().any(|g| touches(&g.sources, from, to))
}

/// With the gate asked for: the pending gates' sources ([`Sources`]). A gate
/// registers its sources before it looks at the lazy filter ([`hold_back`]),
/// and what arms a page looks at them with the page's reservation under the
/// same lock, so that the two cannot cross. (A guard only: the gate is
/// refused with lazy copy-back on, and nothing is armed without it.)
pub(crate) fn gate_sources() -> Option<Sources> {
    asked().then(|| Sources(GATE_STATE.pending.lock()))
}

/// Registers `gate` as pending, then asks `held` of its sources, and takes
/// it out again if they are held. Whether the gate stands.
fn register_then_look(pending: &Registry, gate: &Arc<Gate>, held: impl Fn(&[(usize, usize)]) -> bool) -> bool {
    pending.add(gate.clone());
    if held(&gate.sources) {
        pending.remove(gate);
        return false;
    }
    true
}

/// A gate taken for a submission ([`hold_back`]). Dropped before its wait
/// went to the queue and before it was done in place (a panic between, caught
/// further up), it gives its value up: nothing on the queue waits for it, the
/// value is done in its turn so that the gates after it go on, and the gate
/// is no longer pending (the watchdog watches only gates sent, so it is not
/// held by it either).
pub(super) struct Plan {
    gate: Arc<Gate>,
    /// Per run, the places of the gated fills, ascending.
    taken: Vec<Vec<usize>>,
    /// What read first in the submission ([`in_place`]).
    first: First,
    gates: &'static Gates,
}

impl Plan {
    /// The places of `run`'s steps the gate does: left out at submission.
    pub(super) fn taken_in(&self, run: usize) -> Option<&[usize]> {
        self.taken.get(run).map(Vec::as_slice)
    }

    pub(super) fn gate(&self) -> &Arc<Gate> {
        &self.gate
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        let gate = &self.gate;
        if gate.sent.load(Ordering::Acquire) || gate.signalled.swap(true, Ordering::AcqRel) {
            return;
        }
        add_gate(G_ABANDONED, 1);
        self.gates.done.mark(gate.value, self.gates.bell);
        self.gates.pending.remove(gate);
    }
}

/// With the gate on, for a submission `dry` found waiting for flights for
/// title memory read that a gate takes, under the submission lock: it is not
/// to wait. `ahead` is the value on the host's fence behind the last flight
/// ahead of it. The gate's sources are registered as pending first, and only
/// then is the lazy filter asked about them again (refused, "lazily held",
/// if a page is held back), so that this look and what arms pages, which asks
/// the pending sources ([`gate_sources`]), cannot cross (V1 (a) and (b)).
///
/// With a plan the caller leaves the gated fills out ([`Plan::taken_in`]),
/// queues the wait ahead of the submission's lists ([`queue_wait`]) and puts
/// the gate in the line ahead of the submission's flight.
pub(super) fn hold_back(dry: &mut Dry, ahead: u64) -> Option<Plan> {
    if !dry.gates() || !on() {
        return None;
    }
    let began = std::time::Instant::now();
    let plan = hold_back_in(&GATE_STATE, dry, ahead);
    add_gate(G_SUBMIT_NS, began.elapsed().as_nanos() as u64);
    plan
}

fn hold_back_in(gates: &'static Gates, dry: &mut Dry, ahead: u64) -> Option<Plan> {
    let (gate, taken) = SCRATCH.with_borrow(|s| {
        let mut taken: Vec<Vec<usize>> = Vec::new();
        for &(run, i) in &s.places {
            if taken.len() <= run {
                taken.resize_with(run + 1, Vec::new);
            }
            taken[run].push(i);
        }
        let value = gates.next.load(Ordering::Acquire) + 1;
        let mut dsts = s.dsts.clone();
        if !dsts.is_empty() {
            join_in_place(&mut dsts);
        }
        let gate = Gate::new(value, ahead, s.fills.clone(), s.joined.clone())
            .with_copies(s.copies.clone(), dsts);
        (Arc::new(gate), taken)
    });
    if !register_then_look(&gates.pending, &gate, lazily_held) {
        dry.refused |= Refused::LAZY;
        return None;
    }
    gates.next.store(gate.value, Ordering::Release);
    dry.gated = true;
    add_gate(G_TAKEN, 1);
    Some(Plan {
        gate,
        taken,
        first: dry.first,
        gates,
    })
}

/// The submission goes to the drawing queue: the queue waits for the plan's
/// value on our fence ahead of the submission's lists, and signals the
/// resume fence right behind that wait (the card's hold, measured); the
/// watchdog watches the gate from now on. False if the wait could not be
/// queued: then the caller does the gate in place ([`in_place`]).
pub(super) fn queue_wait(queue: &super::HostQueue, plan: &Plan) -> bool {
    let began = std::time::Instant::now();
    let sent = queue_wait_in(queue, &plan.gate);
    add_gate(G_SUBMIT_NS, began.elapsed().as_nanos() as u64);
    sent
}

fn queue_wait_in(queue: &super::HostQueue, gate: &Arc<Gate>) -> bool {
    let Some(fences) = fences() else {
        return false;
    };
    // With lazy read-backs off the drawing queue: the wait is queued in one
    // step with what they look at ([`lazy_behind`]), right behind the mark of
    // everything ahead of it. (The time it takes to get [`QUEUED`], held by a
    // read-back while it sends its copy, is counted on its own.)
    let ahead = fences.ahead.as_ref().filter(|_| lazy_marks());
    let queued = ahead.map(|_| {
        let asked = std::time::Instant::now();
        let queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
        add_gate(G_QUEUED_US, asked.elapsed().as_micros() as u64);
        queued
    });
    // SAFETY: the host's drawing queue, under the submission lock; our fence.
    if let Some(ahead) = ahead
        && let Err(e) = unsafe { queue.Signal(ahead, gate.value) }
    {
        tracing::warn!(error = %e, value = gate.value, "the drawing queue could not mark what is ahead of a fill gate: its fills are done in place");
        return false;
    }
    // SAFETY: as above.
    match unsafe { queue.Wait(&fences.gate, gate.value) } {
        Ok(()) => {
            // SAFETY: as above.
            let resume = unsafe { queue.Signal(&fences.resume, gate.value) }.is_ok();
            gate.resume.store(resume, Ordering::Release);
            gate.sent.store(true, Ordering::Release);
            // What a read-back looks at is set: [`QUEUED`] is let go before
            // the watchdog's list is taken ([`QUEUED`]'s order).
            drop(queued);
            // In value order: under the submission lock.
            GATE_STATE
                .sent
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push_back(gate.clone());
            if let Some(watchdog) = WATCHDOG.get() {
                watchdog.unpark();
            }
            true
        }
        Err(e) => {
            tracing::warn!(error = %e, value = gate.value, "the drawing queue could not be made to wait for a fill gate: its fills are done in place");
            false
        }
    }
}

/// Whether lazy read-backs keep off the drawing queue while the card may
/// stand at a gate's wait (`VICTORY_LAZY_COPYBACK=1` with
/// `VICTORY_LAZY_COPY_QUEUE=1`): a gate's wait is then queued under
/// [`QUEUED`], right behind a mark of everything ahead of it
/// ([`Fences::ahead`]). Else nothing of that is done.
fn lazy_marks() -> bool {
    crate::shadow::lazy_copyback() && crate::shadow::lazy_copy_queue()
}

/// Held while a gate's wait goes on the drawing queue ([`queue_wait_in`]),
/// and while a lazy read-back looks whether one is there and, if none is,
/// goes on that queue itself ([`lazy_behind`]): so no gate's wait comes
/// ahead of a read-back that found none.
///
/// Lock order: `LAZY_GPU` (a read-back holds it) before `QUEUED` before
/// [`GATE_STATE`]'s pending gates; the submission lock before `QUEUED`.
/// Nothing else is taken under it (`GATE_STATE.sent` only after it is let
/// go), and nothing that can fault on title memory runs under it, under the
/// pending gates or under `GATE_STATE.sent`: a fault on a lazily held page
/// takes `LAZY_GPU`, and then `QUEUED`. A read-back records its copies before
/// it takes it: only the sends are under it.
static QUEUED: Mutex<()> = Mutex::new(());

/// Where a lazy read-back may go now ([`lazy_behind`]).
pub(crate) enum LazyBehind {
    /// On the drawing queue, behind everything sent: no gate's wait there
    /// may hold the card, and none goes there while this is held (with the
    /// gate off, nothing is held).
    Queue(Option<std::sync::MutexGuard<'static, ()>>),
    /// The card may stand at this gate's wait (the first such): the
    /// read-back goes on a queue of its own, behind [`GateAhead::ahead`].
    Gate(GateAhead),
}

/// The first gate whose wait the card may stand at, for a lazy read-back:
/// the mark the drawing queue signals right ahead of the wait, and the gate.
pub(crate) struct GateAhead {
    ahead: ID3D12Fence,
    gate: ID3D12Fence,
    value: u64,
}

impl GateAhead {
    #[cfg(test)]
    pub(crate) fn new(ahead: ID3D12Fence, gate: ID3D12Fence, value: u64) -> GateAhead {
        GateAhead { ahead, gate, value }
    }

    /// The fence and value that say the card has done everything ahead of
    /// the gate's wait on the drawing queue: all of it runs without the
    /// relay, so a wait for it never waits for the gate.
    pub(crate) fn ahead(&self) -> (&ID3D12Fence, u64) {
        (&self.ahead, self.value)
    }

    /// Whether the card may have gone on past the gate's wait by now: what
    /// is behind it may then have run beside a read-back seen done only now.
    pub(crate) fn went_on(&self) -> bool {
        // SAFETY: a plain query of our fence.
        unsafe { self.gate.GetCompletedValue() >= self.value }
    }
}

/// The first of `sent` (the values of the gates whose wait is on the drawing
/// queue and that are not signalled from the CPU yet) that the card has not
/// gone past, with our fence at `passed`.
fn first_held(sent: impl Iterator<Item = u64>, passed: u64) -> Option<u64> {
    sent.filter(|&value| value > passed).min()
}

/// Where a lazy read-back may go now (`VICTORY_LAZY_COPY_QUEUE=1`): if no
/// gate's wait the card may stand at is on the drawing queue, there, with
/// [`QUEUED`] held so that none is queued before it (as before the gate: it
/// runs behind flights only, which run without the relay); else behind the
/// flights ahead of the first such gate, on a queue of its own. So no lazy
/// read-back waits behind a gate's wait, and the relay doing a gate's fills
/// (which may read a page back) never waits for itself.
pub(crate) fn lazy_behind() -> LazyBehind {
    if !lazy_marks() || !on() {
        return LazyBehind::Queue(None);
    }
    let Some((fences, ahead)) = fences().and_then(|f| Some((f, f.ahead.as_ref()?))) else {
        return LazyBehind::Queue(None);
    };
    let queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: a plain query of our fence.
    let passed = unsafe { fences.gate.GetCompletedValue() };
    // A gate leaves the pending ones only once signalled; its wait is queued
    // (and `sent` set) under `QUEUED`.
    let held = first_held(
        GATE_STATE
            .pending
            .lock()
            .iter()
            .filter(|g| g.sent.load(Ordering::Acquire))
            .map(|g| g.value),
        passed,
    );
    match held {
        None => LazyBehind::Queue(Some(queued)),
        Some(value) => LazyBehind::Gate(GateAhead {
            ahead: ahead.clone(),
            gate: fences.gate.clone(),
            value,
        }),
    }
}

/// What a lazy read-back (`VICTORY_LAZY_COPY_QUEUE=1`) did, as counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LazyOutcome {
    /// Read on the drawing queue, behind everything sent.
    Queue,
    /// Read behind the flights ahead of a gate, seen done before the card
    /// went on past it.
    Copy,
    /// A wait ran out: nothing read.
    RanOut,
    /// Its time ran out with each copy behind a gate seeing the card go on
    /// past it: what was read may be torn, so nothing is taken.
    Torn,
    /// It could not be sent.
    Failed,
}

/// A lazy read-back (`VICTORY_LAZY_COPY_QUEUE=1`) is done: `what` it did,
/// `took` its time (counted for those that read).
pub(crate) fn lazy_read_counted(what: LazyOutcome, took: std::time::Duration) {
    let us = took.as_micros() as u64;
    match what {
        LazyOutcome::Queue => {
            add_gate(G_LAZY_QUEUE, 1);
            add_gate(G_LAZY_QUEUE_US, us);
        }
        LazyOutcome::Copy => {
            add_gate(G_LAZY_COPY, 1);
            add_gate(G_LAZY_COPY_US, us);
        }
        LazyOutcome::RanOut => add_gate(G_LAZY_OUT, 1),
        LazyOutcome::Torn => add_gate(G_LAZY_TORN, 1),
        LazyOutcome::Failed => add_gate(G_LAZY_FAILED, 1),
    }
}

/// A lazy read-back behind a gate's flights is done again: the card went on
/// past the gate before the copy was seen done.
pub(crate) fn lazy_read_again() {
    add_gate(G_LAZY_AGAIN, 1);
}

/// A gate whose wait could not be queued: its fills are done here, the old
/// way, once `landed` has waited for the flights ahead (a wait counted as
/// the title memory read one it is, by the submission's first reader); then
/// its value is signalled, in order, for the gates behind it.
pub(super) fn in_place(plan: &Plan, landed: impl FnOnce()) {
    FIRST.set(plan.first);
    landed();
    FIRST.set(First::Other);
    WAITED.set(false);
    // `landed` has waited for the flights ahead to land: the gate is met as
    // the relay meets it, so copies owed by another that took its fills
    // first (a later gate's signal past its bound) are done here, or by that
    // one if this wait for its fills gives up ([`Gate::meet`]).
    plan.gate.met_in_place(plan.gates);
    add_gate(G_IN_PLACE, 1);
}

impl Gate {
    /// [`in_place`], once the flights ahead have landed: met, then signalled.
    fn met_in_place(&self, gates: &Gates) {
        self.meet(gates);
        self.signal(gates);
    }
}

thread_local! {
    /// [`keep_behind`]'s gates and which of them are overtaken, kept with
    /// their room from one submission to the next.
    static BEHIND: RefCell<(Vec<Arc<Gate>>, Vec<bool>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// G1, right before the submission's steps run on the CPU, with `air` what
/// flights may write then: a CPU write of title memory among them (a title
/// buffer copy, a copy at its place done on the CPU, a step of ours) that
/// lands in what a gate sent earlier reads waits until that gate's fills are
/// done (each such gate's own, not the turns: those are what the write must
/// not overtake). It would overtake the gated fill's read, which the
/// console's card does in queue order. Free while no gate is pending (one
/// load), and while no list of the submission writes title memory on the
/// CPU (one look per list). Waits at most [`bound`].
pub(super) fn keep_behind(runs: &[&HostList], air: &[(usize, usize)]) {
    if GATE_STATE.pending.empty() || !runs.iter().any(|list| list.deferred().writes_title) {
        return;
    }
    let began = std::time::Instant::now();
    let waited = BEHIND.with_borrow_mut(|(gates, hit)| {
        gates.clear();
        gates.extend(
            GATE_STATE
                .pending
                .lock()
                .iter()
                .filter(|g| g.sent.load(Ordering::Acquire) && !g.done())
                .cloned(),
        );
        let waited = overtakes(gates, hit, air, &|f| each_step(runs, f)).then(|| {
            wait_for_fills(
                gates,
                hit,
                "waiting for a gated fill: a write of title memory behind it",
            )
        });
        gates.clear();
        waited
    });
    let mut spent = began.elapsed();
    if let Some((us, met)) = waited {
        spent = spent.saturating_sub(std::time::Duration::from_micros(us));
        SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
        add_gate(G_WAR, 1);
        add_gate(G_WAR_US, us);
        if !met {
            add_gate(G_WAR_LATE, 1);
            tracing::warn!(
                "a write of title memory went ahead of gated fills that were not done within the bound"
            );
        }
    }
    add_gate(G_SUBMIT_NS, spent.as_nanos() as u64);
}

/// With [`copies_on`], before anything of the submission reads title memory
/// (the write watch's asking, the look for title bytes under flights' writes,
/// the steps): a refresh, a shader write or a copy at its place over the
/// destination of a title buffer copy that a gate sent earlier does waits
/// until that gate's copies are done. Prepared before, it would take the
/// bytes the copy has not put there yet, which the card reads behind the
/// copy (a CPU reader of it is stopped by the flights' writes instead, which
/// hold the destination until the gate is met, `Line::written`). Free while
/// no gate is pending (one load); waits at most [`bound`].
pub(super) fn keep_reads_behind(runs: &[&HostList]) {
    if GATE_STATE.pending.empty() || !copies_on() {
        return;
    }
    let began = std::time::Instant::now();
    let waited = BEHIND.with_borrow_mut(|(gates, hit)| {
        gates.clear();
        gates.extend(
            GATE_STATE
                .pending
                .lock()
                .iter()
                .filter(|g| !g.dsts.is_empty() && g.sent.load(Ordering::Acquire) && !g.done())
                .cloned(),
        );
        let waited = reads_behind(gates, hit, &|f| each_step(runs, f)).then(|| {
            wait_for_fills(
                gates,
                hit,
                "waiting for a gated buffer copy: a read of its destination behind it",
            )
        });
        gates.clear();
        waited
    });
    let mut spent = began.elapsed();
    if let Some((us, met)) = waited {
        spent = spent.saturating_sub(std::time::Duration::from_micros(us));
        SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
        add_gate(G_RAW, 1);
        add_gate(G_RAW_US, us);
        if !met {
            add_gate(G_WAR_LATE, 1);
            tracing::warn!(
                "a read of a gated buffer copy's destination went ahead of it, not done within the bound"
            );
        }
    }
    add_gate(G_SUBMIT_NS, spent.as_nanos() as u64);
}

/// Which of `gates` a refresh, shader write or copy at its place among
/// `steps` lies over the copies' destinations of ([`keep_reads_behind`]):
/// `hit`, one for each; whether any. So does a fill, or a buffer copy's
/// source, that flights' writes would not stop for being the title's own
/// (`VICTORY_FILL_TITLE`, [`fill_is_titles`]).
fn reads_behind(gates: &[Arc<Gate>], hit: &mut Vec<bool>, steps: Steps) -> bool {
    hit.clear();
    hit.resize(gates.len(), false);
    if gates.is_empty() {
        return false;
    }
    let mut over = |from: usize, to: usize| {
        for (gate, hit) in gates.iter().zip(hit.iter_mut()) {
            if !*hit && touches(&gate.dsts, from, to) {
                *hit = true;
            }
        }
    };
    steps(&mut |_, _, step| match step {
        &Step::Refresh(_, at, len) | &Step::GpuWrite(_, at, len) => over(at, at + len),
        Step::Placed(p) => {
            over(p.src, p.src + p.len);
            over(p.dst, p.dst + p.len);
        }
        &Step::Fill(_, src, len, ..) | &Step::Copy(_, src, len) if fill_is_titles(src, len) => {
            over(src, src + len)
        }
        _ => {}
    });
    hit.iter().any(|&h| h)
}

/// The submitting thread waits until the `gates` that `hit` names have their
/// fills done, for at most [`bound`], as a wait for the card; the
/// microseconds, and whether they were done.
fn wait_for_fills(gates: &[Arc<Gate>], hit: &[bool], why: &'static str) -> (u64, bool) {
    let waiting = std::time::Instant::now();
    let was_working = working(false);
    let met = {
        let _waiting = crate::timeline::span(why);
        GATE_STATE.bell.wait_until(
            &|| gates.iter().zip(hit).all(|(g, &h)| !h || g.done()),
            bound(limit()),
        )
    };
    stood(waiting);
    working(was_working);
    (waiting.elapsed().as_micros() as u64, met)
}

/// G1: which of `gates` a CPU write of title memory among `steps` lands in
/// the sources of (`hit`, one for each); whether any: a title buffer copy, a
/// copy at its place done on the CPU (no flight in `air` writes its ends), a
/// step of ours (it may write anywhere).
fn overtakes(
    gates: &[Arc<Gate>],
    hit: &mut Vec<bool>,
    air: &[(usize, usize)],
    steps: Steps,
) -> bool {
    hit.clear();
    hit.resize(gates.len(), false);
    if gates.is_empty() {
        return false;
    }
    let mut into = |from: usize, to: usize| {
        for (gate, hit) in gates.iter().zip(hit.iter_mut()) {
            if !*hit && touches(&gate.sources, from, to) {
                *hit = true;
            }
        }
    };
    steps(&mut |_, _, step| match step {
        &Step::Copy(dst, _, len) => into(dst, dst + len),
        Step::Placed(p) => {
            if !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len) {
                into(p.dst, p.dst + p.len);
            }
        }
        Step::Run(_) => into(0, usize::MAX),
        _ => {}
    });
    hit.iter().any(|&h| h)
}

/// G1 for the title's page mappings, before they are made, with `ranges`
/// (address, bytes) what they map. On the console a copy of page mappings
/// runs on the card's timeline, behind the submissions before it (V9 of the
/// gate's review), so a gated fill whose source it remaps reads the pages
/// mapped before; here the mapping is made at once on the CPU, and it waits
/// until the gates sent that read those ranges have done their fills. Free
/// while no gate is pending (one load). On the title's thread: counted on
/// its own, not as the submitting thread's.
pub(crate) fn keep_behind_remap(ranges: impl Iterator<Item = (u64, u64)>) {
    if GATE_STATE.pending.empty() {
        return;
    }
    let gates: Vec<Arc<Gate>> = GATE_STATE
        .pending
        .lock()
        .iter()
        .filter(|g| g.sent.load(Ordering::Acquire) && !g.done())
        .cloned()
        .collect();
    if gates.is_empty() {
        return;
    }
    let mut hit = vec![false; gates.len()];
    for (at, len) in ranges {
        let (from, to) = (at as usize, at.saturating_add(len) as usize);
        for (gate, hit) in gates.iter().zip(hit.iter_mut()) {
            *hit |= touches(&gate.sources, from, to);
        }
    }
    if !hit.iter().any(|&h| h) {
        return;
    }
    let waiting = std::time::Instant::now();
    let met = {
        let _waiting = crate::timeline::span(
            "waiting for a gated fill: a page mapping of its source behind it",
        );
        GATE_STATE.bell.wait_until(
            &|| gates.iter().zip(&hit).all(|(g, &h)| !h || g.done()),
            bound(limit()),
        )
    };
    add_gate(G_REMAP, 1);
    add_gate(G_REMAP_US, waiting.elapsed().as_micros() as u64);
    if !met {
        add_gate(G_WAR_LATE, 1);
        tracing::warn!(
            "a page mapping went ahead of gated fills that were not done within the bound"
        );
    }
}

/// The relay takes `items` off the line to land them: the gates among them
/// are taken now (S is counted from here: the flights ahead are done).
pub(super) fn taking_gates(items: &[Late]) {
    let now = micros().max(1);
    for item in items {
        if let Late::Gate(gate) = item {
            gate.took.store(now, Ordering::Release);
        }
    }
}

/// Waits for at most `ms` for `fence` to reach `value`; whether it has.
fn reach(fence: &ID3D12Fence, value: u64, event: HANDLE, ms: u32) -> bool {
    // SAFETY: a fence and an event of our own.
    unsafe {
        if fence.GetCompletedValue() >= value {
            return true;
        }
        if fence.SetEventOnCompletion(value, event).is_ok() {
            WaitForSingleObject(event, ms);
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        fence.GetCompletedValue() >= value
    }
}

/// The watchdog's thread: watches the gates sent, one after the other in
/// value order (the card passes them so), each until the card has gone on
/// past its wait ([`watch`]). Above normal priority, so that the times it
/// notes are near the card's.
fn watchdog(
    Watched {
        fences,
        passing,
        resuming,
    }: Watched,
) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    let Some(host) = host() else {
        return;
    };
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
    let limit_us = limit().as_micros() as u64;
    loop {
        let front = GATE_STATE
            .sent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .front()
            .cloned();
        let Some(gate) = front else {
            std::thread::park_timeout(std::time::Duration::from_millis(250));
            continue;
        };
        watch(&gate, &host.fence, &fences, (passing, resuming), limit_us);
        // Only `queue_wait` adds, at the back: the front is still this gate.
        GATE_STATE
            .sent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();
    }
}

/// The watchdog's watch of one gate sent: when the card passes the last
/// flight ahead of it (the host's fence at the gate's `ahead`), and when it
/// goes on past the gate's wait (the resume fence at the gate's value, or
/// the gate signalled if that signal could not be queued); the card's hold
/// between is the gate's, counted (a pass or a going on seen only when the
/// watch began is counted as seen late: a lower bound). Meanwhile, if the
/// gate is overdue ([`Gate::overdue`]), it is done here ([`Gate::release`]).
fn watch(
    gate: &Gate,
    host_fence: &ID3D12Fence,
    fences: &Fences,
    (passing, resuming): (HANDLE, HANDLE),
    limit_us: u64,
) {
    // SAFETY: plain queries.
    let mut late = unsafe { host_fence.GetCompletedValue() } >= gate.ahead;
    while !reach(host_fence, gate.ahead, passing, 250) {}
    let _ = gate
        .passed
        .compare_exchange(0, micros().max(1), Ordering::AcqRel, Ordering::Acquire);
    let resumed = || {
        if gate.resume.load(Ordering::Acquire) {
            // SAFETY: a plain query.
            unsafe { fences.resume.GetCompletedValue() >= gate.value }
        } else {
            gate.signalled.load(Ordering::Acquire)
        }
    };
    late |= resumed();
    loop {
        if resumed() {
            break;
        }
        if !gate.signalled.load(Ordering::Acquire)
            && gate.overdue(
                gate.ahead,
                micros(),
                PROGRESS.load(Ordering::Relaxed),
                limit_us,
            )
        {
            add_gate(G_TIMEOUTS, 1);
            tracing::warn!(
                value = gate.value,
                limit_ms = limit_us / 1000,
                "the card stood at a fill gate's wait past the limit after the flights ahead of it had run, with the relay's \
                 landing not moving: the watchdog does the gate (VICTORY_FILL_GATE_MS)"
            );
            gate.release(&GATE_STATE, &signal_fence);
            continue;
        }
        if gate.resume.load(Ordering::Acquire) {
            reach(&fences.resume, gate.value, resuming, 50);
        } else {
            std::thread::park_timeout(std::time::Duration::from_millis(1));
        }
    }
    let passed = gate.passed.load(Ordering::Acquire);
    add_gate(G_HELD_US, micros().saturating_sub(passed));
    add_gate(G_HELD_N, 1);
    if late {
        add_gate(G_SEEN_LATE, 1);
    }
}

/// Since the last frame line, of the gate: gates taken, gates the relay
/// signalled, the fills done for gates (whoever did them) and their bytes;
/// microseconds from the relay taking a gate to meeting it in the line, and
/// from there to its signal (S is the two); the card's hold for gates as the
/// watchdog measured it (microseconds from the card passing the flight ahead
/// of a gate to its going on past the gate's wait), the gates measured, and
/// of those the ones seen late; timeouts (the watchdog did the gate), gates
/// done before the relay met them; waits so that CPU writes keep behind
/// gated fills, their microseconds, and such waits (or page mappings') that
/// ran out; gates done in place (the queue's wait failed); gates found
/// lazily held at the fills; signals that waited past their bound for the
/// gates before; gates given up before they were sent; nanoseconds on the
/// submitting thread for the gate (taking, keeping behind, queueing the
/// wait); page mappings that waited for gated fills, and their microseconds.
static GATE_STATS: [AtomicU64; GATE_ALL] = [const { AtomicU64::new(0) }; GATE_ALL];
const G_TAKEN: usize = 0;
const G_RUN: usize = 1;
const G_FILLS: usize = 2;
const G_BYTES: usize = 3;
const G_TAKE_US: usize = 4;
const G_FILL_US: usize = 5;
const G_HELD_US: usize = 6;
const G_HELD_N: usize = 7;
const G_SEEN_LATE: usize = 8;
const G_TIMEOUTS: usize = 9;
const G_UNMERGED: usize = 10;
const G_WAR: usize = 11;
const G_WAR_US: usize = 12;
const G_WAR_LATE: usize = 13;
const G_IN_PLACE: usize = 14;
const G_HELD_AT_FILLS: usize = 15;
const G_ORDER_LATE: usize = 16;
const G_ABANDONED: usize = 17;
const G_SUBMIT_NS: usize = 18;
const G_REMAP: usize = 19;
const G_REMAP_US: usize = 20;
/// Lazy read-backs (`VICTORY_LAZY_COPY_QUEUE=1`): on the drawing queue and
/// their microseconds, behind the flights ahead of a gate and theirs, done
/// again, run out.
const G_LAZY_QUEUE: usize = 21;
const G_LAZY_QUEUE_US: usize = 22;
const G_LAZY_COPY: usize = 23;
const G_LAZY_COPY_US: usize = 24;
const G_LAZY_AGAIN: usize = 25;
const G_LAZY_OUT: usize = 26;
/// Buffer copies (`VICTORY_FILL_GATE_COPY=1`): done for gates and their
/// bytes; submissions that waited as before because a step of theirs
/// touches what a copy reads or writes ([`copies_kept`]); waits so that
/// reads of a gated copy's destination keep behind it
/// ([`keep_reads_behind`]) and their microseconds.
const G_COPIES: usize = 27;
const G_COPY_BYTES: usize = 28;
const G_COPY_KEPT: usize = 29;
const G_RAW: usize = 30;
const G_RAW_US: usize = 31;
/// Lazy read-backs whose time ran out with every copy torn
/// ([`LazyOutcome::Torn`]), that could not be sent; microseconds gates'
/// waits waited for [`QUEUED`].
const G_LAZY_TORN: usize = 32;
const G_LAZY_FAILED: usize = 33;
const G_QUEUED_US: usize = 34;
/// Buffer copies (`VICTORY_FILL_GATE_COPY=1`): submissions that waited as
/// before because a copy's destination lies in a host copy in the card's
/// memory ([`Kept::Carded`]); copies owed to the relay by a gate done before
/// it met it ([`Gate::fill`]); microseconds of the copies; submissions found
/// blocked only by gated copies' destinations, of those gated, of those that
/// waited and their microseconds. Gates' fills not done within the bound
/// ([`Gate::wait_filled`]).
const G_COPY_CARDED: usize = 35;
const G_COPY_OWED: usize = 36;
const G_COPY_US: usize = 37;
const G_DST_BLOCKED: usize = 38;
const G_DST_GATED: usize = 39;
const G_DST_WAITED: usize = 40;
const G_DST_WAITED_US: usize = 41;
const G_FILL_LATE: usize = 42;
/// Buffer copies owed that the thread at the fills did, the relay having
/// met the gate and gone on meanwhile ([`Gate::after_fills`]).
const G_COPY_HANDED: usize = 43;
/// Of those, the ones done after the relay's landing had moved on from
/// where its wait gave up: the title may have been told of the landing and
/// written their destinations since (the late copy then overwrites that).
const G_COPY_AFTER_TOLD: usize = 44;
const GATE_ALL: usize = 45;

fn add_gate(what: usize, n: u64) {
    if n > 0 {
        GATE_STATS[what].fetch_add(n, Ordering::Relaxed);
    }
}

/// The gate's line, after the dry run's (whose refusals and relay lag it
/// takes, `s`, as numbers since the last line); printed whenever
/// `VICTORY_FILL_GATE=1` is set, saying why if the gate is off.
fn gate_line(frames: f64, s: &[f64; ALL], g: [u64; GATE_ALL], (stale, stale_ms): (f64, f64)) {
    let g: [f64; GATE_ALL] = g.map(|n| n as f64);
    let f = |i: usize| g[i] / frames;
    let ms = |i: usize| g[i] / 1e3 / frames;
    let reason = |r: u32| s[REASONS + r.trailing_zeros() as usize] / frames;
    // The relay's lag a would-be gate, as the probe measures it (a lower
    // bound).
    let lag = if s[MEASURED] > 0.0 { s[LAG_US] / 1e3 / s[MEASURED] } else { 0.0 };
    // Only with lazy read-backs off the drawing queue: else the line is as
    // it was.
    let lazy = if lazy_marks() {
        format!(
            "; lazy read-backs (VICTORY_LAZY_COPY_QUEUE=1): {:.2} on the drawing queue ({:.2} ms), {:.2} behind the flights \
             ahead of a gate the card may stand at, on a copy queue of their own ({:.2} ms), {:.2} done again (the card went \
             on past the gate during the copy), {:.2} whose wait ran out, {:.2} whose time ran out with every copy torn and \
             {:.2} that could not be sent (the title's bytes left as they were in those three); gates' waits waited {:.3} ms \
             for a read-back to queue",
            f(G_LAZY_QUEUE),
            ms(G_LAZY_QUEUE_US),
            f(G_LAZY_COPY),
            ms(G_LAZY_COPY_US),
            f(G_LAZY_AGAIN),
            f(G_LAZY_OUT),
            f(G_LAZY_TORN),
            f(G_LAZY_FAILED),
            ms(G_QUEUED_US),
        )
    } else {
        String::new()
    };
    // Only with buffer copies gated: else the line is as it was.
    let copies = if copies_on() {
        format!(
            "; buffer copies (VICTORY_FILL_GATE_COPY=1): {:.2} done for gates ({:.1} KB, {:.3} ms on the relay), {:.2} owed \
             to the relay by a gate done before it met it, {:.2} submissions that waited as before because another step of \
             theirs touches what a copy reads or writes and {:.2} because a copy's destination is in a host copy in the \
             card's memory (among a buffer copy's refusals above), {:.2} waits so reads of a gated copy's destination keep \
             behind it ({:.2} ms); submissions blocked only by a gated copy's destination: {:.2} ({:.2} gated, {:.2} waited, \
             {:.2} ms); {:.2} gates whose fills were not done within the bound (signalled anyway; {:.2} gates whose \
             copies owed meanwhile the thread at the fills did, {:.2} of them after the relay's landing had moved on)",
            f(G_COPIES),
            g[G_COPY_BYTES] / 1024.0 / frames,
            ms(G_COPY_US),
            f(G_COPY_OWED),
            f(G_COPY_KEPT),
            f(G_COPY_CARDED),
            f(G_RAW),
            ms(G_RAW_US),
            f(G_DST_BLOCKED),
            f(G_DST_GATED),
            f(G_DST_WAITED),
            ms(G_DST_WAITED_US),
            f(G_FILL_LATE),
            f(G_COPY_HANDED),
            f(G_COPY_AFTER_TOLD),
        )
    } else {
        String::new()
    };
    let state = if on() {
        "VICTORY_FILL_GATE=1".to_string()
    } else {
        format!(
            "VICTORY_FILL_GATE=1, but it is off: {}",
            OFF.get()
                .copied()
                .unwrap_or("the relay has not started it (yet)")
        )
    };
    tracing::info!(
        "fill gate per frame ({state}): {:.2} gates taken, {:.2} done by the relay; {:.1} fills done for gates ({:.1} KB); \
         {:.2} refused, which waited as before (a buffer copy {:.2}, a texture {:.2}, a copy at its place {:.2}, what a copy at \
         its place writes {:.2}, a write behind a gated fill {:.2}, a host read {:.2}, a step of ours {:.2}, a copy done on the \
         card {:.2}, too many {:.2}, lazily held {:.2}, a source shown at another place {:.2}, nothing to gate {:.2}); card held \
         for gates {:.2} ms (measured, from the card passing the flight ahead of a gate to its going on past the gate's wait, \
         over {:.2} gates, {:.2} of them seen late, which count less); S {:.2} ms from the relay taking a gate to its signal \
         ({:.2} landing the flights ahead and what comes before the gate in the line, {:.2} the fills and the signal); \
         {:.2} ms a would-be gate of the probe's lag from the card passing the flight ahead to the take (a lower bound); {:.2} \
         timeouts ({:.2} done before the relay met them, whose fills may have read old bytes); {:.2} waits so writes keep \
         behind gated fills ({:.2} ms), {:.2} page mappings that waited for gated fills ({:.2} ms), {:.2} of those waits ran \
         out; title memory changed under shader writes {:.2} settles ({:.2} ms); {:.3} ms on the submitting thread for the \
         gate; {:.2} done in place (the queue's wait failed), {:.2} given up before they were sent, {:.2} found lazily held at \
         the fills, {:.2} signals that waited past their bound for the gates before{}{}",
        f(G_TAKEN),
        f(G_RUN),
        f(G_FILLS),
        g[G_BYTES] / 1024.0 / frames,
        s[REFUSED] / frames,
        reason(Refused::COPY),
        reason(Refused::TEXTURE),
        reason(Refused::PLACED),
        reason(Refused::PLACED_READ),
        reason(Refused::BEHIND),
        reason(Refused::HOST),
        reason(Refused::RUN),
        reason(Refused::CARD),
        reason(Refused::MANY),
        reason(Refused::LAZY),
        reason(Refused::ALIASED),
        reason(Refused::NOTHING),
        ms(G_HELD_US),
        f(G_HELD_N),
        f(G_SEEN_LATE),
        ms(G_TAKE_US) + ms(G_FILL_US),
        ms(G_TAKE_US),
        ms(G_FILL_US),
        lag,
        f(G_TIMEOUTS),
        f(G_UNMERGED),
        f(G_WAR),
        ms(G_WAR_US),
        f(G_REMAP),
        ms(G_REMAP_US),
        f(G_WAR_LATE),
        stale,
        stale_ms,
        g[G_SUBMIT_NS] / 1e6 / frames,
        f(G_IN_PLACE),
        f(G_ABANDONED),
        f(G_HELD_AT_FILLS),
        f(G_ORDER_LATE),
        lazy,
        copies,
    );
}

/// [`STATS`] and [`GATE_STATS`], taken for the frame line ([`line`]).
pub(super) struct Stats([u64; ALL], [u64; GATE_ALL]);

/// [`STATS`] and [`GATE_STATS`], taken: right after the frame line's waits
/// by why, so that the lines' title memory read ms agree (but for a wait
/// counted between).
pub(super) fn take() -> Stats {
    Stats(
        std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed)),
        std::array::from_fn(|i| GATE_STATS[i].swap(0, Ordering::Relaxed)),
    )
}

/// For the frame-rate line, next to the settles of submissions sent ahead;
/// `stale` the settles for title memory changed under shader writes a frame
/// and their milliseconds (for the gate's line); `extent` what learned write
/// extents spare, appended to the dry run's line (empty without
/// `VICTORY_WRITE_EXTENT`, [`super::extent::line`]).
pub(super) fn line(frames: f64, Stats(s, g): Stats, stale: (f64, f64), extent: &str) {
    largest_line(frames);
    behind_line();
    let s: [f64; ALL] = s.map(|n| n as f64);
    let f = |i: usize| s[i] / frames;
    let ms = |i: usize| s[i] / 1e3 / frames;
    let kb = |i: usize| s[i] / 1024.0 / frames;
    let reason = |r: u32| f(REASONS + r.trailing_zeros() as usize);
    let each = |i: usize| if s[MEASURED] > 0.0 { s[i] / 1e3 / s[MEASURED] } else { 0.0 };
    let read: f64 = (0..KINDS).map(|k| ms(WAIT_US + k)).sum();
    let wide = |narrow: usize| {
        format!(
            "{:.1} ms in {:.2} (of them {:.1} ms in {:.2} on pages shaders wrote in the last 600 frames; by what the fill is for: \
             table CBVs {:.1} ms, root CBVs {:.1}, footprints {:.1})",
            ms(WAIT_US + narrow),
            f(WAITS + narrow),
            ms(LATELY_US + narrow),
            f(LATELY_WAITS + narrow),
            ms(FOR_US + narrow * FILL_KINDS),
            ms(FOR_US + narrow * FILL_KINDS + 1),
            ms(FOR_US + narrow * FILL_KINDS + 2),
        )
    };
    // The fields as before the gate, in their places; what only the gate
    // refuses for comes last.
    tracing::info!(
        "fill gate dry run per frame ({}; {:.3} ms counting on the submitting thread): {:.2} submissions \
         waited for flights for title memory read, {:.2} of them a gate would take ({:.1} fills, {:.1} KB; after the wait {:.1} \
         of those fills read lazily held pages, in {:.2} submissions), {:.2} refused (a submission may have several reasons: a \
         buffer copy {:.2}, a texture {:.2}, a copy at its place {:.2}, what a copy at its place writes {:.2}, a write behind a \
         gated fill {:.2}, a host read {:.2}, a step of ours {:.2}, a copy done on the card {:.2}, too many {:.2}, nothing to \
         gate {:.2}); not counted there: {:.2} found blocked that did not wait (the flights had landed), {:.2} that waited for a \
         step of ours; for {:.2} would-be gates the relay took the last flight ahead {:.2} ms after the card passed it (a lower \
         bound: the thread that sees the pass may wake late) and landed it in {:.2} ms ({:.2} passes seen only after the take, \
         as no lag, {:.2} being landed already, {:.2} lost to a newer one), so S + lag about {:.1} ms a frame; title memory read \
         waits by what read first: a fill under joined declared writes of 16 MiB or more {}, a fill under smaller ones {}, a \
         buffer copy {:.1} ms in {:.2}, a texture {:.1} in {:.2}, a copy at its place {:.1} in {:.2}, what a copy at its place \
         writes {:.1} in {:.2}, other {:.1} in {:.2}, together {:.1} ms (the title memory read above, but for a wait counted \
         between the two lines); fills done on the CPU at submission: table CBVs {:.0} ({:.1} KB), root CBVs {:.0} ({:.1} KB), \
         footprints {:.0} ({:.1} KB); waits whose first reader was a host read of ours (in other above) {:.2}; refused only with \
         the gate on (with it on, gates + these compare with the gates a gate would take with it off): lazily held {:.2}, a \
         source shown at another place {:.2}{}",
        if on() {
            "the gate is on: those it took did not wait, and are counted as if they had"
        } else {
            "counted only, nothing gated"
        },
        s[COUNTING_NS] / 1e6 / frames,
        f(BLOCKED),
        f(GATES),
        f(FILLS),
        kb(BYTES),
        f(LAZY_FILLS),
        f(LAZY_GATES),
        f(REFUSED),
        reason(Refused::COPY),
        reason(Refused::TEXTURE),
        reason(Refused::PLACED),
        reason(Refused::PLACED_READ),
        reason(Refused::BEHIND),
        reason(Refused::HOST),
        reason(Refused::RUN),
        reason(Refused::CARD),
        reason(Refused::MANY),
        reason(Refused::NOTHING),
        f(NOT_WAITED),
        f(FOR_RUN),
        f(MEASURED),
        each(LAG_US),
        each(LAND_US),
        f(SEEN_LATE),
        f(BEING_LANDED),
        f(LOST),
        (each(LAG_US) + each(LAND_US)) * f(GATES),
        wide(0),
        wide(1),
        ms(WAIT_US + 2),
        f(WAITS + 2),
        ms(WAIT_US + 3),
        f(WAITS + 3),
        ms(WAIT_US + 4),
        f(WAITS + 4),
        ms(WAIT_US + 5),
        f(WAITS + 5),
        ms(WAIT_US + 6),
        f(WAITS + 6),
        read,
        f(DONE_FILLS),
        kb(DONE_BYTES),
        f(DONE_FILLS + 1),
        kb(DONE_BYTES + 1),
        f(DONE_FILLS + 2),
        kb(DONE_BYTES + 2),
        f(HOST_READS),
        reason(Refused::LAZY),
        reason(Refused::ALIASED),
        extent,
    );
    if switch_set() {
        gate_line(frames, &s, g, stale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_reader_is_one_kind_each() {
        let all = [
            First::Fill { wide: true, lately: false, what: FillFor::Table },
            First::Fill { wide: false, lately: true, what: FillFor::Root },
            First::Copy,
            First::Texture,
            First::Placed,
            First::PlacedRead,
            First::Host,
            First::Other,
        ];
        let mut kinds: Vec<usize> = all.iter().map(|f| f.kind()).collect();
        kinds.sort_unstable();
        kinds.dedup();
        assert_eq!(kinds, (0..KINDS).collect::<Vec<_>>());
        let mut fills: Vec<usize> =
            [FillFor::Table, FillFor::Root, FillFor::Footprint].iter().map(|f| f.index()).collect();
        fills.dedup();
        assert_eq!(fills, (0..FILL_KINDS).collect::<Vec<_>>());
    }

    #[test]
    fn a_fill_under_the_heap_is_wide_and_one_under_a_block_is_not() {
        let written = [(0x1000, 0x1200), (0x10_0000, 0x10_0000 + WIDE)];
        first_fill(&written, 0x1100, 0x40, FillFor::Table);
        assert!(matches!(FIRST.get(), First::Fill { wide: false, what: FillFor::Table, .. }));
        first_fill(&written, 0x20_0000, 0x40, FillFor::Footprint);
        assert!(matches!(FIRST.get(), First::Fill { wide: true, what: FillFor::Footprint, .. }));
    }

    #[test]
    fn the_refusals_have_a_place_each() {
        assert_eq!(Refused::NOTHING.trailing_zeros() as usize + 1, Refused::ALL);
    }

    #[test]
    fn ranges_are_joined_in_their_own_room() {
        let mut ranges = vec![(30, 40), (0, 10), (10, 15), (35, 50), (60, 61)];
        let room = ranges.capacity();
        join_in_place(&mut ranges);
        assert_eq!(ranges, [(0, 15), (30, 50), (60, 61)]);
        assert_eq!(ranges.capacity(), room);
    }

    #[test]
    fn a_wait_is_counted_only_once_it_happened() {
        begin();
        assert!(!WAITED.get());
        waited(WHY_RUN, 5);
        assert!(WAITED.get());
        begin();
        assert!(!WAITED.get());
    }

    /// A write stands after a gated fill only if the fill's place comes
    /// first in the submission: by run, then by step.
    #[test]
    fn a_write_is_after_a_fill_only_if_the_fills_place_comes_first() {
        assert_eq!(order_of((0, 3), (0, 7)), Order::WriteAfter);
        assert_eq!(order_of((0, 9), (1, 0)), Order::WriteAfter);
        assert_eq!(order_of((0, 7), (0, 3)), Order::WriteAhead);
        assert_eq!(order_of((2, 0), (1, 50)), Order::WriteAhead);
        assert_eq!(order_of((1, 4), (1, 4)), Order::WriteAhead);
    }

    /// `VICTORY_FILL_GATE_MOST`: fills, then KiB; what is missing, zero or
    /// not a number keeps its default (16,384 fills, 8 MiB).
    #[test]
    fn the_most_a_gate_takes_reads_fills_then_kib_and_keeps_defaults() {
        assert_eq!(most_of(None), (16384, 8 << 20));
        assert_eq!(most_of(Some("")), (16384, 8 << 20));
        assert_eq!(most_of(Some("65536")), (65536, 8 << 20));
        assert_eq!(most_of(Some("65536,131072")), (65536, 128 << 20));
        assert_eq!(most_of(Some("65536:262144")), (65536, 256 << 20));
        assert_eq!(most_of(Some(" 8192 , 16384 ")), (8192, 16 << 20));
        assert_eq!(most_of(Some("0,x")), (16384, 8 << 20));
        assert_eq!(most_of(Some(",32768")), (16384, 32 << 20));
    }

    /// A test's steps, run by run, as [`each_step`] gives a submission's.
    fn steps_of(runs: &[Vec<Step>]) -> impl Fn(&mut dyn FnMut(usize, usize, &Step)) + '_ {
        move |f| {
            for (run, steps) in runs.iter().enumerate() {
                for (i, step) in steps.iter().enumerate() {
                    f(run, i, step);
                }
            }
        }
    }

    fn fill(dst: usize, src: usize, len: usize) -> Step {
        Step::Fill(dst, src, len, None, FillFor::Table)
    }

    #[test]
    fn a_gate_takes_the_blocked_fills_by_their_places() {
        let written = [(0x1000, 0x2000)];
        let runs = vec![
            vec![fill(0x9000, 0x1100, 0x40), fill(0x9100, 0x3000, 0x40), Step::Copy(0x5000, 0x7000, 0x10)],
            vec![Step::Copy(0x6000, 0x7000, 0x10), fill(0x9200, 0x1f00, 0x100)],
        ];
        let mut s = Scratch::new();
        let (refused, placed, bytes) = look(&mut s, &written, &steps_of(&runs), false);
        assert_eq!((refused, placed, bytes), (0, false, 0x140));
        assert_eq!(s.places, [(0, 0), (1, 1)]);
        assert_eq!(s.fills, [(0x9000, 0x1100, 0x40), (0x9200, 0x1f00, 0x100)]);
    }

    /// G2: a CPU write of the same submission into a gated fill's source
    /// refuses the gate, ahead of the fill in step order or after it; one
    /// beside it does not. (A title buffer copy into it lies under the
    /// flights' writes too, so it is refused as a buffer copy already.)
    #[test]
    fn a_write_of_a_gated_source_in_the_same_submission_refuses_the_gate() {
        let written = [(0x1000, 0x2000)];
        let refused_by = |runs: Vec<Vec<Step>>| {
            let mut s = Scratch::new();
            let steps = steps_of(&runs);
            let (mut refused, ..) = look(&mut s, &written, &steps, false);
            s.joined.clone_from(&s.sources);
            join_in_place(&mut s.joined);
            if behind(&s.joined, &written, &steps) {
                refused |= Refused::BEHIND;
            }
            refused
        };
        assert_ne!(refused_by(vec![vec![fill(0x9000, 0x1100, 0x40)], vec![Step::Copy(0x1120, 0x7000, 0x10)]]), 0);
        assert_ne!(refused_by(vec![vec![Step::Copy(0x1100, 0x7000, 0x4), fill(0x9000, 0x1100, 0x40)]]), 0);
        assert_eq!(refused_by(vec![vec![fill(0x9000, 0x1100, 0x40), Step::Copy(0x2000, 0x7000, 0x10)]]), 0);
        // What `behind` itself says of a copy that does not wait.
        let free = [(0x4000, 0x5000)];
        let into = vec![vec![Step::Copy(0x1120, 0x7000, 0x10)]];
        assert!(behind(&[(0x1100, 0x1140)], &free, &steps_of(&into)));
        assert!(!behind(&[(0x1200, 0x1240)], &free, &steps_of(&into)));
    }

    /// What the gate cannot move to the relay keeps the old wait.
    #[test]
    fn a_blocked_buffer_copy_a_host_read_or_a_step_of_ours_refuses_the_gate() {
        let written = [(0x1000, 0x2000)];
        let refused_by = |steps: Vec<Step>| {
            let runs = vec![steps];
            look(&mut Scratch::new(), &written, &steps_of(&runs), false).0
        };
        // The per-frame copy into the ring: its destination may be written.
        assert_eq!(refused_by(vec![fill(0x9000, 0x1100, 0x40), Step::Copy(0x1800, 0x7000, 0x10)]), Refused::COPY);
        // Its source may be.
        assert_eq!(refused_by(vec![Step::Copy(0x7000, 0x1800, 0x10)]), Refused::COPY);
        assert_eq!(refused_by(vec![Step::Host(Box::new(|| {}), (0x1f00, 0x2100))]), Refused::HOST);
        assert_eq!(refused_by(vec![Step::Host(Box::new(|| {}), (0x2000, 0x2100))]), 0);
        assert_eq!(refused_by(vec![Step::Run(Box::new(|| {}))]), Refused::RUN);
    }

    /// G1: a later submission's CPU write waits for each gate whose sources
    /// it writes (that gate's fills, not the turns), and for every gate if it
    /// may write anywhere.
    #[test]
    fn a_later_write_waits_for_the_gates_whose_sources_it_writes() {
        let a = Arc::new(Gate::new(1, 0, Vec::new(), vec![(0x1000, 0x1100)]));
        let b = Arc::new(Gate::new(
            2,
            0,
            Vec::new(),
            vec![(0x3000, 0x3100), (0x5000, 0x5010)],
        ));
        let gates = [a, b];
        let air = [];
        let wait = |steps: Vec<Step>| {
            let runs = vec![steps];
            let mut hit = vec![true; 5];
            let any = overtakes(&gates, &mut hit, &air, &steps_of(&runs));
            assert_eq!(any, hit.iter().any(|&h| h));
            hit
        };
        assert_eq!(
            wait(vec![Step::Copy(0x2000, 0x7000, 0x100)]),
            [false, false]
        );
        assert_eq!(wait(vec![Step::Copy(0x10f0, 0x7000, 0x100)]), [true, false]);
        assert_eq!(wait(vec![Step::Copy(0x500c, 0x7000, 0x4)]), [false, true]);
        assert_eq!(
            wait(vec![
                Step::Copy(0x10f0, 0x7000, 0x100),
                Step::Copy(0x3000, 0x7000, 0x1)
            ]),
            [true, true]
        );
        assert_eq!(wait(vec![Step::Run(Box::new(|| {}))]), [true, true]);
        // Fills and host reads write no title memory.
        assert_eq!(
            wait(vec![
                fill(0x9000, 0x1000, 0x40),
                Step::Host(Box::new(|| {}), (0x1000, 0x1100))
            ]),
            [false, false]
        );
        let mut hit = Vec::new();
        assert!(!overtakes(
            &[],
            &mut hit,
            &air,
            &steps_of(&[vec![Step::Run(Box::new(|| {}))]])
        ));
        assert!(hit.is_empty());
    }

    /// V1: the gate is registered before its sources are looked at, so what
    /// arms a page sees them from then on; held, it is refused and taken out.
    #[test]
    fn a_gate_is_registered_before_the_lazy_look_and_refused_if_held() {
        let pending = Registry::new();
        let gate = Arc::new(Gate::new(1, 0, vec![(0x9000, 0x1000, 0x10)], vec![(0x1000, 0x1010)]));
        let looked = std::cell::Cell::new(false);
        assert!(register_then_look(&pending, &gate, |sources| {
            looked.set(true);
            assert_eq!(sources, [(0x1000, 0x1010)]);
            // What arms the page now finds it pending.
            // (The 64 KiB page at 0, which holds the source.)
            assert!(overlaps(&pending.lock(), 0, 64 << 10));
            false
        }));
        assert!(looked.get());
        assert!(!pending.empty());
        let held = Arc::new(Gate::new(2, 0, Vec::new(), vec![(0x30_0000, 0x30_0040)]));
        assert!(!register_then_look(&pending, &held, |_| true));
        assert_eq!(pending.lock().len(), 1);
        assert!(!overlaps(&pending.lock(), 0x30_0000, 0x31_0000));
        pending.remove(&gate);
        assert!(pending.empty());
    }

    /// What the tests' gates are told by, and their limit.
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static TEST_TOLD: std::sync::Condvar = std::sync::Condvar::new();
    static TEST_BELL: Rung<()> = Rung(&TEST_LOCK, &TEST_TOLD);

    fn short() -> std::time::Duration {
        std::time::Duration::from_millis(20)
    }

    /// V3: a value is signalled only after the one before it, and the wait
    /// for that is bounded; a value done out of its turn (one given up)
    /// counts only once those before it are done.
    #[test]
    fn a_value_is_signalled_only_after_the_one_before_it() {
        let turns = Turns::new();
        let order = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(turns.wait(1, &TEST_BELL, std::time::Duration::from_secs(20)));
                order.lock().unwrap().push(2);
                turns.mark(2, &TEST_BELL);
            });
            std::thread::sleep(std::time::Duration::from_millis(30));
            order.lock().unwrap().push(1);
            turns.mark(1, &TEST_BELL);
        });
        assert_eq!(*order.lock().unwrap(), [1, 2]);
        assert_eq!(turns.get(), 2);
        // A lower value never takes it back.
        turns.mark(1, &TEST_BELL);
        assert_eq!(turns.get(), 2);
        assert!(turns.wait(2, &TEST_BELL, std::time::Duration::ZERO));
        let began = std::time::Instant::now();
        assert!(!turns.wait(5, &TEST_BELL, std::time::Duration::from_millis(30)));
        assert!(began.elapsed() >= std::time::Duration::from_millis(30));
        let gaps = Turns::new();
        gaps.mark(2, &TEST_BELL);
        gaps.mark(3, &TEST_BELL);
        assert_eq!(gaps.get(), 0);
        gaps.mark(1, &TEST_BELL);
        assert_eq!(gaps.get(), 3);
    }

    /// A signal that waits past its bound for the gate before it does that
    /// gate first, fills and all, and only then its own: never a value ahead
    /// of an earlier gate's fills (the fence would let that gate's wait go).
    #[test]
    fn a_signal_past_its_bound_does_the_gates_before_it_first_in_order() {
        static G: Gates = Gates::new(&TEST_BELL, short);
        let src = vec![0x5au8; 64];
        let mut dst = vec![0u8; 64];
        let (to, from) = (dst.as_mut_ptr() as usize, src.as_ptr() as usize);
        let first = Arc::new(Gate::new(
            1,
            0,
            vec![(to, from, 64)],
            vec![(from, from + 64)],
        ));
        first.sent.store(true, Ordering::Release);
        let second = Arc::new(Gate::new(2, 0, Vec::new(), Vec::new()));
        G.pending.add(first.clone());
        G.pending.add(second.clone());
        let told = Mutex::new(Vec::new());
        let tell = |value: u64| {
            told.lock()
                .unwrap()
                .push((value, first.state.load(Ordering::Acquire)))
        };
        assert!(second.signal_with(&G, &tell));
        assert_eq!(*told.lock().unwrap(), [(1, FILLED), (2, FILLED)]);
        assert_eq!(dst, src);
        assert_eq!(G.done.get(), 2);
        assert!(G.pending.empty());
        // Signalled once each.
        assert!(!first.signal_with(&G, &tell));
        assert_eq!(told.lock().unwrap().len(), 2);
    }

    /// A gate whose fills another thread is at is signalled only once they
    /// are done: the card would read upload memory still being written.
    #[test]
    fn a_gate_is_not_signalled_while_its_fills_are_being_done() {
        static G: Gates = Gates::new(&TEST_BELL, short);
        let gate = Arc::new(Gate::new(1, 0, Vec::new(), Vec::new()));
        gate.state.store(FILLING, Ordering::Release);
        G.pending.add(gate.clone());
        let told = Mutex::new(None);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(60));
                gate.state.store(FILLED, Ordering::Release);
            });
            gate.release(&G, &|value| {
                *told.lock().unwrap() = Some((value, gate.state.load(Ordering::Acquire)))
            });
        });
        assert_eq!(*told.lock().unwrap(), Some((1, FILLED)));
        assert!(G.pending.empty());
    }

    /// A plan dropped before its wait was queued (a panic between) gives its
    /// value up: it is no longer pending, and the next gate's signal does not
    /// wait for it. One whose wait was queued is not given up.
    #[test]
    fn a_plan_dropped_before_it_was_sent_gives_its_value_up() {
        static G: Gates = Gates::new(&TEST_BELL, short);
        let dropped = Arc::new(Gate::new(1, 0, Vec::new(), vec![(0x1000, 0x1100)]));
        assert!(register_then_look(&G.pending, &dropped, |_| false));
        let plan = Plan {
            gate: dropped.clone(),
            taken: Vec::new(),
            first: First::Other,
            gates: &G,
        };
        let later = Arc::new(Gate::new(2, 0, Vec::new(), Vec::new()));
        later.sent.store(true, Ordering::Release);
        G.pending.add(later.clone());
        drop(plan);
        assert_eq!(G.done.get(), 1);
        assert!(!overlaps(&G.pending.lock(), 0x1000, 0x1100));
        let began = std::time::Instant::now();
        assert!(later.signal_with(&G, &|_| {}));
        assert!(began.elapsed() < short());
        assert!(G.pending.empty());
        let sent = Arc::new(Gate::new(3, 0, Vec::new(), Vec::new()));
        sent.sent.store(true, Ordering::Release);
        G.pending.add(sent.clone());
        drop(Plan {
            gate: sent.clone(),
            taken: Vec::new(),
            first: First::Other,
            gates: &G,
        });
        assert_eq!(G.done.get(), 2);
        assert!(!G.pending.empty());
        assert!(!sent.signalled.load(Ordering::Acquire));
        G.pending.remove(&sent);
    }

    /// V3: the watchdog's clock starts when the card has passed the last
    /// flight ahead, not at the submission; a landing that goes on keeps it
    /// from firing, for at most `SLOW` limits.
    #[test]
    fn the_watchdog_counts_from_the_card_passing_the_flights_ahead() {
        let gate = Gate::new(1, 10, Vec::new(), Vec::new());
        // However long the card takes for the flights ahead: not overdue.
        assert!(!gate.overdue(9, 1_000, 0, 100));
        assert!(!gate.overdue(9, 50_000_000, 0, 100));
        // Passed at 50,000,000 (seen then): due 100 us later.
        assert!(!gate.overdue(10, 50_000_000, 0, 100));
        assert!(!gate.overdue(12, 50_000_099, 0, 100));
        assert!(gate.overdue(12, 50_000_100, 0, 100));
        // The landing moves at 1,090 and 1,150, then stalls.
        let slow = Gate::new(1, 10, Vec::new(), Vec::new());
        assert!(!slow.overdue(10, 1_000, 7, 100));
        assert!(!slow.overdue(10, 1_090, 8, 100));
        assert!(!slow.overdue(10, 1_150, 9, 100));
        assert!(!slow.overdue(10, 1_249, 9, 100));
        assert!(slow.overdue(10, 1_250, 9, 100));
        // A landing that never stops moving: at most `SLOW` limits.
        let busy = Gate::new(1, 10, Vec::new(), Vec::new());
        let end = 1_000 + u64::from(SLOW) * 100;
        for now in (1_000..end).step_by(50) {
            assert!(!busy.overdue(10, now, now, 100));
        }
        assert!(busy.overdue(10, end, end, 100));
    }

    /// A lazy read-back goes behind the first gate the card may stand at:
    /// the lowest one sent that our fence has not reached; with none, on the
    /// drawing queue. With the switch off (the tests run without it) it is
    /// always the drawing queue, as before, and nothing is held.
    #[test]
    fn a_lazy_read_back_goes_behind_the_first_gate_the_card_may_stand_at() {
        assert_eq!(first_held([4, 5, 6].into_iter(), 3), Some(4));
        assert_eq!(first_held([6, 4, 5].into_iter(), 4), Some(5));
        assert_eq!(first_held([4, 5].into_iter(), 5), None);
        assert_eq!(first_held(std::iter::empty(), 0), None);
        assert!(matches!(lazy_behind(), LazyBehind::Queue(None)));
    }

    #[test]
    fn the_gate_refuses_to_start_without_what_it_needs() {
        let all = Switches {
            timing: false,
            relay: true,
            exact: true,
            late_exact: true,
            copy: true,
            card_steps: 0,
            lazy: false,
            lazy_queue: false,
        };
        assert_eq!(refusal(all), None);
        // Lazy copy-back with its read-backs off the drawing queue.
        assert_eq!(
            refusal(Switches {
                lazy: true,
                lazy_queue: true,
                ..all
            }),
            None
        );
        for off in [
            Switches {
                timing: true,
                ..all
            },
            Switches {
                relay: false,
                ..all
            },
            Switches {
                exact: false,
                ..all
            },
            Switches {
                late_exact: false,
                ..all
            },
            Switches { copy: false, ..all },
            Switches {
                card_steps: 1,
                ..all
            },
            Switches { lazy: true, ..all },
        ] {
            assert!(refusal(off).is_some());
        }
        assert!(
            refusal(Switches { lazy: true, ..all })
                .unwrap()
                .contains("VICTORY_LAZY_COPY_QUEUE=1")
        );
        assert!(
            refusal(Switches {
                late_exact: false,
                ..all
            })
            .unwrap()
            .contains("VICTORY_LATE_WAIT")
        );
        // Not asked for (the tests run without the switch): off, and a
        // submission a gate would take waits as before.
        assert!(!on());
        let mut dry = Dry {
            why: WHY_READ,
            refused: 0,
            fills: 1,
            bytes: 16,
            last: 3,
            gated: false,
            first: First::Other,
            copy_kept: None,
            by_copies: false,
            spared: false,
        };
        assert!(dry.gates());
        // Nor does it take buffer copies.
        assert!(!copies_on());
        assert!(hold_back(&mut dry, 3).is_none());
        assert!(!dry.gated);
        assert!(gate_sources().is_none());
    }

    /// A host copy over `len` bytes at `at` that steps may name, on the
    /// software adapter (none without it).
    fn named(at: usize, len: usize) -> Option<Arc<crate::shadow::Shadow>> {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        let adapter = warp_adapter().ok()?;
        // SAFETY: plain D3D12 objects on the software adapter.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            let device = device?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut made,
                )
                .ok()?;
            Some(Arc::new(crate::shadow::Shadow::for_steps(
                made?, at as u64, len as u64,
            )))
        }
    }

    /// `VICTORY_FILL_GATE_COPY`: a title buffer copy that flights stop is
    /// taken with the fills, in step order, its destination with the
    /// sources; it keeps the old wait if another step of its submission
    /// reads or writes its destination or writes its source, unless that
    /// step is one the gate takes too (done in step order by the relay); a
    /// refresh or shader write of what it touches keeps it too. Without the
    /// switch it is refused as before.
    #[test]
    fn a_gate_takes_a_blocked_buffer_copy_unless_its_submission_touches_it() {
        let written = [(0x1000, 0x2000)];
        let take =
            |runs: Vec<Vec<Step>>| -> (u32, Vec<usize>, Vec<(usize, usize)>, Vec<(usize, usize)>) {
                let mut s = Scratch::new();
                let steps = steps_of(&runs);
                let (mut refused, ..) = look(&mut s, &written, &steps, true);
                if !s.copies.is_empty() && copies_kept(&s, &steps, &[]).is_some() {
                    refused |= Refused::COPY;
                }
                (refused, s.copies, s.dsts, s.places)
            };
        // The copy into the ring, between fills of what it writes and of
        // what is beside it: all three taken, in step order.
        let (refused, copies, dsts, places) = take(vec![vec![
            fill(0x9000, 0x1800, 0x10),
            Step::Copy(0x1800, 0x7000, 0x10),
            fill(0x9100, 0x1800, 0x10),
        ]]);
        assert_eq!(refused, 0);
        assert_eq!(copies, [1]);
        assert_eq!(dsts, [(0x1800, 0x1810)]);
        assert_eq!(places, [(0, 0), (0, 1), (0, 2)]);
        // Without the switch: refused, as before.
        let runs = vec![vec![Step::Copy(0x1800, 0x7000, 0x10)]];
        let mut s = Scratch::new();
        assert_eq!(
            look(&mut s, &written, &steps_of(&runs), false).0,
            Refused::COPY
        );
        assert!(s.copies.is_empty() && s.fills.is_empty());
        // A copy out of what flights write into memory they do not: a fill
        // of its destination is done on the CPU at submission, before it.
        let kept = |steps: Vec<Step>| take(vec![steps]).0;
        assert_eq!(
            kept(vec![
                Step::Copy(0x3000, 0x1800, 0x10),
                fill(0x9000, 0x3008, 0x10)
            ]),
            Refused::COPY
        );
        assert_eq!(
            kept(vec![
                Step::Copy(0x3000, 0x1800, 0x10),
                fill(0x9000, 0x3010, 0x10)
            ]),
            0
        );
        // Another copy on the CPU writing its source, or reading or writing
        // its destination; a host read of its destination; a step of ours.
        assert_eq!(
            kept(vec![
                Step::Copy(0x1800, 0x7000, 0x10),
                Step::Copy(0x7008, 0x8000, 0x4)
            ]),
            Refused::COPY
        );
        assert_eq!(
            kept(vec![
                Step::Copy(0x3000, 0x1800, 0x10),
                Step::Copy(0x8000, 0x3000, 0x4)
            ]),
            Refused::COPY
        );
        assert_eq!(
            kept(vec![
                Step::Copy(0x3000, 0x1800, 0x10),
                Step::Host(Box::new(|| {}), (0x3004, 0x3008))
            ]),
            Refused::COPY
        );
        assert_ne!(
            kept(vec![
                Step::Copy(0x1800, 0x7000, 0x10),
                Step::Run(Box::new(|| {}))
            ]) & Refused::COPY,
            0
        );
        // A destination in a host copy in the card's memory: the copy's bytes
        // go to the card with this submission's sends only on the CPU path.
        let runs = vec![vec![Step::Copy(0x1800, 0x7000, 0x10)]];
        let mut s = Scratch::new();
        let steps = steps_of(&runs);
        let _ = look(&mut s, &written, &steps, true);
        assert_eq!(copies_kept(&s, &steps, &[]), None);
        assert_eq!(
            copies_kept(&s, &steps, &[(0x1000, 0x2000)]),
            Some(Kept::Carded)
        );
        assert_eq!(
            copies_kept(&s, &steps, &[(0x1808, 0x1809)]),
            Some(Kept::Carded)
        );
        assert_eq!(
            copies_kept(&s, &steps, &[(0x1810, 0x2000), (0x6000, 0x7100)]),
            None
        );
        // A refresh of its destination; a shader write of its source.
        let Some(shadow) = named(0x1000, 0x8000) else {
            return;
        };
        assert_eq!(
            kept(vec![
                Step::Copy(0x3000, 0x1800, 0x10),
                Step::Refresh(shadow.clone(), 0x2ff0, 0x20)
            ]),
            Refused::COPY
        );
        assert_eq!(
            kept(vec![
                Step::Copy(0x3000, 0x1800, 0x10),
                Step::Refresh(shadow.clone(), 0x4000, 0x20)
            ]),
            0
        );
        assert_eq!(
            kept(vec![
                Step::Copy(0x3000, 0x1800, 0x10),
                Step::GpuWrite(shadow.clone(), 0x17f0, 0x20)
            ]),
            Refused::COPY
        );
        assert_eq!(
            kept(vec![
                Step::GpuWrite(shadow.clone(), 0x7000, 0x20),
                Step::Copy(0x1800, 0x7010, 0x10)
            ]),
            Refused::COPY
        );
    }

    /// A later submission's refresh, shader write or copy at its place over
    /// a gated copy's destination keeps behind that gate's copy; fills and
    /// copies (stopped by the flights' writes instead) and what lies beside
    /// do not.
    #[test]
    fn a_later_read_of_a_gated_copys_destination_waits_for_that_gate() {
        let a = Arc::new(
            Gate::new(1, 0, Vec::new(), Vec::new()).with_copies(vec![0], vec![(0x1800, 0x1810)]),
        );
        let b = Arc::new(
            Gate::new(2, 0, Vec::new(), Vec::new()).with_copies(vec![0], vec![(0x5000, 0x5100)]),
        );
        let gates = [a, b];
        let Some(shadow) = named(0x1000, 0x8000) else {
            return;
        };
        let hits = |steps: Vec<Step>| {
            let runs = vec![steps];
            let mut hit = Vec::new();
            let any = reads_behind(&gates, &mut hit, &steps_of(&runs));
            assert_eq!(any, hit.iter().any(|&h| h));
            hit
        };
        assert_eq!(
            hits(vec![Step::Refresh(shadow.clone(), 0x1000, 0x1000)]),
            [true, false]
        );
        assert_eq!(
            hits(vec![Step::GpuWrite(shadow.clone(), 0x50f0, 0x20)]),
            [false, true]
        );
        assert_eq!(
            hits(vec![Step::Refresh(shadow.clone(), 0x2000, 0x1000)]),
            [false, false]
        );
        assert_eq!(
            hits(vec![
                fill(0x9000, 0x1800, 0x10),
                Step::Copy(0x5000, 0x7000, 0x10),
                Step::Host(Box::new(|| {}), (0x1800, 0x1810))
            ]),
            [false, false]
        );
    }

    /// The relay does a gate's copies in step order with its fills: a fill
    /// ahead of a copy reads what was there before it, one behind it what it
    /// put there; and the copies' destinations are told as written by flights
    /// until it does.
    #[test]
    fn a_gate_does_its_copies_in_step_order_with_its_fills() {
        let mut ring = vec![0x11u8; 64];
        let from = [0x22u8; 64];
        let mut ahead = vec![0u8; 16];
        let mut behind = vec![0u8; 16];
        let (ring_at, from_at) = (ring.as_mut_ptr() as usize, from.as_ptr() as usize);
        let gate = Gate::new(
            1,
            0,
            vec![
                (ahead.as_mut_ptr() as usize, ring_at, 16),
                (ring_at, from_at, 16),
                (behind.as_mut_ptr() as usize, ring_at, 16),
            ],
            vec![(ring_at, ring_at + 16), (from_at, from_at + 16)],
        )
        .with_copies(vec![1], vec![(ring_at, ring_at + 16)]);
        assert_eq!(gate.copy_dsts(), [(ring_at, ring_at + 16)]);
        assert!(!gate.done());
        assert!(gate.fill(&TEST_BELL, &|| true));
        assert!(
            ahead.iter().all(|&b| b == 0x11),
            "the fill ahead read what was there"
        );
        assert!(ring[..16].iter().all(|&b| b == 0x22) && ring[16..].iter().all(|&b| b == 0x11));
        assert!(
            behind.iter().all(|&b| b == 0x22),
            "the fill behind read what the copy put"
        );
        assert!(gate.done());
        assert!(!gate.fill(&TEST_BELL, &|| true), "once");
    }

    /// A gate done before the relay met it (the watchdog's release, the
    /// flights ahead not merged) does its fills but not its title buffer
    /// copies: they would read, or be overwritten by, what those flights
    /// merge after them. It is signalled (the card goes on) but stays pending,
    /// not done, until the relay meets it: then the copies are done, behind
    /// the merge, and it is no longer pending.
    #[test]
    fn a_gate_done_before_the_relay_met_it_leaves_its_copies_to_the_relay() {
        static G: Gates = Gates::new(&TEST_BELL, short);
        let mut ring = vec![0x11u8; 64];
        let from = [0x22u8; 64];
        let mut ahead = vec![0u8; 16];
        let mut behind = vec![0u8; 16];
        let (ring_at, from_at) = (ring.as_mut_ptr() as usize, from.as_ptr() as usize);
        let gate = Arc::new(
            Gate::new(
                1,
                0,
                vec![
                    (ahead.as_mut_ptr() as usize, ring_at, 16),
                    (ring_at, from_at, 16),
                    (behind.as_mut_ptr() as usize, ring_at, 16),
                ],
                vec![(ring_at, ring_at + 16), (from_at, from_at + 16)],
            )
            .with_copies(vec![1], vec![(ring_at, ring_at + 16)]),
        );
        G.pending.add(gate.clone());
        let told = Mutex::new(Vec::new());
        gate.release(&G, &|value| told.lock().unwrap().push(value));
        assert_eq!(*told.lock().unwrap(), [1], "signalled: the card goes on");
        assert!(ahead.iter().all(|&b| b == 0x11) && behind.iter().all(|&b| b == 0x11));
        assert!(
            ring.iter().all(|&b| b == 0x11),
            "the copy is not done early"
        );
        assert!(!gate.done(), "later readers and writers still wait for it");
        assert!(!G.pending.empty(), "still pending, for them");
        // The relay meets it: the copy now, and it is done.
        gate.run_in(&G);
        assert!(ring[..16].iter().all(|&b| b == 0x22) && ring[16..].iter().all(|&b| b == 0x11));
        assert!(gate.done());
        assert!(G.pending.empty());
        assert_eq!(told.lock().unwrap().len(), 1, "signalled once");
        // A gate the relay had met before another did it does its copies
        // with its fills.
        let mut ring = vec![0x11u8; 16];
        let ring_at = ring.as_mut_ptr() as usize;
        let met = Arc::new(
            Gate::new(
                2,
                0,
                vec![(ring_at, from_at, 16)],
                vec![(ring_at, ring_at + 16)],
            )
            .with_copies(vec![0], vec![(ring_at, ring_at + 16)]),
        );
        G.pending.add(met.clone());
        met.reached.store(1, Ordering::Release);
        met.release(&G, &|_| {});
        assert!(ring.iter().all(|&b| b == 0x22));
        assert!(met.done());
        assert!(G.pending.empty());
    }

    /// An owed copy is never lost: the relay meets a gate whose fills another
    /// thread is at without the copies (the watchdog did it before the relay
    /// met it), gives its bounded wait for them up and goes on, and the gate
    /// stays pending; the thread at the fills then finds the relay has met
    /// the gate and does the copies itself, behind its fills.
    #[test]
    fn an_owed_copy_is_done_by_the_thread_at_the_fills_when_the_relay_went_on() {
        static G: Gates = Gates::new(&TEST_BELL, short);
        let mut ring = vec![0x11u8; 32];
        let from = [0x22u8; 16];
        let mut ahead = vec![0u8; 16];
        let (ring_at, from_at) = (ring.as_mut_ptr() as usize, from.as_ptr() as usize);
        let gate = Arc::new(
            Gate::new(
                1,
                0,
                vec![
                    (ahead.as_mut_ptr() as usize, ring_at, 16),
                    (ring_at, from_at, 16),
                ],
                vec![(ring_at, ring_at + 16), (from_at, from_at + 16)],
            )
            .with_copies(vec![1], vec![(ring_at, ring_at + 16)]),
        );
        G.pending.add(gate.clone());
        let (decided, at_fills) = std::sync::mpsc::channel::<bool>();
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let told = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            let filler = scope.spawn(|| {
                AT_FILLS.set(Some(Box::new(move |with_copies| {
                    decided.send(with_copies).unwrap();
                    gone.recv().unwrap();
                })));
                gate.release(&G, &|value| told.lock().unwrap().push(value));
                AT_FILLS.set(None);
            });
            assert!(
                !at_fills.recv().unwrap(),
                "at the fills without the copies: the relay had not met the gate"
            );
            // The relay meets it, waits for the fills at most its bound, and
            // goes on: signalled, the copy not done, still pending.
            let began = std::time::Instant::now();
            gate.run_in(&G);
            assert!(began.elapsed() >= bound(short()));
            assert!(gate.signalled.load(Ordering::SeqCst));
            assert!(!gate.done());
            assert!(!G.pending.empty(), "pending while its fills are being done");
            go.send(()).unwrap();
            filler.join().unwrap();
        });
        assert!(
            told.lock().unwrap().is_empty(),
            "signalled once, by the relay"
        );
        assert!(
            ahead.iter().all(|&b| b == 0x11),
            "the fill read what was there before the copy"
        );
        assert!(
            ring[..16].iter().all(|&b| b == 0x22) && ring[16..].iter().all(|&b| b == 0x11),
            "the copy is done, by the thread at the fills"
        );
        assert!(gate.done());
        assert!(G.pending.empty());
        assert!(!gate.owed.load(Ordering::SeqCst));
    }

    /// A gate with one fill ahead of one title buffer copy (16 bytes each),
    /// value 1: the ring the copy writes (32 bytes of 0x11; the copy puts
    /// 0x22 in its first 16) and the fill's upload memory.
    fn gate_with_a_copy(ring: &mut [u8], from: &[u8; 16], ahead: &mut [u8]) -> Arc<Gate> {
        let (ring_at, from_at) = (ring.as_mut_ptr() as usize, from.as_ptr() as usize);
        Arc::new(
            Gate::new(
                1,
                0,
                vec![
                    (ahead.as_mut_ptr() as usize, ring_at, 16),
                    (ring_at, from_at, 16),
                ],
                vec![(ring_at, ring_at + 16), (from_at, from_at + 16)],
            )
            .with_copies(vec![1], vec![(ring_at, ring_at + 16)]),
        )
    }

    /// The relay meets a gate whose fills another thread is doing without
    /// the copies, and sees them done within its bound: it does the copies
    /// owed itself before it signals and goes on. The thread at the fills
    /// hands them over only to a relay that gave its wait up, so the relay
    /// never goes on (lands, tells the title) with the copy still being made.
    #[test]
    fn a_relay_that_saw_the_fills_done_does_the_owed_copies_before_it_goes_on() {
        static G: Gates = Gates::new(&TEST_BELL, short);
        let mut ring = vec![0x11u8; 32];
        let from = [0x22u8; 16];
        let mut ahead = vec![0u8; 16];
        let gate = gate_with_a_copy(&mut ring, &from, &mut ahead);
        let ring_at = ring.as_ptr() as usize;
        G.pending.add(gate.clone());
        let (filled, at_filled) = std::sync::mpsc::channel::<()>();
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let handed = Arc::new(AtomicBool::new(false));
        let copied_when_gone_on = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let filler = scope.spawn(|| {
                let handed = handed.clone();
                AT_FILLED.set(Some(Box::new(move || {
                    filled.send(()).unwrap();
                    gone.recv().unwrap();
                })));
                AT_HANDING.set(Some(Box::new(move || handed.store(true, Ordering::SeqCst))));
                gate.release(&G, &|_| {});
                AT_FILLED.set(None);
                AT_HANDING.set(None);
            });
            // The filler has done the fills without the copies (the relay had
            // not met the gate) and owes them; it has not rung FILLED yet.
            at_filled.recv().unwrap();
            let relay = scope.spawn(|| {
                gate.run_with(&G, &|_| {});
                // SAFETY: the test's ring, alive for the scope.
                let ring = unsafe { std::slice::from_raw_parts(ring_at as *const u8, 16) };
                copied_when_gone_on.store(ring.iter().all(|&b| b == 0x22), Ordering::SeqCst);
            });
            while gate.reached.load(Ordering::SeqCst) == 0 {
                std::thread::yield_now();
            }
            // The relay is in its wait for the fills, well within its bound.
            std::thread::sleep(std::time::Duration::from_millis(5));
            go.send(()).unwrap();
            relay.join().unwrap();
            filler.join().unwrap();
        });
        assert!(
            copied_when_gone_on.load(Ordering::SeqCst),
            "the relay went on only after the copy"
        );
        assert!(
            !handed.load(Ordering::SeqCst),
            "the filler did not take the copies from a relay that waited"
        );
        assert_eq!(gate.gave_up.load(Ordering::SeqCst), 0);
        assert!(ring[..16].iter().all(|&b| b == 0x22) && ring[16..].iter().all(|&b| b == 0x11));
        assert!(ahead.iter().all(|&b| b == 0x11));
        assert!(gate.done());
        assert!(G.pending.empty());
    }

    /// A gate done in place ([`in_place`]) whose fills another took first
    /// without the copies (a later gate's signal past its bound releases the
    /// gates below it): the copies owed are not lost. Done by the in-place
    /// side once the fills are done; or, if its bounded wait for them gives
    /// up, by the thread at the fills.
    #[test]
    fn an_in_place_gate_whose_fills_another_took_does_its_owed_copies() {
        static G: Gates = Gates::new(&TEST_BELL, short);
        let from = [0x22u8; 16];
        // The release is done before the gate is met in place.
        let mut ring = vec![0x11u8; 32];
        let mut ahead = vec![0u8; 16];
        let gate = gate_with_a_copy(&mut ring, &from, &mut ahead);
        G.pending.add(gate.clone());
        gate.release(&G, &|_| {});
        assert!(
            ring.iter().all(|&b| b == 0x11),
            "released before it was met: no copy"
        );
        assert!(gate.owed.load(Ordering::SeqCst));
        gate.met_in_place(&G);
        assert!(ring[..16].iter().all(|&b| b == 0x22) && ring[16..].iter().all(|&b| b == 0x11));
        assert!(gate.done());
        assert!(G.pending.empty());
        // The release is at the fills while the gate is met in place: its wait
        // gives up, and the thread at the fills does the copies.
        let mut ring = vec![0x11u8; 32];
        let mut ahead = vec![0u8; 16];
        let gate = gate_with_a_copy(&mut ring, &from, &mut ahead);
        G.pending.add(gate.clone());
        let (decided, at_fills) = std::sync::mpsc::channel::<bool>();
        let (go, gone) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let filler = scope.spawn(|| {
                AT_FILLS.set(Some(Box::new(move |with_copies| {
                    decided.send(with_copies).unwrap();
                    gone.recv().unwrap();
                })));
                gate.release(&G, &|_| {});
                AT_FILLS.set(None);
            });
            assert!(!at_fills.recv().unwrap(), "not met yet: without the copies");
            gate.met_in_place(&G);
            assert!(gate.gave_up.load(Ordering::SeqCst) != 0);
            assert!(!gate.done());
            assert!(!G.pending.empty());
            go.send(()).unwrap();
            filler.join().unwrap();
        });
        assert!(ring[..16].iter().all(|&b| b == 0x22) && ring[16..].iter().all(|&b| b == 0x11));
        assert!(gate.done());
        assert!(G.pending.empty());
    }

    /// What the gate stands on, on the software adapter: a queue waits on a
    /// fence the CPU signals, and a copy queued behind the wait reads upload
    /// memory when it runs, not when it was queued (console semantics: notes
    /// 04, P8; notes 02, PRIORITY, P3), so bytes the relay writes after
    /// ExecuteCommandLists and before its signal are the ones the card sees.
    #[test]
    fn warp_a_queue_held_at_a_cpu_signalled_fence_reads_what_was_filled_before_the_signal() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        let _turn = crate::indirect::tests::warp_turn();
        let Ok(adapter) = warp_adapter() else {
            return;
        };
        const LEN: usize = 256;
        // SAFETY: plain D3D12 objects on the software adapter; the mappings
        // hold `LEN` bytes; the event is ours.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: LEN as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made).unwrap();
                made.unwrap()
            };
            let upload = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let back = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut filled = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut filled)).unwrap();
            let filled = filled.cast::<u8>();
            std::ptr::write_bytes(filled, 0x11, LEN);
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(&back, 0, &upload, 0, LEN as u64);
            list.Close().unwrap();
            let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let done: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let resume: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            // As a gated submission goes: the wait, the resume signal (the
            // card's hold, measured), its lists, its signal.
            queue.Wait(&gate, 1).unwrap();
            queue.Signal(&resume, 1).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            queue.Signal(&done, 1).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert_eq!(done.GetCompletedValue(), 0, "the queue must stand at the wait");
            assert_eq!(resume.GetCompletedValue(), 0, "the card has not gone on past the wait");
            // The relay's fill, after the lists were queued, then its signal.
            std::ptr::write_bytes(filled, 0x22, LEN);
            gate.Signal(1).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            done.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, 10_000);
            let _ = windows::Win32::Foundation::CloseHandle(event);
            assert_eq!(done.GetCompletedValue(), 1, "the queue must go on once the CPU signals");
            assert_eq!(resume.GetCompletedValue(), 1, "the resume signal says the card went on past the wait");
            let mut read = std::ptr::null_mut();
            back.Map(0, None, Some(&mut read)).unwrap();
            let read = std::slice::from_raw_parts(read.cast::<u8>().cast_const(), LEN);
            assert!(read.iter().all(|&b| b == 0x22), "the card reads what was filled before the signal");
            back.Unmap(0, None);
            upload.Unmap(0, None);
        }
    }
}

/// [`fill_gate::early`]: runs the gates of `items` that nothing ahead of them
/// in it writes into title memory where they read or write, in order, up to
/// the first that does not qualify; `items` without them.
pub(super) fn early_gates(items: Vec<Late>) -> Vec<Late> {
    if !items.iter().any(|item| matches!(item, Late::Gate(_))) {
        return items;
    }
    let mut ahead: Vec<(usize, usize)> = Vec::new();
    let mut done = vec![false; items.len()];
    for (i, item) in items.iter().enumerate() {
        match item {
            Late::Run(flight) => {
                let narrowed =
                    extent::mode() == extent::Mode::On && flight.narrow_epoch == extent::epoch();
                if narrowed {
                    ahead.extend_from_slice(&flight.narrow);
                } else {
                    ahead.extend(
                        flight
                            .back
                            .iter()
                            .flat_map(|(_, ranges)| ranges.iter().copied()),
                    );
                }
                ahead.extend_from_slice(&flight.texture_back_ranges);
                for &k in &flight.order {
                    for (_, at, [row, rows, pitch]) in &flight.lists[k].host().deferred().backs {
                        if *rows > 0 {
                            ahead.push((*at, *at + (*rows - 1) * *pitch + *row));
                        }
                    }
                }
            }
            Late::Write(at, _, bytes) => ahead.push((*at, *at + *bytes)),
            Late::Signal(..) => {}
            Late::Gate(gate) => {
                if gate.touches(&ahead) {
                    EARLY[1].fetch_add(1, Ordering::Relaxed);
                    break;
                }
                gate.run();
                EARLY[0].fetch_add(1, Ordering::Relaxed);
                done[i] = true;
            }
        }
    }
    items
        .into_iter()
        .zip(done)
        .filter(|(_, done)| !done)
        .map(|(item, _)| item)
        .collect()
}

/// Counts, for a title signal put behind the flights in the air
/// ([`late_signal`]), whether it could have been set at once with nothing the
/// title can read told otherwise: no flight in the air may write title memory
/// (`Line::written`), no fills are held behind one, and what they write when
/// done are values known now (no clocks). All of them, and those on fences a
/// CPU of the title spins on (`crate::fence::asked`). Said every ten seconds.
pub(super) fn early_count(line: &Line, fence: usize) {
    use std::sync::atomic::AtomicU64;
    static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static SAID: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let could = line.written.is_empty()
        && line.line.iter().all(|item| match item {
            Late::Gate(_) => false,
            Late::Write(_, what, _) => matches!(what, crate::queue::Written::Value(_)),
            Late::Run(_) | Late::Signal(..) => true,
        });
    let asked = crate::fence::asked(fence);
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(u64::from(could), Ordering::Relaxed);
    COUNTS[2].fetch_add(u64::from(asked), Ordering::Relaxed);
    COUNTS[3].fetch_add(u64::from(asked && could), Ordering::Relaxed);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if said.is_none_or(|at| now.duration_since(at).as_secs() >= 10) {
        *said = Some(now);
        let [all, all_could, asked, asked_could] =
            std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
        tracing::info!(
            "title signals behind flights, last ten seconds: {all}, {all_could} of them with nothing in the air that writes title memory but known values; on fences a CPU of the title spins on: {asked}, {asked_could}"
        );
    }
}

