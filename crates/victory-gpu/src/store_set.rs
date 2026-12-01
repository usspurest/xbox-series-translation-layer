//! Who declares the shader writes that submissions wait for, and what a
//! per-entry static store set would take off them (`VICTORY_STORE_SET=observe`,
//! off by default; diagnostics builds). Nothing is declared differently.
//!
//! A draw or dispatch declares every buffer range its unordered views show
//! written ([`crate::shadow::Shadow::gpu_writes`]), whether its code stores
//! through them or not. The store set ([`victory_shader::store_set`], from
//! our own decode of the console program) tells, per entry of the console
//! compiler's used-resource list, whether the code can store to it or
//! atomically modify it; it is made with the translation, on the gpu side,
//! and is no part of what is translated (nor of the shader cache's key).
//!
//! In diagnostics builds every declaration through a table names its
//! declarer, (shader, root parameter + dword of the entry), and the
//! frame-rate line's waits for flights name the declarers of the range they
//! read: ranges of a megabyte or more always, all of them when observed.
//! Observed, every 5 s:
//!
//! - the bytes the submissions declare, and those only entries their shader
//!   never stores to declare (what narrowing by the store set would take
//!   off);
//! - the waits for flights for a read whose range only such entries of the
//!   flights in the air declared, what narrowing would spare;
//! - the ranges only such entries of the landing flights declared that the
//!   card's compare looked through, and of them those it found written
//!   anyway (a store set that is wrong: must stay 0, out of more than 0
//!   compared);
//!
//! with the run's totals. A range is classed by the declarations of the
//! flights themselves ([`Classes`], from each list's declared writes, which
//! hold every way a submission declares a range written: views, copies done
//! on the card, by-address results, fills): only-never when no declaration
//! of those flights but by an entry never stored to covers it. The registry
//! of declarers only names them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) use victory_shader::store_set::StoreSet;

/// Whether the store set is observed (`VICTORY_STORE_SET=observe`; only in
/// diagnostics builds).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_STORE_SET").ok().as_deref() {
        None | Some("" | "0") => false,
        Some("observe") if cfg!(feature = "diagnostics") => {
            tracing::info!(
                "the store set is observed (VICTORY_STORE_SET=observe): per shader, the table entries its code never stores \
                 to; declared writes and waits for flights counted by them, nothing declared differently"
            );
            true
        }
        Some("observe") => {
            tracing::warn!("VICTORY_STORE_SET=observe counts only in diagnostics builds: nothing observed");
            false
        }
        Some(other) => {
            tracing::warn!(value = other, "VICTORY_STORE_SET: only 'observe' is known; nothing observed");
            false
        }
    })
}

/// The store set of a container's programs: the one translated (the first
/// vertex, pixel, mesh or compute program, whose used-resource list the draws
/// go by), unknown if another of them can store.
pub(crate) fn of(
    programs: &[victory_shader::NativeProgram],
    stores: impl Fn(&victory_shader::NativeProgram) -> bool,
) -> StoreSet {
    use victory_shader::HwStage;
    let main = programs.iter().position(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
        )
    });
    let Some(main) = main else {
        return StoreSet::unknown(0, "no program of the kinds translated");
    };
    if programs
        .iter()
        .enumerate()
        .any(|(i, p)| i != main && stores(p))
    {
        return StoreSet::unknown(
            programs[main].used.len(),
            "another program of the container stores",
        );
    }
    victory_shader::store_set::of_program(&programs[main])
}

/// Shaders whose store set is known, of them those with unordered entries
/// never stored to, those entries, and shaders whose set is unknown.
static SHADERS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A shader was translated: its store set counted, and its never-stored
/// unordered entries logged once.
pub(crate) fn translated(
    hash: &str,
    used: &[victory_shader::UsedResource],
    set: Option<&StoreSet>,
) {
    use victory_shader::ResourceType;
    let Some(set) = set else {
        return;
    };
    if let Some(why) = set.unknown {
        SHADERS[3].fetch_add(1, Relaxed);
        tracing::debug!(hash, why, "store set unknown (VICTORY_STORE_SET=observe)");
        return;
    }
    SHADERS[0].fetch_add(1, Relaxed);
    let never: Vec<String> = used
        .iter()
        .enumerate()
        .filter(|(i, u)| u.kind == ResourceType::Uav && set.never_stored(*i))
        .map(|(_, u)| format!("s{}+{}", u.slot, u.table_offset_dwords))
        .collect();
    if !never.is_empty() {
        SHADERS[1].fetch_add(1, Relaxed);
        SHADERS[2].fetch_add(never.len() as u64, Relaxed);
        tracing::info!(
            hash,
            entries = never.join(" "),
            "store set: unordered entries the shader's code never stores to (VICTORY_STORE_SET=observe)"
        );
    }
}

/// `v` (from, to) sorted and joined, the empty ones left out.
fn join(v: &mut Vec<(usize, usize)>) {
    v.retain(|r| r.0 < r.1);
    v.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(v.len());
    for &(a, b) in v.iter() {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    *v = out;
}

/// The declared writes of a flight's lists, classed: the ranges only table
/// entries their shader never stores to declared, and the others; each
/// sorted and joined.
#[derive(Default, Debug)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) struct Classes {
    never: Vec<(usize, usize)>,
    stored: Vec<(usize, usize)>,
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
impl Classes {
    /// Of declarations (from, bytes, whether only an entry never stored to
    /// declared it), as a list keeps them.
    pub(crate) fn of<'a>(declared: impl IntoIterator<Item = &'a (usize, usize, bool)>) -> Classes {
        let mut c = Classes::default();
        for &(at, len, only) in declared {
            if only { &mut c.never } else { &mut c.stored }.push((at, at.saturating_add(len)));
        }
        join(&mut c.never);
        join(&mut c.stored);
        c
    }

    /// What declares `[from, to)` among `all`: some declaration not by a
    /// never-stored entry (`Some(false)`), only never-stored entries'
    /// (`Some(true)`), or none (`None`).
    pub(crate) fn over<'a>(
        all: impl IntoIterator<Item = &'a Classes> + Clone,
        from: usize,
        to: usize,
    ) -> Option<bool> {
        let hits = |v: &[(usize, usize)]| {
            let i = v.partition_point(|r| r.1 <= from);
            v.get(i).is_some_and(|r| r.0 < to)
        };
        if all.clone().into_iter().any(|c| hits(&c.stored)) {
            return Some(false);
        }
        all.into_iter().any(|c| hits(&c.never)).then_some(true)
    }
}

/// Bytes of `never` that no range of `stored` covers. Both are (from, to).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn only_never(mut never: Vec<(usize, usize)>, mut stored: Vec<(usize, usize)>) -> u64 {
    join(&mut never);
    join(&mut stored);
    let mut bytes = 0u64;
    let mut k = 0;
    for (a, b) in never {
        while k < stored.len() && stored[k].1 <= a {
            k += 1;
        }
        let mut at = a;
        let mut j = k;
        while at < b {
            match stored.get(j) {
                Some(&(s, e)) if s < b => {
                    if s > at {
                        bytes += (s - at) as u64;
                    }
                    at = at.max(e);
                    j += 1;
                }
                _ => {
                    bytes += (b - at) as u64;
                    at = b;
                }
            }
        }
    }
    bytes
}

/// Bytes of the union of `ranges`.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn joined_bytes(ranges: Vec<(usize, usize)>) -> u64 {
    only_never(ranges, Vec::new())
}

#[cfg(feature = "diagnostics")]
pub(crate) use observe::*;

#[cfg(feature = "diagnostics")]
mod observe {
    use super::*;
    use crate::pipeline::Shader;
    use std::cell::Cell;
    use std::collections::{BTreeMap, HashMap};
    use std::sync::{Arc, Mutex};

    /// Declared ranges this big are named whether observed or not (as
    /// before: the frame-rate line's "a megabyte or more").
    const WIDE: u64 = 1 << 20;
    /// The smaller ones kept at most (observed): some are not kept past it.
    const SMALL_MOST: usize = 1 << 19;
    /// Declarations not made again for this many frames are forgotten.
    const KEEP: u64 = 16;

    thread_local! {
        /// While a stage's tables are walked (`State::tables`): its shader
        /// (null when none). A pointer, not a count of the shader's: it is
        /// set and cleared around every stage of every draw.
        static STAGE: Cell<*const Shader> = const { Cell::new(std::ptr::null()) };
        /// While a range is declared: whether only an entry its shader
        /// never stores to declares it ([`declaring`]).
        static NEVER: Cell<bool> = const { Cell::new(false) };
    }

    /// The stage whose tables are walked now; `None` after.
    pub(crate) fn stage(shader: Option<&Arc<Shader>>) {
        STAGE.set(shader.map_or(std::ptr::null(), Arc::as_ptr));
    }

    /// What declares a range written.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub(crate) enum Who {
        /// A root view of the pipeline (its address).
        Root(usize),
        /// A view at an entry of a stage's table: the shader (by address),
        /// root parameter, dword of the entry, and whether the shader's
        /// code never stores to that entry.
        Entry {
            shader: usize,
            slot: u8,
            dword: u32,
            never: bool,
        },
        /// A view in a table no entry of a known stage names.
        Table,
    }

    struct Declared {
        /// Since the last frame-rate line.
        n: u64,
        /// The last frame it was declared in.
        frame: u64,
        label: String,
    }

    type Key = (usize, usize, Who);

    #[derive(Default)]
    struct Registry {
        big: HashMap<Key, Declared>,
        small: BTreeMap<Key, Declared>,
        /// Small declarations not kept (more than [`SMALL_MOST`]).
        dropped: u64,
    }

    impl Registry {
        /// The declarations over `[from, to)`.
        fn over(&self, from: usize, to: usize) -> impl Iterator<Item = (&Key, &Declared)> {
            let low = (from.saturating_sub(WIDE as usize), 0, Who::Root(0));
            let small = self.small.range(low..(to, 0, Who::Root(0)));
            self.big
                .iter()
                .chain(small)
                .filter(move |(k, _)| k.0 < to && from < k.1)
        }
    }

    static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

    fn record(address: u64, len: u64, who: Who, label: impl FnOnce() -> String) {
        let observed = on();
        if len < WIDE && !observed {
            return;
        }
        let key = (address as usize, (address + len) as usize, who);
        let frame = crate::frame::current();
        let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let r = r.get_or_insert_with(Registry::default);
        let small = len < WIDE;
        if small && r.small.len() >= SMALL_MOST && !r.small.contains_key(&key) {
            r.dropped += 1;
            return;
        }
        let made = || Declared {
            n: 0,
            frame,
            label: label(),
        };
        let e = if small {
            r.small.entry(key).or_insert_with(made)
        } else {
            r.big.entry(key).or_insert_with(made)
        };
        e.n += 1;
        e.frame = frame;
    }

    /// A draw or dispatch declares `len` bytes at `address` written through a
    /// root view of `pipeline`.
    pub(crate) fn declared_root(address: u64, len: u64, pipeline: usize) {
        record(address, len, Who::Root(pipeline), || {
            crate::pipeline::host_pipeline(pipeline as crate::object::This).map_or_else(
                String::new,
                |p| {
                    p.stages
                        .iter()
                        .map(|s| s.shader.hash.to_string())
                        .collect::<Vec<_>>()
                        .join("+")
                },
            )
        });
    }

    /// While it lives, the range declared is told to the list as one only an
    /// entry its shader never stores to declares ([`never_now`]).
    pub(crate) struct Declaring(bool);

    impl Drop for Declaring {
        fn drop(&mut self) {
            if self.0 {
                NEVER.set(false);
            }
        }
    }

    /// A draw or dispatch declares `len` bytes at `address` written through
    /// a view in a table: at `at` (root parameter, dword) of the stage whose
    /// tables are walked, if known.
    pub(crate) fn declaring(address: u64, len: u64, at: Option<(u8, u32)>) -> Declaring {
        if len < WIDE && !on() {
            return Declaring(false);
        }
        let stage = STAGE.get();
        // SAFETY: set by `stage` from a stage the draw holds while its
        // tables are walked, and cleared after; this is called inside.
        let stage = (!stage.is_null()).then(|| unsafe { &*stage });
        let (who, shader) = match (stage, at) {
            (Some(shader), Some((slot, dword))) => {
                let never = on() && never_stored(shader, slot, dword);
                let who = Who::Entry {
                    shader: std::ptr::from_ref(shader) as usize,
                    slot,
                    dword,
                    never,
                };
                (who, Some(shader))
            }
            _ => (Who::Table, None),
        };
        record(address, len, who, || match (who, shader) {
            (
                Who::Entry {
                    slot, dword, never, ..
                },
                Some(s),
            ) => {
                format!(
                    "{} s{slot}+{dword}{}",
                    s.hash,
                    if never { " (never stored)" } else { "" }
                )
            }
            _ => "a view in a table".into(),
        });
        let never = matches!(who, Who::Entry { never: true, .. });
        if never {
            NEVER.set(true);
        }
        Declaring(never)
    }

    /// Whether the range being declared now is one only an entry its shader
    /// never stores to declares.
    pub(crate) fn never_now() -> bool {
        NEVER.get()
    }

    /// Whether every entry of `shader`'s used-resource list at the
    /// descriptor `dword` of root parameter `slot` is one its code never
    /// stores to (and there is one).
    fn never_stored(shader: &Shader, slot: u8, dword: u32) -> bool {
        use victory_shader::RootType;
        let Some(t) = shader.translated() else {
            return false;
        };
        let Some(set) = &t.store_set else {
            return false;
        };
        let mut named = false;
        for (i, u) in t.used.iter().enumerate() {
            if u.root == RootType::Table && u.slot == slot && u.table_offset_dwords / 8 == dword / 8
            {
                if !set.never_stored(i) {
                    return false;
                }
                named = true;
            }
        }
        named
    }

    /// The frame-rate line's waits for flights: who declared `[at, at + len)`
    /// written, the ones that did so most, with how often per frame.
    pub(crate) fn named(at: usize, len: usize, frames: f64) -> Vec<String> {
        let r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let Some(r) = r.as_ref() else {
            return Vec::new();
        };
        let mut by: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for (_, d) in r.over(at, at + len.max(1)).filter(|(_, d)| d.n > 0) {
            *by.entry(&d.label).or_default() += d.n;
        }
        let mut by: Vec<(&str, u64)> = by.into_iter().collect();
        by.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        by.into_iter()
            .take(5)
            .map(|(who, n)| format!("{who} {:.1}x", n as f64 / frames))
            .collect()
    }

    /// The flights in the air, by number: their lists' declared writes,
    /// classed ([`Classes`]).
    static IN_AIR: Mutex<Option<HashMap<u64, Arc<Classes>>>> = Mutex::new(None);

    /// A flight in the air's [`Classes`]; while it lives, a wait for flights
    /// looks at them ([`before_wait`]). Dropped with the flight, as it lands.
    pub(crate) struct InAir {
        number: u64,
        pub(crate) classes: Arc<Classes>,
    }

    impl Drop for InAir {
        fn drop(&mut self) {
            if let Some(all) = IN_AIR.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                all.remove(&self.number);
            }
        }
    }

    /// Flight `number` is sent with its lists' declarations `declared`.
    pub(crate) fn in_air(number: u64, declared: &[(usize, usize, bool)]) -> InAir {
        let classes = Arc::new(Classes::of(declared));
        IN_AIR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(number, classes.clone());
        InAir { number, classes }
    }

    thread_local! {
        /// The class of the read this thread waits for next, by the flights
        /// in the air before the wait ([`before_wait`]): at, bytes, class.
        /// Per thread (the wait is blamed and waited on the same submitting
        /// thread), so another thread's blamed wait is never taken for it;
        /// taken by the next [`waited`] whatever it is for.
        static WAIT: Cell<Option<(usize, usize, Option<bool>)>> = const { Cell::new(None) };
    }

    /// This thread's next wait, for a read of `len` bytes at `at`, is of
    /// `class` ([`WAIT`]).
    pub(super) fn note_wait(at: usize, len: usize, class: Option<bool>) {
        WAIT.set(Some((at, len, class)));
    }

    /// The class noted for this thread's wait for `[at, at + len)`; none if
    /// the one noted was for another read (or none was). Taken either way.
    pub(super) fn take_wait(at: usize, len: usize) -> Option<bool> {
        match WAIT.take() {
            Some((a, l, class)) if (a, l) == (at, len) => class,
            _ => None,
        }
    }

    /// The submitting thread is to wait for flights for a read of `len`
    /// bytes at `at`: classed by what the flights in the air declared.
    pub(crate) fn before_wait(at: usize, len: usize) {
        if !on() {
            return;
        }
        let class = {
            let all = IN_AIR.lock().unwrap_or_else(|e| e.into_inner());
            all.as_ref()
                .and_then(|all| Classes::over(all.values().map(|c| &**c), at, at + len.max(1)))
        };
        note_wait(at, len, class);
    }

    /// Since the last frame-rate line, then for the run: bytes declared by
    /// submissions, of them only by never-stored entries; waits for flights
    /// for a read, their µs, those under never-stored entries' declarations
    /// alone and their µs, those under no declaration seen; ranges only
    /// never-stored entries declared found written; ranges only such
    /// entries declared that the compare looked through, and their bytes.
    static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static RUN: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

    /// A submission's list runs: the ranges it declared written (from,
    /// bytes, whether only an entry never stored to declared it).
    pub(crate) fn submitted<'a>(declared: impl IntoIterator<Item = &'a (usize, usize, bool)>) {
        let (mut never, mut stored) = (Vec::new(), Vec::new());
        for &(at, len, only) in declared {
            if only { &mut never } else { &mut stored }.push((at, at + len));
        }
        if never.is_empty() && stored.is_empty() {
            return;
        }
        let all = joined_bytes(never.iter().chain(&stored).copied().collect());
        COUNTS[0].fetch_add(all, Relaxed);
        COUNTS[1].fetch_add(only_never(never, stored), Relaxed);
    }

    /// The submitting thread waited `us` for flights, for a read of `len`
    /// bytes at `at` they may write.
    pub(crate) fn waited(at: usize, len: usize, us: u64) {
        if !on() {
            return;
        }
        COUNTS[2].fetch_add(1, Relaxed);
        COUNTS[3].fetch_add(us, Relaxed);
        // (As the flights in the air were before the wait: they have landed.)
        let class = take_wait(at, len);
        match class {
            Some(true) => {
                COUNTS[4].fetch_add(1, Relaxed);
                COUNTS[5].fetch_add(us, Relaxed);
            }
            Some(false) => {}
            None => {
                COUNTS[6].fetch_add(1, Relaxed);
            }
        }
    }

    /// The card's compare found `written` bytes changed in `[from, from +
    /// len)` at a landing of flights whose declarations are `landing`.
    pub(crate) fn compared(landing: &[Arc<Classes>], from: usize, len: usize, written: usize) {
        if !on()
            || Classes::over(landing.iter().map(|c| &**c), from, from + len.max(1)) != Some(true)
        {
            return;
        }
        COUNTS[8].fetch_add(1, Relaxed);
        COUNTS[9].fetch_add(len as u64, Relaxed);
        if written == 0 {
            return;
        }
        COUNTS[7].fetch_add(1, Relaxed);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 20 {
            let who = named(from, len, 1.0);
            tracing::warn!(
                "store set: {written} bytes found written at {from:#x}+{len:#x}, which only entries the shaders never store to \
                 declared (VICTORY_STORE_SET=observe; declared by {})",
                who.join(", ")
            );
        }
    }

    /// For the frame-rate line (after the waits' lines, which name the
    /// declarers): the counts, and the declarations' counts begun anew.
    pub(crate) fn log(frames: f64) {
        let now = crate::frame::current();
        let dropped = {
            let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
            let r = r.get_or_insert_with(Registry::default);
            r.big.retain(|_, d| d.frame + KEEP >= now);
            r.small.retain(|_, d| d.frame + KEEP >= now);
            r.big
                .values_mut()
                .chain(r.small.values_mut())
                .for_each(|d| d.n = 0);
            std::mem::take(&mut r.dropped)
        };
        if !on() {
            return;
        }
        let t: Vec<u64> = COUNTS
            .iter()
            .zip(&RUN)
            .map(|(c, r)| {
                let n = c.swap(0, Relaxed);
                r.fetch_add(n, Relaxed);
                n
            })
            .collect();
        let run: Vec<u64> = RUN.iter().map(|r| r.load(Relaxed)).collect();
        let f = |n: u64| n as f64 / frames;
        let mb = |n: u64| n as f64 / (1 << 20) as f64;
        let s: Vec<u64> = SHADERS.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "store set per frame (VICTORY_STORE_SET=observe): {:.2} MB declared written by submissions, {:.3} MB of it only by \
             table entries their shader never stores to; {:.2} of {:.2} waits for flights for a read ({:.2} of {:.2} ms) under \
             such entries' declarations alone, {:.2} under none seen; {} ranges of such entries found written by the compare, \
             of {} only-never ranges compared ({:.3} MB). Run: {:.1} of {:.1} MB, {} of {} waits ({:.1} of {:.1} ms), {} \
             found written of {} only-never ranges compared. Shaders: {} known ({} with {} never-stored unordered entries), \
             {} unknown; {dropped} small declarations not kept",
            mb(t[0]) / frames,
            mb(t[1]) / frames,
            f(t[4]),
            f(t[2]),
            f(t[5]) / 1e3,
            f(t[3]) / 1e3,
            f(t[6]),
            t[7],
            t[8],
            mb(t[9]),
            mb(run[1]),
            mb(run[0]),
            run[4],
            run[2],
            run[5] as f64 / 1e3,
            run[3] as f64 / 1e3,
            run[7],
            run[8],
            s[0],
            s[1],
            s[2],
            s[3],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_never_counts_what_no_stored_range_covers() {
        // A never-stored range the same as a stored one: nothing.
        assert_eq!(
            only_never(vec![(0x1000, 0x2000)], vec![(0x1000, 0x2000)]),
            0
        );
        // Alone: all of it, overlaps joined once.
        assert_eq!(
            only_never(vec![(0x1000, 0x2000), (0x1800, 0x2400)], vec![]),
            0x1400
        );
        // Partly covered, by two stored ranges inside it.
        assert_eq!(
            only_never(vec![(0, 100)], vec![(10, 20), (30, 40), (90, 200)]),
            10 + 10 + 50
        );
        // Stored ranges before and after it only.
        assert_eq!(
            only_never(vec![(100, 200)], vec![(0, 100), (200, 300)]),
            100
        );
        // Several never-stored ranges over one stored range.
        assert_eq!(
            only_never(vec![(0, 10), (20, 30), (40, 50)], vec![(5, 45)]),
            10
        );
        assert_eq!(joined_bytes(vec![(0, 10), (5, 15), (20, 21)]), 16);
    }

    /// A range is classed by the declarations of the flights given: some by
    /// a stored (or unknown) entry or a copy, only by never-stored entries,
    /// or none; a stored declaration in any of the flights wins.
    #[test]
    fn a_range_is_classed_by_its_flights_declarations() {
        // A view never stored to over 0x1000..0x3000; a copy writes 0x2000..0x2100.
        let one = Classes::of(&[(0x1000, 0x2000, true), (0x2000, 0x100, false)]);
        assert_eq!(Classes::over([&one], 0x1000, 0x1800), Some(true));
        assert_eq!(
            Classes::over([&one], 0x1f00, 0x2001),
            Some(false),
            "the copy's"
        );
        assert_eq!(Classes::over([&one], 0x2100, 0x2200), Some(true));
        assert_eq!(Classes::over([&one], 0x3000, 0x4000), None, "past it");
        assert_eq!(Classes::over([&one], 0, 0x1000), None, "before it");
        // Another flight's stored declaration over the never-stored range.
        let two = Classes::of(&[(0x1400, 0x10, false)]);
        assert_eq!(Classes::over([&one, &two], 0x1000, 0x1800), Some(false));
        assert_eq!(Classes::over([&one, &two], 0x1800, 0x1900), Some(true));
        assert_eq!(Classes::over(std::iter::empty::<&Classes>(), 0, 1), None);
    }

    /// A wait's class is this thread's own, and taken by its next wait
    /// whatever that is for: another thread's blamed wait, or an old one
    /// of this thread for the same read, is not taken for it.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_waits_class_is_its_threads_and_taken_once() {
        use super::observe::{note_wait, take_wait};
        note_wait(0x1000, 0x100, Some(true));
        assert_eq!(take_wait(0x1000, 0x100), Some(true));
        assert_eq!(take_wait(0x1000, 0x100), None, "taken");
        // Another read waited for: the one noted is gone all the same.
        note_wait(0x1000, 0x100, Some(true));
        assert_eq!(take_wait(0x2000, 0x100), None);
        assert_eq!(take_wait(0x1000, 0x100), None, "not left for later");
        // Another thread's.
        std::thread::spawn(|| note_wait(0x3000, 0x10, Some(true)))
            .join()
            .unwrap();
        assert_eq!(take_wait(0x3000, 0x10), None, "not this thread's");
    }
}
