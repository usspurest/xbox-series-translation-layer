//! `VICTORY_WAVE_PAIRS_MORE=1` (off by default): the paired wave64 form (`lower`'s `paired.rs`:
//! a console wave of 64 in one host wave of 32, two console lanes a thread) for two kinds of
//! compute program it refused.
//!
//! - A group of several console waves whose code branches. Each host wave is one console wave
//!   ([`super::lower`]'s `pair_base`), and its control flow is that wave's, so the group's host
//!   waves go different ways where the console's waves do. A host group barrier is sound only
//!   where every host wave of the group arrives, as often as the others: [`rendezvous`] keeps
//!   the barriers (the title's, and the one the paired form puts before an LDS access) in the
//!   blocks every way through the program passes exactly once (on no cycle, and every path from
//!   the entry to an end goes through them), which the host waves pass in one order. The
//!   title's barriers must all be in such blocks. The paired form's LDS barriers elsewhere are
//!   left out, which keeps the console's results only where nothing needs the order the
//!   console's one wave gives its LDS accesses between two kept barriers: for each two accesses
//!   one can follow the other in that stretch (or one access again, round a loop), both read,
//!   both are the same atomic that returns nothing (any order leaves the same dword), their
//!   dwords cannot meet, or only one console thread runs both (one host thread, in program
//!   order). Any other program is refused with the two accesses named: no host barrier can
//!   stand where the other host waves may never come, and DXIL has no barrier for one wave.
//!   (The console's waves are not ordered between barriers either, so the order of two host
//!   waves' accesses there is one the console may take.) A loop the translation stops after
//!   `LOOP_LIMIT` passes leaves its host wave short of the barriers after it, as it leaves
//!   every translation of the program wrong.
//! - A group of several console waves whose LDS fills the host's 32 KB
//!   (`CS_CollectTriangles_Meshlets`, 6b82bc7d22016cb5): no dword past it for the counter that
//!   gives each host wave its console wave. The counter goes into the program's last dword,
//!   taken before any code of the program, with a group barrier after it in the entry block
//!   every thread runs: the program finds whatever the counter left there, as a group's LDS
//!   holds nothing it may read before writing it (HLSL's `groupshared` and the console alike).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::io::{Input, Io};
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::{Bool, LaneExit, Structured};

/// `VICTORY_WAVE_PAIRS_MORE=1`. Part of the translation: the shader cache keys on it.
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_PAIRS_MORE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(super) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What the paired lowering of one program does differently ([`with_plan`]).
#[derive(Debug, Default)]
pub(super) struct Plan {
    /// The LDS accesses (block, instruction) whose barrier is left out ([`rendezvous`]).
    pub quiet: HashSet<(usize, usize)>,
    /// The console-wave counter in the program's last LDS dword.
    pub alias: bool,
}

thread_local! {
    static PLAN: RefCell<Option<Plan>> = const { RefCell::new(None) };
}

/// `f` with `plan` for the paired lowering on this thread (none: as without the switch).
pub(super) fn with_plan<R>(plan: Option<Plan>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Plan>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PLAN.with(|p| *p.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(PLAN.with(|p| std::mem::replace(&mut *p.borrow_mut(), plan)));
    f()
}

/// Whether the LDS access at instruction `i` of IR block `b` goes without its barrier.
pub(super) fn quiet(b: usize, i: usize) -> bool {
    PLAN.with(|p| p.borrow().as_ref().is_some_and(|p| p.quiet.contains(&(b, i))))
}

/// Whether the console-wave counter is the program's last LDS dword.
pub(super) fn alias() -> bool {
    PLAN.with(|p| p.borrow().as_ref().is_some_and(|p| p.alias))
}

/// What [`rendezvous`] refuses.
pub(super) const TITLE_BARRIER: &str =
    "paired Wave64: a barrier the group's console waves may not all reach once";
pub(super) const LDS_ORDER: &str =
    "paired Wave64: LDS accesses one console wave orders where its group's waves go apart";
const INDIRECT: &str = "paired Wave64: an indirect exit in a group of several console waves";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Read,
    Write,
    /// An atomic that returns nothing, by its operation's family (add and sub are one).
    Rmw(&'static str),
    /// An atomic that returns the old value.
    Rtn,
}

#[derive(Debug, Clone, Copy)]
struct Access {
    b: usize,
    i: usize,
    kind: Kind,
    /// The dwords it may touch, first and last.
    dwords: (u64, u64),
    /// The one console thread that runs it, if only one does.
    single: Option<u32>,
}

const ALL: (u64, u64) = (0, u32::MAX as u64);

/// The LDS accesses of `p` (a paired program of a group of several console waves, `st` its
/// structure with every branch the wave's) whose barrier the paired form leaves out, or the
/// offset and reason it cannot (see the module's documentation).
pub(super) fn rendezvous(
    p: &Program,
    st: &Structured,
    io: &Io,
    threads: [u32; 3],
    why: bool,
) -> Result<HashSet<(usize, usize)>, (usize, &'static str)> {
    let n = p.blocks.len().min(st.exits.len());
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    if st.exits.iter().any(|e| matches!(e, LaneExit::Indirect)) {
        return Err((0, INDIRECT));
    }
    let entry = crate::ir::reverse_postorder(&p.blocks).first().copied().unwrap_or(0);
    // the blocks reached from `from` without passing `avoid`
    let reach = |from: &[usize], avoid: Option<usize>| {
        let mut seen = vec![false; n];
        let mut todo: Vec<usize> = from.iter().copied().filter(|&b| Some(b) != avoid).collect();
        while let Some(b) = todo.pop() {
            if b >= n || seen[b] {
                continue;
            }
            seen[b] = true;
            todo.extend(succ(b).into_iter().filter(|&t| Some(t) != avoid));
        }
        seen
    };
    let reached = reach(&[entry], None);
    let once: Vec<bool> = (0..n)
        .map(|b| {
            reached[b]
                && !reach(&succ(b), None)[b]
                && (b == entry
                    || !reach(&[entry], Some(b))
                        .iter()
                        .enumerate()
                        .any(|(q, &r)| r && matches!(st.exits[q], LaneExit::End)))
        })
        .collect();
    // the barriers kept (before instruction i of block b), the accesses
    let mut cuts = HashSet::new();
    let mut quiet = HashSet::new();
    let defs = Defs::new(p, st, io, threads);
    let equal = defs.thread_equal(p, st, threads);
    let mut accesses = Vec::new();
    for b in (0..n).filter(|&b| reached[b]) {
        let mut last = None;
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let name = inst.name();
            if name == "s_barrier" {
                if !once[b] {
                    return Err((inst.machine.offset, TITLE_BARRIER));
                }
                cuts.insert((b, i));
                continue;
            }
            if !super::lower::accesses_lds(inst) {
                continue;
            }
            let write = !name.starts_with("ds_read");
            if write || last != Some(false) {
                if once[b] {
                    cuts.insert((b, i));
                } else {
                    quiet.insert((b, i));
                }
            }
            last = Some(write);
            let mut conds = vec![(st.reach[b], true)];
            if let Some(Some(g)) = st.guards.get(b).and_then(|g| g.get(i)) {
                conds.push((*g, true));
            }
            let single = equal.iter().find_map(|&(k, m)| {
                let mut c = conds.clone();
                c.push((m, false));
                (!st.bools.meet(&c)).then_some(k)
            });
            accesses.push(Access {
                b,
                i,
                kind: kind(name),
                dwords: defs.dwords(inst, &conds),
                single,
            });
        }
    }
    let at: HashMap<(usize, usize), usize> =
        accesses.iter().enumerate().map(|(k, a)| ((a.b, a.i), k)).collect();
    for a in &accesses {
        // the accesses that can follow `a` before a kept barrier
        let mut todo = vec![(a.b, a.i + 1)];
        let mut entered = HashSet::new();
        while let Some((b, from)) = todo.pop() {
            let len = p.blocks[b].insts.len();
            let mut cut = false;
            for j in from..len {
                if cuts.contains(&(b, j)) {
                    cut = true;
                    break;
                }
                let Some(&k) = at.get(&(b, j)) else {
                    continue;
                };
                let x = &accesses[k];
                if conflict(a, x) {
                    if why {
                        eprintln!(
                            "WAVE64-PAIRS-MORE the LDS access at {:#x} ({:?}, dwords {:?}, thread {:?}) may follow the one at {:#x} ({:?}, dwords {:?}, thread {:?}) with no barrier between",
                            p.blocks[x.b].insts[x.i].machine.offset,
                            x.kind,
                            x.dwords,
                            x.single,
                            p.blocks[a.b].insts[a.i].machine.offset,
                            a.kind,
                            a.dwords,
                            a.single,
                        );
                    }
                    return Err((p.blocks[x.b].insts[x.i].machine.offset, LDS_ORDER));
                }
            }
            if !cut {
                for t in succ(b) {
                    if entered.insert(t) {
                        todo.push((t, 0));
                    }
                }
            }
        }
    }
    if why {
        eprintln!(
            "WAVE64-PAIRS-MORE {} LDS barriers kept, {} left out ({} blocks run once of {})",
            cuts.len(),
            quiet.len(),
            once.iter().filter(|&&o| o).count(),
            reached.iter().filter(|&&r| r).count(),
        );
    }
    Ok(quiet)
}

/// Whether `x` following `a` may need the order the console's one wave gives them.
fn conflict(a: &Access, x: &Access) -> bool {
    let commute = match (a.kind, x.kind) {
        (Kind::Read, Kind::Read) => true,
        (Kind::Rmw(p), Kind::Rmw(q)) => p == q,
        _ => false,
    };
    let apart = a.dwords.1 < x.dwords.0 || x.dwords.1 < a.dwords.0;
    let one_thread = a.single.is_some() && a.single == x.single;
    !(commute || apart || one_thread)
}

/// The access kind of LDS instruction `name` (one the paired form takes).
fn kind(name: &str) -> Kind {
    if name.starts_with("ds_read") {
        return Kind::Read;
    }
    if name.starts_with("ds_write") {
        return Kind::Write;
    }
    if name.contains("_rtn") {
        return Kind::Rtn;
    }
    Kind::Rmw(match name {
        "ds_add_u32" | "ds_sub_u32" => "add",
        "ds_min_u32" => "umin",
        "ds_max_u32" => "umax",
        "ds_min_i32" => "imin",
        "ds_max_i32" => "imax",
        "ds_and_b32" => "and",
        "ds_or_b32" => "or",
        "ds_xor_b32" => "xor",
        // (an atomic of another kind: ordered against everything it may meet)
        _ => return Kind::Rtn,
    })
}

/// Where each value is made, for the ranges of LDS addresses.
struct Defs<'a> {
    insts: HashMap<Value, &'a Inst>,
    phis: HashMap<Value, &'a [Value]>,
    /// The thread's index in the group, by value: its dimension and the group's size there.
    tid: HashMap<Value, (u8, u32)>,
    /// The VGPR values written under a guard, with the block and the guard: the lanes outside
    /// it keep the register's old value (`lower`'s `write_placed`).
    guarded: HashMap<Value, (usize, Bool)>,
    st: &'a Structured,
}

impl<'a> Defs<'a> {
    fn new(p: &'a Program, st: &'a Structured, io: &Io, threads: [u32; 3]) -> Self {
        let mut insts = HashMap::new();
        let mut phis = HashMap::new();
        let mut guarded = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                phis.insert(phi.value, &phi.args[..]);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let guard = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
                for &(reg, v) in &inst.writes {
                    insts.insert(v, inst);
                    if let (Some(g), Reg::V(_)) = (guard, reg) {
                        guarded.insert(v, (b, g));
                    }
                }
            }
        }
        let tid = io
            .inputs
            .iter()
            .filter_map(|&(v, input)| match input {
                Input::ThreadIdInGroup(c) if c < 3 => Some((v, (c, threads[c as usize]))),
                _ => None,
            })
            .collect();
        Defs { insts, phis, tid, guarded, st }
    }

    /// The dwords LDS instruction `inst` may touch, first and last ([`ALL`]: any), in the
    /// lanes that run it (all of `lanes` holds there).
    fn dwords(&self, inst: &Inst, lanes: &[(Bool, bool)]) -> (u64, u64) {
        let Fields::Ds { addr: Some(Operand::Vector { reg, .. }), offset0, offset1, .. } = &inst.fields else {
            return ALL;
        };
        let name = inst.name();
        let (o0, o1) = (u64::from(*offset0), u64::from(*offset1));
        let (low, high) = if name.contains("2st64") {
            (o0.min(o1) * 256, o0.max(o1) * 256)
        } else if name.contains("read2") || name.contains("write2") {
            (o0.min(o1) * 4, o0.max(o1) * 4)
        } else {
            (o0 | o1 << 8, o0 | o1 << 8)
        };
        let Some(v) = inst.read(Reg::V(*reg)) else {
            return ALL;
        };
        let (lo, hi) = self.range(v, Some(lanes), &mut HashSet::new());
        if hi + high > u32::MAX as u64 {
            return ALL;
        }
        ((lo + low) >> 2, (hi + high) >> 2)
    }

    /// The least and greatest unsigned value `v` may hold, in the lanes where all of `lanes`
    /// holds (none: in any lane). `lanes` is of the access the value reaches with no phi
    /// between, as a phi's value may be one an earlier pass of a loop made, under conditions
    /// on that pass's values.
    fn range(
        &self,
        v: Value,
        lanes: Option<&[(Bool, bool)]>,
        seen: &mut HashSet<Value>,
    ) -> (u64, u64) {
        if !seen.insert(v) || seen.len() > 64 {
            return ALL;
        }
        if let Some(&(_, t)) = self.tid.get(&v) {
            return (0, u64::from(t.max(1) - 1));
        }
        if let Some(args) = self.phis.get(&v) {
            let mut r = (u64::MAX, 0);
            for &a in *args {
                let (lo, hi) = self.range(a, None, seen);
                r = (r.0.min(lo), r.1.max(hi));
            }
            return if args.is_empty() { ALL } else { r };
        }
        let Some(&inst) = self.insts.get(&v) else {
            return ALL;
        };
        let made = self.made(inst, lanes, seen);
        let Some(&(b, g)) = self.guarded.get(&v) else {
            return made;
        };
        // A lane outside the guard keeps the register's old value, unless every lane of
        // `lanes` ran the write (a lane there passed its block, so what holds on entering it
        // held) under the guard.
        let all_ran = lanes.zip(self.st.reach.get(b)).is_some_and(|(lanes, &reach)| {
            let mut c = lanes.to_vec();
            c.extend([(reach, true), (g, false)]);
            !self.st.bools.meet(&c)
        });
        if all_ran {
            return made;
        }
        let old = inst.writes.iter().find(|w| w.1 == v).and_then(|&(reg, _)| inst.read(reg));
        let Some(old) = old else {
            return ALL;
        };
        let kept = self.range(old, lanes, seen);
        (made.0.min(kept.0), made.1.max(kept.1))
    }

    /// The least and greatest unsigned value instruction `inst` makes, in the lanes where all
    /// of `lanes` holds and `inst` ran ([`Self::range`]).
    fn made(
        &self,
        inst: &Inst,
        lanes: Option<&[(Bool, bool)]>,
        seen: &mut HashSet<Value>,
    ) -> (u64, u64) {
        let src = match &inst.fields {
            Fields::Valu(f)
                if f.abs == 0
                    && f.neg == 0
                    && !f.clamp
                    && f.omod == 0
                    && f.opsel == 0
                    && f.sdwa.is_none()
                    && f.dpp.is_none()
                    && f.carry.is_none() =>
            {
                &f.src[..]
            }
            Fields::Sop { src, .. } => &src[..],
            _ => return ALL,
        };
        let mut get = |k: usize| match src.get(k) {
            Some(&Operand::Const(c)) => crate::resource::inline(c).map_or(ALL, |x| (x.into(), x.into())),
            Some(&Operand::Literal(x)) => (x.into(), x.into()),
            Some(&Operand::Vector { reg, dwords: 1 }) => {
                inst.read(Reg::V(reg)).map_or(ALL, |x| self.range(x, lanes, seen))
            }
            Some(&Operand::Scalar { code, dwords: 1 }) if code < 128 => {
                inst.read(Reg::S(code)).map_or(ALL, |x| self.range(x, lanes, seen))
            }
            _ => ALL,
        };
        let fits = |r: (u64, u64)| if r.1 > u32::MAX as u64 { ALL } else { r };
        let shl = |x: (u64, u64), s: (u64, u64)| {
            if s.0 != s.1 {
                return ALL;
            }
            fits((x.0 << (s.0 & 31), x.1 << (s.0 & 31)))
        };
        let add = |a: (u64, u64), b: (u64, u64)| fits((a.0 + b.0, a.1 + b.1));
        match inst.name() {
            "v_mov_b32" | "s_mov_b32" => get(0),
            "v_and_b32" | "s_and_b32" => {
                let (a, b) = (get(0), get(1));
                (0, a.1.min(b.1))
            }
            "v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32" => {
                let (a, b) = (get(0), get(1));
                add(a, b)
            }
            "v_lshlrev_b32" => {
                let (s, x) = (get(0), get(1));
                shl(x, s)
            }
            "s_lshl_b32" => {
                let (x, s) = (get(0), get(1));
                shl(x, s)
            }
            "v_lshrrev_b32" => {
                let (s, x) = (get(0), get(1));
                if s.0 != s.1 {
                    return ALL;
                }
                (x.0 >> (s.0 & 31), x.1 >> (s.0 & 31))
            }
            "v_lshl_add_u32" => {
                let (x, s, b) = (get(0), get(1), get(2));
                add(shl(x, s), b)
            }
            "v_add_lshl_u32" => {
                let (a, b, s) = (get(0), get(1), get(2));
                shl(add(a, b), s)
            }
            _ => ALL,
        }
    }

    /// The masks of a compare of the thread's index (one-dimensional groups) with a constant,
    /// with that constant: the lanes whose bit is set are the one console thread of that index.
    fn thread_equal(&self, p: &Program, st: &Structured, threads: [u32; 3]) -> Vec<(u32, Bool)> {
        let mut out = Vec::new();
        if threads[1] != 1 || threads[2] != 1 {
            return out;
        }
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            if !matches!(inst.name(), "v_cmp_eq_u32" | "v_cmpx_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_i32") {
                continue;
            }
            let Fields::Valu(f) = &inst.fields else {
                continue;
            };
            if f.abs != 0 || f.neg != 0 || f.sdwa.is_some() || f.dpp.is_some() || f.opsel != 0 {
                continue;
            }
            let constant = |o: &Operand| match *o {
                Operand::Const(c) => crate::resource::inline(c),
                Operand::Literal(x) => Some(x),
                _ => None,
            };
            let thread = |o: &Operand| match *o {
                Operand::Vector { reg, dwords: 1 } => inst
                    .read(Reg::V(reg))
                    .is_some_and(|v| self.tid.get(&v).is_some_and(|t| t.0 == 0)),
                _ => false,
            };
            let k = match f.src.as_slice() {
                [a, b, ..] if thread(b) => constant(a),
                [a, b, ..] if thread(a) => constant(b),
                _ => None,
            };
            let Some(k) = k.filter(|&k| k < threads[0]) else {
                continue;
            };
            for &(_, w) in &inst.writes {
                if let Some(&m) = st.masks.get(&w) {
                    out.push((k, m));
                }
            }
        }
        out
    }
}
