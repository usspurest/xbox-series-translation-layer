//! `VICTORY_RAY_QUERY_CHECK=1` (off by default): what the clean-up passes
//! ([`super::opt`]) left of the inline ray query the ray guide gives a
//! program that walks the title's ray-tracing structures
//! (`Shader::ray_guide`, `VICTORY_RAY_GUIDE`). For each such program the
//! translator writes one line to stderr, `RAY-QUERY-CHECK <hash>`, saying
//! whether a `rayQuery_TraceRayInline` is still reached after the clean-up
//! and, if not, why. Where no ray-query instruction other than the query's
//! own allocation is left and nothing reads that allocation, the
//! allocation leaves the module too, and with it the `RAYTRACING_1_1`
//! feature flag (`Shader::finish`, through [`super::opt::Usage::ray_query`]):
//! such a program asks the host's ray-tracing hardware for nothing. The
//! walk itself (`intersect.rs`) is not changed. Part of the translation: the
//! shader cache keys on it (`victory-gpu` `shader_cache.rs`).
//!
//! After another project ("Reject native shader candidates whose RayQuery
//! is eliminated", another project), which refuses a native candidate whose DXR 1.1
//! feature bit did not survive the lowering, and the `Usage::ray_query`
//! field of another project (another project). Here nothing is refused: our
//! guided node test keeps the title's own walk beside the query, so a
//! program without its query still walks in software; the check reports it
//! and stops declaring the feature. GPL-3.0-or-later, as the rest.

use std::cell::RefCell;

use super::{Module, Op, V, for_each_operand};

/// Whether `VICTORY_RAY_QUERY_CHECK=1`.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAY_QUERY_CHECK").is_some_and(|v| v == "1"))
}

thread_local! {
    /// The log hash of the container being translated on this thread
    /// ([`program`]).
    static HASH: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Names the container translated on this thread until the value is
/// dropped (only with the switch on: the hash is not computed otherwise).
pub(crate) struct Program(Option<Option<String>>);

impl Drop for Program {
    fn drop(&mut self) {
        if let Some(was) = self.0.take() {
            HASH.with(|h| *h.borrow_mut() = was);
        }
    }
}

/// See [`Program`]; `input`: the container's bytes (its log hash is the
/// first 16 hex digits of their BLAKE3, as the other translator lines).
pub(crate) fn program(input: &[u8]) -> Program {
    if !on() {
        return Program(None);
    }
    let hash = blake3::hash(input).to_hex()[..16].to_owned();
    Program(Some(HASH.with(|h| h.borrow_mut().replace(hash))))
}

/// Ray-query instructions of a module: allocations, traces, and the others
/// (proceed, commit, state reads).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub allocations: u32,
    pub traces: u32,
    pub others: u32,
}

impl Counts {
    fn any(self) -> bool {
        self.allocations + self.traces + self.others != 0
    }
}

impl Module {
    /// [`Counts`] over the blocks reached from the entry.
    pub(crate) fn ray_query_counts(&self) -> Counts {
        let mut n = Counts::default();
        let reached = self.reached();
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in &blk.body {
                let Op::Call(f, _) = &self.insts[i as usize].op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name == "allocateRayQuery" {
                    n.allocations += 1;
                } else if name.starts_with("rayQuery_TraceRayInline") {
                    n.traces += 1;
                } else if name.starts_with("rayQuery_") {
                    n.others += 1;
                }
            }
        }
        n
    }

    /// Takes out the `allocateRayQuery` calls when no other ray-query
    /// instruction is left in any block and nothing reads them; returns how
    /// many went.
    fn drop_unread_ray_queries(&mut self) -> u32 {
        let name_of = |m: &Module, i: u32| match &m.insts[i as usize].op {
            Op::Call(f, _) => {
                let name = m.funcs[*f as usize].name.as_str();
                Some(name.strip_prefix("dx.op.").unwrap_or(name).to_owned())
            }
            _ => None,
        };
        let mut allocations = Vec::new();
        let mut read = Vec::new();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                match name_of(self, i).as_deref() {
                    Some("allocateRayQuery") => allocations.push(i),
                    Some(n) if n.starts_with("rayQuery_") => return 0,
                    _ => {}
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(r) = v {
                        read.push(r);
                    }
                });
            }
            if let Some(super::Term::CondBr(V::Inst(r), ..)) = blk.term {
                read.push(r);
            }
        }
        allocations.retain(|i| !read.contains(i));
        if allocations.is_empty() {
            return 0;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|i| !allocations.contains(i));
        }
        self.drop_unused_functions();
        allocations.len() as u32
    }
}

/// After the clean-up: `asked`, whether the lowering gave the program the
/// guide's query; `before`, the [`Counts`] the lowering left. Logs what is
/// left and takes out an allocation nothing uses (see the module notes).
/// Does nothing with the switch off.
pub(crate) fn after_clean_up(m: &mut Module, asked: bool, before: Counts) {
    if !on() {
        return;
    }
    let after = m.ray_query_counts();
    if !asked && !before.any() && !after.any() {
        return;
    }
    let hash = HASH.with(|h| h.borrow().clone()).unwrap_or_else(|| "?".to_owned());
    let line = |what: &str| {
        eprintln!(
            "RAY-QUERY-CHECK {hash}: {what} (guide {}; before the clean-up {} allocation(s), {} trace(s), {} other query op(s); \
             after {}, {}, {})",
            if asked { "asked" } else { "not asked" },
            before.allocations, before.traces, before.others, after.allocations, after.traces, after.others,
        )
    };
    if after.traces != 0 {
        line("kept: a RayQuery trace is still reached");
        return;
    }
    let why = if before.traces == 0 {
        "the lowering emitted no trace"
    } else if after.others != 0 {
        "the clean-up left no trace reached, but other query ops are"
    } else {
        "the clean-up left no trace reached (its blocks were found never taken, or its results unread)"
    };
    let dropped = if after.others == 0 { m.drop_unread_ray_queries() } else { 0 };
    if dropped != 0 {
        line(&format!("lost: {why}; the unread allocation is dropped, and RAYTRACING_1_1 with it"));
    } else {
        line(&format!("lost: {why}; RAYTRACING_1_1 kept (a query op or a reader of it is left)"));
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Term};
    use super::*;

    /// `main` of one block with the guide's allocation, and a trace of the
    /// query when `traced`.
    fn module(traced: bool) -> (Module, usize) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let alloc_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(alloc_ty);
        let alloc = m.function("dx.op.allocateRayQuery", alloc_ty, Some(Attr::NoUnwind), false);
        let trace_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(trace_ty);
        let trace = m.function("dx.op.rayQuery_TraceRayInline", trace_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (op, flags) = (m.i32(178), m.i32(2));
        let query = m.call(b, alloc, vec![op, flags]);
        if traced {
            let op = m.i32(179);
            m.call(b, trace, vec![op, query]);
        }
        m.terminate(b, Term::Ret);
        (m, b)
    }

    #[test]
    fn a_traced_query_stays() {
        let (mut m, b) = module(true);
        let n = m.ray_query_counts();
        assert_eq!((n.allocations, n.traces, n.others), (1, 1, 0));
        assert_eq!(m.drop_unread_ray_queries(), 0);
        assert_eq!(m.blocks[b].body.len(), 2);
        assert!(m.usage().ray_query);
    }

    #[test]
    fn an_untraced_unread_query_leaves_with_its_feature() {
        let (mut m, b) = module(false);
        assert!(m.usage().ray_query);
        assert_eq!(m.drop_unread_ray_queries(), 1);
        assert!(m.blocks[b].body.is_empty());
        assert_eq!(m.ray_query_counts(), Counts::default());
        assert!(!m.usage().ray_query);
        m.write();
    }
}
