//! Dispatches counted in threads, for a console wave64 program on a host of
//! 32-lane waves: the lanes past the count are masked in the program's own
//! code (`VICTORY_COUNTED_SPLIT=1`; off by default).
//!
//! The console's `DispatchX` runs a count of threads; of the last group only
//! the lanes below the count are in the wave's lane mask. The host runs
//! whole groups. Where the host's waves are as wide as the console's, the
//! lanes past the count leave at once (`emit::lower::lower_counted`). A
//! console wave of 64 run as two host waves of 32 cannot do that: the two
//! exchange at group barriers, which take every lane. So on such a host the
//! structure builder's three wave64 programs of one wave a group ran all 64
//! lanes of every group, and
//!
//! - the two that unpack box nodes (`28918b7150a7aad5`, `caa78b8ca62bc3d6`)
//!   find a node's list of children at "the number of lanes in the mask,
//!   plus the children of the lanes before": with 64 for the number, every
//!   group that is not full (the upper levels of every structure, its root
//!   among them) took its children from the wrong dwords. Seen in the card's
//!   memory (2026-11-29): the right number of children per node, every
//!   pointer 0, roots empty;
//! - all three stored what the surplus lanes made of the memory after their
//!   group's, over the next level's nodes and the next structure.
//!
//! Here the mask is made by code put in front of the program's own, as the
//! console's compiler writes a branch a lane takes:
//!
//! ```text
//! s_lshl_b32    sA, <group id>, log2(threads a group)
//! s_sub_i32     sA, sL, sA            ; the count less this group's first thread
//! s_cmp_eq_u32  sL, 0                 ; (0: every lane, a dispatch counted in groups)
//! s_cselect_b32 sA, lit(ALL), sA
//! v_cmp_gt_i32  vcc, sA, v0           ; the lanes below the count
//! s_and_saveexec_b64 s[B:B+1], vcc
//! s_cbranch_execz <the program's last s_endpgm>
//! ```
//!
//! `sL` holds the dispatch's count of threads on entry ([`limit_sgpr`];
//! `io::Input::DispatchLimit`, the host's word `USER_DISPATCH_THREADS_X`).
//! The registers are ones the program does not name. What the translator
//! then does with a wave64 program on a narrow host it does with this one:
//! the branch is one more branch a lane takes.

use crate::ir::{self, Reg};
use crate::native::{HwStage, NativeProgram, StageIo};

/// What the count is taken for when the dispatch has none: more than any
/// thread's number in its group. (Also the mark [`limit_sgpr`] knows the
/// code by.)
pub const ALL: u32 = 0x7fff_c0de;

/// The bytes put in front of the program.
const BYTES: usize = 32;

/// `VICTORY_COUNTED_SPLIT=1`. Part of the translation: the shader cache
/// keys on it.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    std::env::var_os("VICTORY_COUNTED_SPLIT").is_some_and(|v| v == "1")
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`on`], for its thread only.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn word(code: &[u8], n: usize) -> Option<u32> {
    let b = code.get(4 * n..4 * n + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// The SGPR that holds the dispatch's count of threads on entry, for a
/// program [`rewrite`] has changed.
pub fn limit_sgpr(native: &NativeProgram) -> Option<u8> {
    if native.stage != HwStage::Cs || native.code.len() < BYTES {
        return None;
    }
    let (compare, select, all) = (
        word(&native.code, 2)?,
        word(&native.code, 3)?,
        word(&native.code, 4)?,
    );
    (all == ALL && select & 0xff00_00ff == 0x8500_00ff && compare & 0xffff_ff00 == 0xbf06_8000)
        .then_some(compare as u8)
}

/// Whether `native` is a program this is for: a compute program with a
/// spilled user-data table (the structure builder's), 64 lanes a wave, groups
/// of a power of two of threads in one dimension, its group id in an SGPR,
/// no group barrier of its own.
fn fits(native: &NativeProgram) -> Option<(u8, u32)> {
    let StageIo::Cs(cs) = &native.io else {
        return None;
    };
    let threads = cs.threads[0];
    if native.stage != HwStage::Cs
        || !native.wave64
        || threads <= 1
        || !threads.is_power_of_two()
        || cs.threads[1..] != [1, 1]
        || !crate::spill::is_spilled(native)
        || limit_sgpr(native).is_some()
    {
        return None;
    }
    let insts = crate::gfx10::decode(&native.code).ok()?;
    if insts.iter().any(|i| i.name() == Some("s_barrier")) {
        return None;
    }
    Some((cs.system_sgprs().0[0]?, threads.trailing_zeros()))
}

/// Whether `native`, as the title has it, is a program [`rewrite`] is for.
/// Where the code in front does not translate (a program that reads other
/// lanes where every lane must run), the translation keeps the program as
/// it is and has only the lanes below the count store
/// (`emit::lower`'s store mask): what its other lanes compute then reaches
/// no memory.
pub fn candidate(native: &NativeProgram) -> bool {
    fits(native).is_some()
}

/// Puts the mask's code in front of `native`'s; false (and nothing changed)
/// where the program is not one of these, or cannot take it.
pub fn rewrite(native: &mut NativeProgram) -> bool {
    let Some((group, shift)) = fits(native) else {
        return false;
    };
    put(native, group, shift)
}

/// [`rewrite`] for a program known to fit: its group id is in SGPR `group`,
/// its groups have `1 << shift` threads.
pub(crate) fn put(native: &mut NativeProgram, group: u8, shift: u32) -> bool {
    let Ok(p) = ir::build(&native.code, native.wave64, native.vgprs) else {
        return false;
    };
    let Ok(insts) = crate::gfx10::decode(&native.code) else {
        return false;
    };
    if insts.iter().any(|i| i.name() == Some("s_barrier")) {
        return false;
    }
    // Where the lanes past the count go: the program's last instruction.
    let Some(end) = insts
        .last()
        .filter(|i| i.name() == Some("s_endpgm"))
        .map(|i| i.offset)
    else {
        return false;
    };
    if end % 4 != 0 || end / 4 > 0x7fff {
        return false;
    }
    // Registers the program does not name.
    let mut used = [false; 128];
    let mut name = |reg: Reg| {
        if let Reg::S(n) = reg {
            used[usize::from(n) & 127] = true;
        }
    };
    p.inputs.iter().for_each(|i| name(i.0));
    for b in &p.blocks {
        b.phis.iter().for_each(|phi| name(phi.reg));
        for i in &b.insts {
            i.reads.iter().chain(&i.writes).for_each(|r| name(r.0));
        }
    }
    let free = |n: usize| !used[n];
    // (Past every index of the root parameters' user data too: a register
    // of such a number is taken for the parameter's.)
    let params = native
        .layout
        .iter()
        .map(|e| usize::from(e.user_data) + e.sgprs as usize)
        .max()
        .unwrap_or(0);
    let first = params.max(64).next_multiple_of(2);
    let Some(pair) = (first..100)
        .step_by(2)
        .find(|&n| free(n) && free(n + 1) && free(n + 2) && free(n + 3))
    else {
        return false;
    };
    let (saved, a, l) = (pair as u32, pair as u32 + 2, pair as u32 + 3);
    let words = [
        0x8f00_0000 | a << 16 | (0x80 + shift) << 8 | u32::from(group),
        0x8180_0000 | a << 16 | a << 8 | l,
        0xbf06_8000 | l,
        0x8500_00ff | a << 16 | a << 8,
        ALL,
        0x7d08_0000 | a,
        0xbe80_246a | saved << 16,
        0xbf88_0000 | (end / 4) as u32,
    ];
    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    debug_assert_eq!(code.len(), BYTES);
    code.extend_from_slice(&native.code);
    native.code = code;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, RootType};

    /// A spilled wave64 compute program of `threads` a group whose code is
    /// `words`: user SGPRs s0-s3, the group id in s4.
    fn program(threads: u32, words: &[u32]) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 16,
                    slot: 1,
                },
            ],
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 4 << 1 | 1 << 7,
                threads: [threads, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// `v_lshlrev_b32 v1, 2, v0`, `s_endpgm`.
    const BODY: [u32; 2] = [0x3402_0082, 0xbf81_0000];

    #[test]
    fn the_mask_is_put_in_front_and_known_again() {
        let mut native = program(64, &BODY);
        assert!(
            crate::spill::is_spilled(&native),
            "the test's program is a spilled one"
        );
        assert_eq!(limit_sgpr(&native), None);
        assert!(rewrite(&mut native));
        assert_eq!(native.code.len(), BYTES + 8);
        // s[64:65] the mask kept, s66 the lanes left, s67 the count.
        assert_eq!(limit_sgpr(&native), Some(67));
        let text: Vec<String> = crate::gfx10::decode(&native.code)
            .unwrap()
            .iter()
            .map(|i| i.text(true))
            .collect();
        assert_eq!(text[0], "s_lshl_b32 s66, s4, 6");
        assert_eq!(text[1], "s_sub_i32 s66, s67, s66");
        assert_eq!(text[2], "s_cmp_eq_u32 s67, 0");
        assert_eq!(text[3], "s_cselect_b32 s66, lit(0x7fffc0de), s66");
        assert_eq!(text[4], "v_cmp_gt_i32 vcc, s66, v0");
        assert_eq!(text[5], "s_and_saveexec_b64 s[64:65], vcc");
        assert!(text[6].starts_with("s_cbranch_execz"), "{}", text[6]);
        assert_eq!(text[8], "s_endpgm");
        // (Once only.)
        assert!(!rewrite(&mut native));
        // The count is an input of the program, and the branch leads to its end.
        let p = ir::build(&native.code, true, native.vgprs).unwrap();
        assert!(p.inputs.iter().any(|i| i.0 == Reg::S(67)));
    }

    #[test]
    fn other_programs_are_left_alone() {
        // 32 lanes a wave; groups of 48; a group in two dimensions; no end.
        let mut narrow = program(64, &BODY);
        narrow.wave64 = false;
        assert!(!rewrite(&mut narrow));
        assert!(!rewrite(&mut program(48, &BODY)));
        let mut flat = program(64, &BODY);
        flat.io = StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1 | 1 << 7,
            threads: [8, 8, 1],
        });
        assert!(!rewrite(&mut flat));
        assert!(!rewrite(&mut program(64, &BODY[..1])));
        // The group id in no SGPR.
        let mut no_group = program(64, &BODY);
        no_group.io = StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1,
            threads: [64, 1, 1],
        });
        assert!(!rewrite(&mut no_group));
    }
}
