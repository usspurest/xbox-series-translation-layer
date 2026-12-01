//! The static store set of a console program: which entries of its
//! used-resource list (the console compiler's metadata, [`UsedResource`])
//! its code can store to or atomically modify, from our own decode and
//! [`crate::resource::track`].
//!
//! It is conservative. A store whose target cannot be named (a descriptor
//! picked from the heap, one built from numbers, loaded from memory or
//! differing between lanes, a store by address, a call or an indirect jump
//! to code not known, a program that does not decode or track) makes the
//! set unknown: the program may write anything. A table descriptor at an
//! index the code computes counts as a store through every entry of that
//! table.
//!
//! Nothing here reads a switch: the host side asks for it
//! (`VICTORY_STORE_SET`), and it is not part of a translation.

use crate::gfx10::Fields;
use crate::ir::{Exit, Program};
use crate::native::{NativeProgram, ResourceType, RootParam, RootType, UsedResource};
use crate::resource::{Resources, Role, Site, Source};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StoreSet {
    /// Per entry of the program's `used`, whether a store or atomic may go
    /// through it.
    pub stored: Vec<bool>,
    /// Why some store's target is not known; then the program may write
    /// anything, and no entry is known never stored.
    pub unknown: Option<&'static str>,
}

impl StoreSet {
    /// A set that knows nothing.
    pub fn unknown(entries: usize, why: &'static str) -> Self {
        StoreSet {
            stored: vec![true; entries],
            unknown: Some(why),
        }
    }

    /// Whether entry `i` of `used` is known never stored through.
    pub fn never_stored(&self, i: usize) -> bool {
        self.unknown.is_none() && self.stored.get(i).is_some_and(|s| !s)
    }
}

/// [`of`] for a program as it is stored: decoded, structured and traced
/// here. (The structure is what takes time; it is made only when tracing
/// without it fails.)
pub fn of_program(native: &NativeProgram) -> StoreSet {
    let n = native.used.len();
    let Ok(p) = crate::spill::build(native) else {
        return StoreSet::unknown(n, "code that does not decode");
    };
    let plain = crate::resource::track(&p, &native.layout, native.stage, None);
    let res = plain.or_else(|_| {
        let st = crate::structure::structure(&p);
        crate::resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
    });
    match res {
        Ok(res) => of(&p, &native.layout, &native.used, &res),
        Err(_) => StoreSet::unknown(n, "descriptors that do not trace"),
    }
}

/// The store set of `p`, whose descriptors `res` traced to `layout`, over
/// the entries `used`.
pub fn of(p: &Program, layout: &[RootParam], used: &[UsedResource], res: &Resources) -> StoreSet {
    match stored(p, layout, used, res) {
        Ok(stored) => StoreSet {
            stored,
            unknown: None,
        },
        Err(why) => StoreSet::unknown(used.len(), why),
    }
}

fn stored(
    p: &Program,
    layout: &[RootParam],
    used: &[UsedResource],
    res: &Resources,
) -> Result<Vec<bool>, &'static str> {
    let mut stored = vec![false; used.len()];
    for (b, block) in p.blocks.iter().enumerate() {
        // (A far jump, `s_getpc_b64` and an offset into `s_setpc_b64`, is
        // followed by the decode: its block jumps on as any other.)
        if block.exit == Exit::Indirect {
            return Err("an indirect jump to code not known");
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if matches!(name, "s_swappc_b64" | "s_call_b64" | "s_rfe_b64") {
                return Err("a call to code not known");
            }
            let writes =
                (name.contains("store") || name.contains("atomic")) && !name.contains("scratch");
            if !writes {
                continue;
            }
            let site = (b, i);
            match &inst.fields {
                Fields::Buffer { .. } | Fields::Image { .. } => {
                    mark(&mut stored, descriptor(res, site)?, layout, used, res)?;
                }
                Fields::Smem { .. } if name.starts_with("s_buffer_") => {
                    mark(&mut stored, descriptor(res, site)?, layout, used, res)?;
                }
                Fields::Smem { .. } => {
                    // By an address: a root view's, or not known.
                    let a = res
                        .scalar
                        .iter()
                        .find(|s| s.0 == site)
                        .ok_or("a scalar store not traced")?
                        .1;
                    let rp = layout
                        .get(a.param)
                        .ok_or("a scalar store by an address no root view gives")?;
                    if rp.root != RootType::Descriptor {
                        return Err("a scalar store by an address no root view gives");
                    }
                    let e = root_entry(used, rp)?;
                    stored[e] = true;
                }
                Fields::Flat { .. } => return Err("a store by address"),
                _ => {}
            }
        }
    }
    Ok(stored)
}

/// The resource descriptor the access at `site` reads.
fn descriptor(res: &Resources, site: Site) -> Result<&Source, &'static str> {
    res.descriptors
        .iter()
        .find(|d| d.site == site && d.role == Role::Resource)
        .map(|d| &d.source)
        .ok_or("a store whose descriptor was not traced")
}

/// Marks the entries `source` may be.
fn mark(
    stored: &mut [bool],
    source: &Source,
    layout: &[RootParam],
    used: &[UsedResource],
    res: &Resources,
) -> Result<(), &'static str> {
    let mut set = |e: usize| -> Result<(), &'static str> {
        // The console compiler's metadata must agree: what the code stores
        // through is an unordered-access entry.
        if used[e].kind != ResourceType::Uav {
            return Err("a store through an entry the metadata calls read-only");
        }
        stored[e] = true;
        Ok(())
    };
    match source {
        Source::Phi { args, .. } | Source::Select { args, .. } => {
            for a in args {
                mark(stored, a, layout, used, res)?;
            }
            Ok(())
        }
        Source::Lanes { .. } | Source::LanePhi { .. } | Source::Fetched { .. } => {
            Err("a store through a descriptor that differs between lanes")
        }
        Source::Constant(_) => Err("a store through a descriptor made of numbers"),
        Source::Built { address, .. } => {
            let rp = layout
                .get(address.param)
                .ok_or("a store through a descriptor built around an address")?;
            if rp.root != RootType::Descriptor {
                return Err("a store through a descriptor built around an address");
            }
            set(root_entry(used, rp)?)
        }
        Source::Loaded { load, first } => {
            let a = res
                .scalar
                .iter()
                .find(|s| s.0 == *load)
                .ok_or("a descriptor load not traced")?
                .1;
            let rp = layout
                .get(a.param)
                .ok_or("a store through a descriptor loaded from memory")?;
            match rp.root {
                RootType::Table => {}
                RootType::ResourceHeap => {
                    return Err("a store through a view picked from the heap");
                }
                _ => return Err("a store through a descriptor loaded from memory"),
            }
            let table =
                |u: &&UsedResource| u.root == RootType::Table && u.user_data == rp.user_data;
            if a.dynamic.is_some() {
                // At an index the code computes: any entry of the table.
                let all: Vec<usize> = (0..used.len()).filter(|&e| table(&&used[e])).collect();
                if all.is_empty() {
                    return Err("a store through a table the metadata does not name");
                }
                for e in all {
                    // (An entry of another kind in it is no contradiction:
                    // the index is not known.)
                    if used[e].kind == ResourceType::Uav {
                        stored[e] = true;
                    }
                }
                return Ok(());
            }
            let dword = a.offset / 4 + u32::from(*first);
            let e = (0..used.len())
                .filter(|&e| table(&&used[e]) && used[e].table_offset_dwords <= dword)
                .max_by_key(|&e| used[e].table_offset_dwords)
                .ok_or("a store through a table entry the metadata does not name")?;
            set(e)
        }
    }
}

/// The used entry of root view `rp`.
fn root_entry(used: &[UsedResource], rp: &RootParam) -> Result<usize, &'static str> {
    used.iter()
        .position(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data)
        .ok_or("a store through a root view the metadata does not name")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, HwStage, StageIo};

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// A compute program with a descriptor table in s4 and these entries
    /// (kind, dword), as the console compiler lists them.
    fn program(body: &[u32], entries: &[(ResourceType, u32)]) -> NativeProgram {
        let mut words = vec![0xBE85_0380]; // s_mov_b32 s5, 0
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: entries
                .iter()
                .enumerate()
                .map(|(k, &(kind, dword))| UsedResource {
                    kind,
                    root: RootType::Table,
                    table_offset_dwords: dword,
                    lower_bound: k as u32,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                })
                .collect(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// `s_load_dwordx4 s[sdata:sdata+3], s[4:5], offset`.
    fn load(sdata: u32, offset: u32) -> [u32; 2] {
        [0xF408_0002 | sdata << 6, 0xFA00_0000 | offset]
    }

    /// The store set, checked against the console compiler's metadata:
    /// every entry it names stored is an unordered-access one.
    fn checked(native: &NativeProgram) -> StoreSet {
        let set = of_program(native);
        assert_eq!(set.stored.len(), native.used.len());
        if set.unknown.is_none() {
            for (u, s) in native.used.iter().zip(&set.stored) {
                assert!(
                    !s || u.kind == ResourceType::Uav,
                    "stored through {u:?}, which the metadata calls read-only"
                );
            }
        }
        set
    }

    #[test]
    fn entries_only_loaded_are_never_stored() {
        use ResourceType::*;
        let mut body = Vec::new();
        body.extend(load(8, 0x00)); // entry at dword 0
        body.extend(load(12, 0x20)); // dword 8
        body.extend(load(16, 0x40)); // dword 16
        body.extend(load(20, 0x60)); // dword 24
        body.extend([
            0xE030_1000,
            0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 offen
            0xE070_1000,
            0x8003_0100, // buffer_store_dword v1, v0, s[12:15], 0 offen
            0xE0C8_1000,
            0x8004_0300, // buffer_atomic_add v3, v0, s[16:19], 0 offen
            0xE030_1000,
            0x8005_0400, // buffer_load_dword v4, v0, s[20:23], 0 offen
        ]);
        let native = program(&body, &[(Uav, 0), (Uav, 8), (Uav, 16), (Srv, 24)]);
        let set = checked(&native);
        assert_eq!(set.unknown, None);
        assert_eq!(set.stored, [false, true, true, false]);
        assert!(set.never_stored(0) && !set.never_stored(1) && !set.never_stored(2));
    }

    #[test]
    fn a_store_the_metadata_calls_read_only_is_not_trusted() {
        use ResourceType::*;
        let mut body = Vec::new();
        body.extend(load(12, 0x20));
        body.extend([
            0xE070_1000,
            0x8003_0100, // buffer_store_dword v1, v0, s[12:15], 0 offen
        ]);
        let set = of_program(&program(&body, &[(Uav, 0), (Srv, 8)]));
        assert_eq!(
            set.unknown,
            Some("a store through an entry the metadata calls read-only")
        );
        assert!(!set.never_stored(0));
    }

    #[test]
    fn a_store_at_a_computed_index_marks_the_whole_table() {
        use ResourceType::*;
        let body = [
            0x8F06_8500, // s_lshl_b32 s6, s0, 5
            0xF408_0302,
            0x0C00_0000, // s_load_dwordx4 s[12:15], s[4:5], s6
            0xE070_1000,
            0x8003_0100, // buffer_store_dword v1, v0, s[12:15], 0 offen
        ];
        let set = checked(&program(&body, &[(Uav, 0), (Uav, 8), (Srv, 16)]));
        assert_eq!(set.unknown, None);
        assert_eq!(set.stored, [true, true, false]);
    }

    #[test]
    fn a_store_by_address_may_write_anything() {
        use ResourceType::*;
        let body = [
            0xDC70_8000,
            0x007D_0100, // global_store_dword v[0:1], v1, off
        ];
        let set = of_program(&program(&body, &[(Uav, 0)]));
        assert_eq!(set.unknown, Some("a store by address"));
        assert!(!set.never_stored(0));
    }

    #[test]
    fn an_indirect_jump_may_reach_any_store() {
        use ResourceType::*;
        let mut body = Vec::new();
        body.extend(load(8, 0));
        body.push(0xBE80_2008); // s_setpc_b64 s[8:9]
        let set = of_program(&program(&body, &[(Uav, 0)]));
        assert_eq!(set.unknown, Some("an indirect jump to code not known"));
        assert!(!set.never_stored(0));
    }

    #[test]
    fn a_program_without_stores_stores_through_nothing() {
        use ResourceType::*;
        let mut body = Vec::new();
        body.extend(load(8, 0));
        body.extend([0xE030_1000, 0x8002_0200]); // buffer_load_dword v2, v0, s[8:11], 0 offen
        let set = checked(&program(&body, &[(Uav, 0)]));
        assert_eq!(
            set,
            StoreSet {
                stored: vec![false],
                unknown: None
            }
        );
    }
}
