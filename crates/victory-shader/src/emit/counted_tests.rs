//! A console wave64 program dispatched by a count of threads, on a host of 32-lane waves, with
//! the lanes past the count masked in its own code ([`crate::counted`]): translated the way the
//! runtime does it and run on the host GPU. What the structure builder's box unpacking needs of
//! it: the number of lanes in the wave's mask is the number below the count, and only those
//! lanes store.

use super::host::{Dispatch, Host, Root, View};
use super::{lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, io, ir, resource, structure};

/// One console wave of 64 threads a group: 4 root constants in s0..s3, a raw UAV's descriptor
/// through s4, the group id in s5. Every lane in the mask adds the number of lanes in the mask
/// to the UAV's dword of its own thread index in the group.
fn program() -> NativeProgram {
    let words: [u32; 9] = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0xBE8C_107E, // s_bcnt1_i32_b64 s12, exec
        0x7E04_020C, // v_mov_b32 v2, s12
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE0C8_1000,
        0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 4,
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
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        // 5 user SGPRs, then the group id's first component.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// What the console leaves in dword `x` after two groups with `count` threads in all (0: all).
fn expected(count: u32, x: u32) -> u32 {
    let lanes = |group: u32| {
        if count == 0 {
            64
        } else {
            count.saturating_sub(64 * group).min(64)
        }
    };
    (0..2).map(lanes).filter(|&n| x < n).sum()
}

#[test]
fn the_console_would_leave_this() {
    assert_eq!(
        (0..64).map(|x| expected(0, x)).collect::<Vec<_>>(),
        vec![128; 64]
    );
    assert_eq!((expected(6, 5), expected(6, 6)), (6, 0));
    assert_eq!(
        (expected(70, 5), expected(70, 6), expected(70, 63)),
        (70, 64, 64)
    );
}

/// The program as the runtime translates it for a host of 32-lane waves (the launcher's
/// `VICTORY_WAVE64_REFUSED=1`), with or without the mask.
fn translated(masked: bool) -> Option<super::HostShader> {
    let mut native = program();
    if masked {
        assert!(crate::counted::put(&mut native, 5, 6));
        assert!(crate::counted::limit_sgpr(&native).is_some());
    }
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
        input: &[],
    };
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let refused = super::TEST_WAVE64_REFUSED.replace(Some(true));
    let shader = super::emit_waved(&c, &native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(wave);
    super::TEST_WAVE64_REFUSED.set(refused);
    match shader {
        Ok((shader, wave)) => {
            eprintln!(
                "masked {masked}: the host's wave size {wave:?}, {} bytes of DXIL",
                shader.dxil.len()
            );
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                let mut copy = shader.dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            Some(shader)
        }
        Err(e) => {
            eprintln!("masked {masked}: no translation: {e}");
            None
        }
    }
}

/// The dwords the card leaves after two groups, for each count; None where the card is not
/// there or does not take the program.
fn on_the_card(shader: &super::HostShader, counts: &[u32]) -> Option<Vec<Vec<u32>>> {
    let limit = shader
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X))
        .map(|u| u.index);
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut all = Vec::new();
    for &count in counts {
        let mut constants = vec![0; shader.user_data_dwords().max(1) as usize];
        if let Some(limit) = limit {
            constants[limit as usize] = count;
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [2, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        all.push(out[0].iter().copied().take(64).collect());
    }
    Some(all)
}

/// The mask in front: for every count the card leaves what the console would.
#[test]
fn the_lanes_past_the_count_are_out_of_the_mask_on_a_32_lane_host() {
    let shader = translated(true).expect("the masked program translates");
    assert!(
        shader
            .user_data
            .iter()
            .any(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X)),
        "the host is asked for the count"
    );
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let counts = [0u32, 1, 6, 31, 32, 33, 63, 64, 65, 70, 96, 97, 127, 128];
    let Some(all) = on_the_card(&shader, &counts) else {
        return;
    };
    for (count, got) in counts.iter().zip(&all) {
        let want: Vec<u32> = (0..64).map(|x| expected(*count, x)).collect();
        assert_eq!(got, &want, "count {count}");
    }
    eprintln!(
        "ran on the hardware device: {} counts as the console",
        counts.len()
    );
}

/// Without the mask the same program on such a host runs every lane of both groups whatever
/// the count: what the structure builder's programs did there. (Says what the card leaves; the
/// test holds whatever that is.)
#[test]
fn without_the_mask_every_lane_runs() {
    let Some(shader) = translated(false) else {
        return;
    };
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(all) = on_the_card(&shader, &[6]) else {
        return;
    };
    eprintln!(
        "without the mask, count 6: dword 0 = {}, dword 5 = {}, dword 6 = {}, dword 63 = {} (the console: 6, 6, 0, 0)",
        all[0][0], all[0][5], all[0][6], all[0][63]
    );
}

/// [`program`] as the structure builder's programs are given their root parameters: all of
/// them in a spilled user-data table whose address is in s0 and s1 (the UAV's table at index
/// 16, four constants after it), four user SGPRs, the group id in s4. One
/// [`crate::counted`] is for.
fn spilled_program() -> NativeProgram {
    let words: [u32; 15] = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, lit(0xff)
        0xF400_0181,
        0xFA00_0000, // s_load_dword s6, s[2:3], 0
        0xBE87_0380, // s_mov_b32 s7, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 3,
        125 << 25, // s_load_dwordx4 s[8:11], s[6:7], 0
        0xBE8C_107E, // s_bcnt1_i32_b64 s12, exec
        0x7E04_020C, // v_mov_b32 v2, s12
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xE0C8_1000,
        0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
        0xBF81_0000, // s_endpgm
        0xBF81_0000,
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 4,
        layout: vec![
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 16,
                slot: 1,
            },
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 17,
                slot: 0,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 16,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1 | 1 << 7,
            threads: [64, 1, 1],
        }),
        code: words[..14].iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The store mask (`lower.rs`), what a program gets whose code in front does not translate:
/// the program as it is, every lane running (so the mask's lane count stays 64), and only
/// the lanes below the count storing.
#[test]
fn the_store_mask_keeps_the_lanes_past_the_count_from_storing() {
    let native = spilled_program();
    assert!(crate::spill::is_spilled(&native));
    assert!(crate::counted::candidate(&native));
    let p = crate::spill::build(&native).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
        input: &[],
    };
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let refused = super::TEST_WAVE64_REFUSED.replace(Some(true));
    let on = crate::counted::TEST_ON.replace(Some(true));
    let shader = super::emit_waved(&c, &native, &p, &st, &io, &res);
    lower::TEST_HOST_WAVE.set(wave);
    super::TEST_WAVE64_REFUSED.set(refused);
    crate::counted::TEST_ON.set(on);
    let (shader, wave) = shader.expect("the program translates with its stores masked");
    assert_eq!(wave, Some(32));
    assert!(
        shader
            .user_data
            .iter()
            .any(|u| u.root == RootType::Other(super::USER_DISPATCH_THREADS_X)),
        "the host is asked for the count"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let counts = [0u32, 1, 6, 31, 32, 33, 63, 64, 65, 70, 96, 97, 127, 128];
    let Some(all) = on_the_card(&shader, &counts) else {
        return;
    };
    for (count, got) in counts.iter().zip(&all) {
        // Each lane below the count adds the 64 lanes its wave has here.
        let lanes = |group: u32| {
            if *count == 0 {
                64
            } else {
                count.saturating_sub(64 * group).min(64)
            }
        };
        let want: Vec<u32> = (0..64)
            .map(|x| 64 * (0..2).filter(|&g| x < lanes(g)).count() as u32)
            .collect();
        assert_eq!(got, &want, "count {count}");
    }
    eprintln!(
        "ran on the hardware device: with the store mask, {} counts",
        counts.len()
    );
}

/// The mask in front with the paired form (a console wave of 64 in one host wave of 32, two
/// console lanes a thread; `VICTORY_WAVE_PAIRS_SPILLED=1` gives it to the structure builder's
/// box programs): the lane a thread's upper half stands for may be past the count while its
/// lower one is not.
#[test]
fn the_mask_in_front_holds_in_the_paired_form() {
    let mut native = program();
    assert!(crate::counted::put(&mut native, 5, 6));
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
        input: &[],
    };
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let shader = super::with_wave_pairs(true, || super::emit_waved(&c, &native, &p, &st, &io, &res));
    lower::TEST_HOST_WAVE.set(wave);
    let (shader, wave) = shader.expect("the masked program translates in the paired form");
    assert_eq!(wave, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let counts = [0u32, 1, 6, 31, 32, 33, 63, 64, 65, 70, 96, 97, 127, 128];
    let Some(all) = on_the_card(&shader, &counts) else {
        return;
    };
    for (count, got) in counts.iter().zip(&all) {
        let want: Vec<u32> = (0..64).map(|x| expected(*count, x)).collect();
        assert_eq!(got, &want, "count {count}");
    }
    eprintln!(
        "ran on the hardware device: the paired form, {} counts as the console",
        counts.len()
    );
}
