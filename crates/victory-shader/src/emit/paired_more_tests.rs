//! `VICTORY_WAVE_PAIRS_MORE=1` ([`super::paired_more`]): the paired wave64 form for a group of
//! two console waves that go different ways between the title's barriers, and for a group whose
//! LDS fills the host's 32 KB. Translated, validated and run on the hardware device and WARP
//! (where they take the program), and compared with what the console leaves.

use super::host::{Dispatch, Host, Root, View};
use super::{lower, paired_more, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{Container, ShaderError};

const fn ds(op: u8, vdst: u8, addr: u8, data0: u8) -> [u32; 2] {
    [0x36 << 26 | (op as u32) << 18, (vdst as u32) << 24 | (data0 as u32) << 8 | addr as u32]
}

const DS_ADD_U32: u8 = 0x00;
const DS_WRITE_B32: u8 = 0x0D;
const DS_READ_B32: u8 = 0x36;

/// The start every program here shares: the UAV's descriptor in s[8:11] (the table at s4).
const PROLOGUE: [u32; 3] = [
    0xBE85_0380, // s_mov_b32 s5, 0
    0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
    125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
];

/// The end: each thread stores v4 at its index in the group.
const EPILOGUE: [u32; 5] = [
    0x340A_0082, // v_lshlrev_b32 v5, 2, v0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xE070_1000,
    0x80 << 24 | 2 << 16 | 4 << 8 | 5, // buffer_store_dword v4, v5, s[8:11], 0 offen
    0xBF81_0000,                       // s_endpgm
];

/// A group of 128 threads (two console waves) with `granules` of 512 bytes of LDS running
/// `body` between [`PROLOGUE`] and [`EPILOGUE`].
fn program(granules: u32, body: &[u32]) -> NativeProgram {
    let words: Vec<u32> = PROLOGUE.iter().chain(body).chain(&EPILOGUE).copied().collect();
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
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
        // 5 user SGPRs, then the group id's first component; the LDS in granules of 512 B.
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | 1 << 7 | granules << 15,
            threads: [128, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Wave 0 (threads below 64) runs `first` and wave 1 `second`, each in a branch the other wave
/// skips, between two barriers; dword 0 of LDS is 0 before and read into v4 after
/// (v1 = 0, v2 = 1, v3 = 2).
fn apart(first: [u32; 2], second: [u32; 2]) -> Vec<u32> {
    let mut body = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0282, // v_mov_b32 v3, 2
    ];
    body.extend(ds(DS_WRITE_B32, 0, 1, 1)); // ds_write_b32 v1, v1
    body.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7D88_00C0, // v_cmp_gt_u32 vcc, 64, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz past it
    ]);
    body.extend(first);
    body.extend([
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x7D86_00C0, // v_cmp_le_u32 vcc, 64, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0002, // s_cbranch_execz past it
    ]);
    body.extend(second);
    body.extend([
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
    ]);
    body.extend(ds(DS_READ_B32, 4, 1, 0)); // ds_read_b32 v4, v1
    body
}

/// Every thread writes 7 to the last dword of a full 32 KB of LDS, and after a barrier each
/// stores what it reads there plus its index.
fn full_lds() -> Vec<u32> {
    let mut body = vec![
        0x7E02_02FF,
        0x0000_7FFC, // v_mov_b32 v1, 0x7ffc
        0x7E04_0287, // v_mov_b32 v2, 7
    ];
    body.extend(ds(DS_WRITE_B32, 0, 1, 2)); // ds_write_b32 v1, v2
    body.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
    ]);
    body.extend(ds(DS_READ_B32, 4, 1, 0)); // ds_read_b32 v4, v1
    body.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A08_0900, // v_add_nc_u32 v4, v0, v4
    ]);
    body
}

/// `native` in the paired form on a host of 32-lane waves, with `VICTORY_WAVE_PAIRS_MORE` `more`.
fn paired(native: &NativeProgram, more: bool) -> Result<super::HostShader, ShaderError> {
    let p = crate::spill::build(native).expect("build");
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
        input: &[],
    };
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = paired_more::TEST_ON.replace(Some(more));
    let r = super::paired(&c, native, &p);
    paired_more::TEST_ON.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    let (shader, wave) = r?;
    assert_eq!(wave, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    Ok(shader)
}

fn refusal(r: Result<super::HostShader, ShaderError>) -> &'static str {
    match r {
        Err(ShaderError::Unsupported { what, .. }) => what,
        Err(e) => panic!("{e:?}"),
        Ok(_) => panic!("translated"),
    }
}

/// The 128 dwords the program leaves, on each device that takes it (two groups, each over
/// the same dwords).
fn run(shader: &super::HostShader) -> Vec<(&'static str, Vec<u32>)> {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (name, warp) in [("hardware", false), ("WARP", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {name} device; not run there");
            continue;
        };
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("the {name} device does not take this program: {e}; not run there");
                continue;
            }
        };
        let constants = vec![0; shader.user_data_dwords().max(1) as usize];
        let words = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants))],
                    views: &[View::RawUav(128)],
                    samplers: &[],
                    groups: [2, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch on {name} failed: {e}"));
        out.push((name, words[0].iter().copied().take(128).collect()));
    }
    out
}

/// Each console wave adds to one LDS dword in a branch the other skips: the same atomic, so
/// no barrier is needed between them, and the title's two barriers are passed once by both
/// host waves. Without the switch the paired form refuses the group.
#[test]
fn two_console_waves_apart_between_barriers_add_alike() {
    let native = program(1, &apart(ds(DS_ADD_U32, 0, 1, 2), ds(DS_ADD_U32, 0, 1, 3)));
    assert_eq!(
        refusal(paired(&native, false)),
        "paired Wave64 would require an unavailable group rendezvous"
    );
    let shader = paired(&native, true).expect("the paired form with VICTORY_WAVE_PAIRS_MORE");
    // 64 lanes adding 1, then 64 adding 2
    for (name, got) in run(&shader) {
        assert_eq!(got, vec![192; 128], "{name}");
        eprintln!("ran on {name}: as the console");
    }
}

/// A plain write in one wave's branch after an atomic in the other's: one console wave would
/// order them if it ran both, and no host barrier can stand there. Refused.
#[test]
fn a_write_one_wave_may_order_after_an_atomic_is_refused() {
    let native = program(1, &apart(ds(DS_ADD_U32, 0, 1, 2), ds(DS_WRITE_B32, 0, 1, 3)));
    assert_eq!(refusal(paired(&native, true)), paired_more::LDS_ORDER);
}

/// The title's barrier inside a branch only one console wave takes: refused.
#[test]
fn a_barrier_only_one_wave_reaches_is_refused() {
    let barrier = [
        0xBF8A_0000, // s_barrier
        0xBF80_0000, // s_nop 0
    ];
    let native = program(1, &apart(barrier, ds(DS_ADD_U32, 0, 1, 3)));
    assert_eq!(refusal(paired(&native, true)), paired_more::TITLE_BARRIER);
}

/// A group of two console waves whose LDS is all 32 KB: the counter that numbers the host
/// waves goes into the last dword before the program writes it. Every thread gets its own
/// index (the counter numbered the two host waves apart) and reads back the 7 written there.
#[test]
fn a_group_whose_lds_fills_32_kb_keeps_its_last_dword() {
    let native = program(64, &full_lds());
    assert_eq!(
        refusal(paired(&native, false)),
        "paired Wave64 exceeds the compute group shared-memory limit"
    );
    let shader = paired(&native, true).expect("the paired form with VICTORY_WAVE_PAIRS_MORE");
    let want: Vec<u32> = (0..128).map(|t| 7 + t).collect();
    for (name, got) in run(&shader) {
        assert_eq!(got, want, "{name}");
        eprintln!("ran on {name}: as the console");
    }
}

/// Wave 0 (threads below 64) only, in a branch wave 1 skips: v5 is `old`, then `new` in
/// thread 0 alone (an EXEC of thread 0 and no branch round it), and every thread of the wave
/// writes 2 at v5 and reads dword 0 into v4 (0 before; v4 = 0 in wave 1).
fn guarded_address(old: u32, new: u32) -> Vec<u32> {
    let mut body = vec![
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E06_0282, // v_mov_b32 v3, 2
        0x7E08_0280, // v_mov_b32 v4, 0
    ];
    body.extend(ds(DS_WRITE_B32, 0, 1, 1)); // ds_write_b32 v1, v1
    body.extend([
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7D88_00C0, // v_cmp_gt_u32 vcc, 64, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_000B, // s_cbranch_execz past it
        0x7E0A_02FF,
        old,         // v_mov_b32 v5, old
        0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
        0xBE8E_246A, // s_and_saveexec_b64 s[14:15], vcc
        0x7E0A_02FF,
        new,         // v_mov_b32 v5, new (thread 0)
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
    ]);
    body.extend(ds(DS_WRITE_B32, 0, 5, 3)); // ds_write_b32 v5, v3
    body.extend(ds(DS_READ_B32, 4, 1, 0)); // ds_read_b32 v4, v1
    body.extend([
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBF8A_0000, // s_barrier
    ]);
    body
}

/// A write at an address set in one thread under EXEC (no branch round it), then a read of
/// dword 0, in a branch only wave 0 takes. The other threads keep the old address 0, so the
/// write meets the read, which the console's wave orders after it: refused, as no host barrier
/// can stand there. With an old address of 0x80 they cannot meet: no barrier is needed, and
/// the read finds the 0 written before the branch.
#[test]
fn an_address_set_under_exec_keeps_the_old_one_in_the_other_lanes() {
    let native = program(1, &guarded_address(0, 0x100));
    assert_eq!(refusal(paired(&native, true)), paired_more::LDS_ORDER);
    let native = program(1, &guarded_address(0x80, 0x100));
    let shader = paired(&native, true).expect("the paired form with VICTORY_WAVE_PAIRS_MORE");
    for (name, got) in run(&shader) {
        assert_eq!(got, vec![0; 128], "{name}");
        eprintln!("ran on {name}: as the console");
    }
}
