//! Every lane still in the water's two tiled light programs writes the tile's column, not the
//! one lane each picks (`VICTORY_WATER_ALL_WRITE=1`; off by default here). Port of another project
//! 85b56b9 (GPL-3.0-or-later, as this).
//!
//! Each 8x8 tile works out its light per depth slab with wave sums, and the lane holding the
//! tile's farthest depth (found through the least / greatest depth the group keeps in LDS)
//! stores the column's slices; what it stores are the sums over the wave, the same in every
//! lane. On a host of 32-lane waves that lane's mask selected none of the lanes in many tiles
//! (upstream's capture: 384 of 3,334 tiles kept no light, all of their pixels water; the cause
//! in the translation is not found). Here the `s_and_saveexec` that narrows EXEC to that lane
//! becomes `s_mov` of EXEC, so the lanes in the slab loop all store the same values, each at
//! its own pixel's column. Only where the program is the one built for the console, to the
//! byte at each site.

use crate::native::{HwStage, NativeProgram};

pub(super) const TILED: [u8; 16] = [
    0x24, 0x12, 0x6c, 0x14, 0xdc, 0x76, 0x19, 0xb0, 0x82, 0xef, 0x57, 0x12, 0x96, 0x03, 0x88, 0x90,
];
pub(super) const LOCAL_LIGHTS: [u8; 16] = [
    0x70, 0x99, 0xa5, 0x7f, 0xde, 0xd1, 0x42, 0x61, 0x3b, 0x44, 0xf4, 0x10, 0x46, 0x3d, 0x6b, 0xe6,
];

/// (offset, the instruction there, what it becomes): `s_and_saveexec_b64 sD, sM` ->
/// `s_mov_b64 sD, exec`.
const TILED_SITES: [(usize, u32, u32); 3] = [
    (0x2da4, 0xBE86_2406, 0xBE86_047E),
    (0x31c0, 0xBE98_2400, 0xBE98_047E),
    (0x3644, 0xBE98_2400, 0xBE98_047E),
];
const LOCAL_SITES: [(usize, u32, u32); 3] = [
    (0x4d20, 0xBE86_244A, 0xBE86_047E),
    (0x5128, 0xBE98_244A, 0xBE98_047E),
    (0x55a8, 0xBE98_244A, 0xBE98_047E),
];

/// `VICTORY_WATER_ALL_WRITE=1`.
pub(super) fn on() -> bool {
    std::env::var_os("VICTORY_WATER_ALL_WRITE").is_some_and(|v| v == "1")
}

/// Patches `native` if it is one of the two programs as built for the console; else leaves
/// it. Whether it changed.
pub(super) fn rewrite(digest: &[u8; 16], native: &mut NativeProgram) -> bool {
    let (sites, len) = match *digest {
        TILED => (&TILED_SITES, 14528),
        LOCAL_LIGHTS => (&LOCAL_SITES, 22592),
        _ => return false,
    };
    if native.stage != HwStage::Cs || !native.wave64 || native.code.len() != len {
        return false;
    }
    let word = |code: &[u8], at: usize| {
        u32::from_le_bytes([code[at], code[at + 1], code[at + 2], code[at + 3]])
    };
    if sites
        .iter()
        .any(|&(at, was, _)| word(&native.code, at) != was)
    {
        return false;
    }
    for &(at, _, now) in sites {
        native.code[at..at + 4].copy_from_slice(&now.to_le_bytes());
    }
    true
}
