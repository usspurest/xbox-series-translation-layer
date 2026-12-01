//! Opt-in compatibility hooks for known title builds.
//!
//! LOCAL: copied from vitutu1/another project crates/victory-loader/src/hooks.rs, which ported it from
//! another project (`runtime/victory`, GPL-3.0-or-later).
//! Only per-build offsets and short byte signatures live here (asset policy:
//! nothing of the title itself). Every hook checks the build's hash and the
//! exact bytes it replaces, and does nothing otherwise.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// Environment variable that turns the watchdog hook on.
pub(crate) const NO_WATCHDOG_ENV: &str = "VICTORY_NO_WATCHDOG";

/// One code patch: `rva` must hold exactly `expect` before `new` is written.
struct Patch<'a> {
    what: &'static str,
    rva: usize,
    expect: &'a [u8],
    new: &'a [u8],
}

/// The title's watchdog thread ends the process on purpose when its main
/// thread has not advanced for about 30 one-second ticks. Two places do it:
/// the handler it calls (`mov dword ptr [0], imm32`) and, when the handler
/// returns or is unset, a fallback right after the call (`mov dword ptr [0],
/// 0; int3`). Jumping over the whole block returns the loop to its normal
/// path; the first patch makes the handler harmless if something else calls it.
const WATCHDOG: &[Patch<'static>] = &[
    Patch {
        what: "watchdog: skip the call and the fallback fault",
        rva: 0x2215c27,
        // mov rax, [rip + disp32] (the handler pointer)
        expect: &[0x48, 0x8B, 0x05, 0x1A, 0x07, 0xFA, 0x04],
        // jmp +0x18 (to the loop's normal continuation), then NOPs
        new: &[0xEB, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90],
    },
    Patch {
        what: "watchdog: handler's deliberate fault",
        rva: 0x23cf683,
        expect: &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D],
        // an eleven-byte NOP
        new: &[0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0],
    },
];

/// Applies the watchdog patches whose bytes match. Returns how many applied.
///
/// # Safety
/// `base` is the mapped image whose original BLAKE3 is `hash`, and no title
/// code is running yet.
pub(crate) unsafe fn disarm_watchdog(base: usize, hash: &blake3::Hash) -> usize {
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        return 0;
    }
    WATCHDOG
        .iter()
        // SAFETY: forwarded from this function's contract.
        .filter(|p| unsafe { apply(base, p) })
        .count()
}

/// Environment variable that pins the title's internal render scale
/// (`0.2..=1.0` of the output size). Testing lever, off by default.
pub(crate) const RENDER_SCALE_ENV: &str = "VICTORY_RENDER_SCALE";
/// Environment variable that makes the title use its own temporal upscaler
/// on every console profile (Series S otherwise picks FSR).
pub(crate) const OWN_UPSCALER_ENV: &str = "VICTORY_OWN_UPSCALER";
/// Environment variable that sets the title's native engine target FPS
/// (`30..=1000`, e.g. `60`, `120`, `165`). Patches the engine's preset target
/// FPS loads and `get_target_fps()` so `fwTimer::s_fMinFixedTimeStep` (`1/fps`),
/// `target_frame_interval_us` (`1e6/fps`), the internal QPC limiter, and
/// `SetFrameIntervalX` all scale together cleanly with zero game speedup.
pub(crate) const UNLOCK_FPS_ENV: &str = "VICTORY_UNLOCK_FPS";

/// Environment variable that sets the title's output size (`<w>x<h>`, one of
/// [`OUTPUT_MODES`]). Off by default.
///
/// LOCAL: ported from another project +
/// (`crates/victory-loader/src/resolution.rs`). The title takes its output
/// size from its settings and applies it in one block (+0x224352b) through
/// its one screen size setter (+0x2478130); the back buffers follow. Here
/// that block writes the size asked for into the settings (+0x204/+0x208),
/// then takes the title's own path (screen size set, +0xd8c3a0 if the height
/// changed). The back buffers' pool is checked to be used up but for 2 MB
/// (+0x247af25, an `int3`); for another size that check is jumped over.
pub(crate) const OUTPUT_ENV: &str = "VICTORY_OUTPUT";

/// Sizes the title has a display mode for (its own list).
const OUTPUT_MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// The screen size setter, its screen height, and what the block calls when
/// the height changed.
const SET_SCREEN_SIZE: usize = 0x2478130;
const SCREEN_HEIGHT: usize = 0xa9438d0;
const HEIGHT_CHANGED: usize = 0xd8c3a0;

/// The block that hands the settings' size to the screen size setter.
const OUTPUT_AT: usize = 0x224352b;
const OUTPUT_BYTES: [u8; 61] = [
    0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [+0xa9438cc]
    0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
    0x39, 0xc1, 0x75, 0x0d, // cmp ecx, eax ; jne
    0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
    0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, // call +0x2478130 ; jmp +0x2243568
    0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
    0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [+0xa9438d0]
    0x89, 0xc1, 0x89, 0xfa, // mov ecx, eax ; mov edx, edi
    0xe8, 0xd3, 0x4b, 0x23, 0x00, // call +0x2478130
    0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, // cmp ebp, edi ; je ; mov cl, 1
    0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call +0xd8c3a0
];

/// The back buffer pool's left-over check: `cmp rax, 1FFFFFh ; jbe +1 ; int3`.
const POOL_CHECK: Patch<'static> = Patch {
    what: "output size: back buffer pool's left-over check jumped over",
    rva: 0x247af25,
    expect: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc],
    new: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01, 0xcc],
};

/// The back buffers' pool size, +0x247ad45 (after the console check's `test
/// al, al`): `mov eax, 82 MiB` (Series S) ; `mov ecx, 64 MiB` (Series X),
/// then `cmovne rcx, rax`. On Series S it holds the interface plane's two
/// 4K buffers (about 63 MiB) and the game's two 1080p ones (about 16 MiB),
/// with no room for a larger output: at 2560x1440 the title stopped in its
/// allocator under the back buffer maker (+0x247aeb6 -> int3 at +0x56a2afd,
/// System Init, 2026-11-27). Above 1080p the Series S pool is 128 MiB.
const POOL_SIZE_S: Patch<'static> = Patch {
    what: "output size: Series S back buffer pool 82 -> 128 MiB",
    rva: 0x247ad45,
    expect: &[0xb8, 0x00, 0x00, 0x20, 0x05, 0xb9, 0x00, 0x00, 0x00, 0x04],
    new: &[0xb8, 0x00, 0x00, 0x00, 0x08, 0xb9, 0x00, 0x00, 0x00, 0x04],
};

/// Environment variable that gives the title's memory heaps their Series X
/// sizes on any profile (`VICTORY_X_HEAPS=1`; on by itself with an output
/// above 1080p).
pub(crate) const X_HEAPS_ENV: &str = "VICTORY_X_HEAPS";

/// The heap sizes' row, +0x1e1ced0: `call +0x75140` (Series S?) ; `xor al,
/// 1` picks one of two rows of nine heap sizes (+0x6186250: Series S, 8,572
/// MiB in all; +0x61862a0: Series X, 13,312 MiB) copied into the table the
/// heaps are made from (+0x71bf9b0, made by +0x1e1cf60). Heap 2 (Series S
/// 1,277 MiB, Series X 2,199 MiB; large pages) is the one that ran out with
/// a larger output or render scale on Series S (+0x4fac413's allocator on
/// the heap at +0x71c2808: 1 MB and 8 MB asks refused, 2026-11-26/27).
/// `mov al, 1` takes the Series X row (and skips the Series S-only move of
/// 220 MiB between heaps that follows); the rest of the title stays Series S.
const X_HEAPS: Patch<'static> = Patch {
    what: "memory heaps: the Series X row of sizes",
    rva: 0x1e1ced9,
    expect: &[0x34, 0x01],
    new: &[0xb0, 0x01],
};

/// Other memory sizes the title picks by the same Series S check (`call
/// +0x75140 ; test al, al ; mov <S> ; mov <X> ; cmovne`): `xor al, al` in
/// place of the test takes the Series X value. With [`X_HEAPS`] only, an
/// output of 2560x1440 got to Game Running and stopped at +0x2473e88 (a
/// 373 MiB ask over the 297 MiB limit +0x1d488a0 sets).
const X_SIZES: [Patch<'static>; 4] = [
    Patch {
        what: "memory sizes: 40 -> 64 MiB (Series X)",
        rva: 0x75429,
        expect: &[0x84, 0xc0],
        new: &[0x30, 0xc0],
    },
    Patch {
        what: "memory sizes: 297 -> 710 MiB limit (Series X)",
        rva: 0x1d488aa,
        expect: &[0x84, 0xc0],
        new: &[0x30, 0xc0],
    },
    Patch {
        what: "memory sizes: 1,029 -> 1,855 MiB and 16 -> 64 MiB (Series X)",
        rva: 0x2479699,
        expect: &[0x84, 0xc0],
        new: &[0x30, 0xc0],
    },
    Patch {
        what: "memory sizes: 250 -> 500 MiB (Series X)",
        rva: 0x325e7df,
        expect: &[0x84, 0xc0],
        new: &[0x30, 0xc0],
    },
];

/// The size `VICTORY_OUTPUT` asks for, if it is one of the title's modes.
fn parse_output(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    OUTPUT_MODES.contains(&size).then_some(size)
}

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes over [`OUTPUT_BYTES`] for `width` x `height` (the same length).
fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT_AT;
    let end = OUTPUT_BYTES.len();
    let mut c = Vec::with_capacity(end);
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
    c.resize(end, 0xcc);
    c
}

/// A patch whose bytes are computed at load time.
struct OwnedPatch {
    what: &'static str,
    rva: usize,
    expect: Vec<u8>,
    new: Vec<u8>,
}

/// The upscaler choice: `mov eax, 6` (own upscaler) then `cmovne eax, ecx`
/// (FSR when the profile asks for it). NOPing the cmovne keeps 6.
const OWN_UPSCALER: Patch<'static> = Patch {
    what: "upscaler: always the title's own",
    rva: 0x7e9426,
    expect: &[0x0F, 0x45, 0xC1],
    new: &[0x0F, 0x1F, 0x00],
};

/// Read-only float constants of this build usable as the FSR scale:
/// value, RVA.
const FSR_SCALES: [(f32, usize); 4] = [
    (0.5, 0x5fc6edc),
    (0.4, 0x5fc6f90),
    (1.0 / 3.0, 0x615a240),
    (0.75, 0x6159b04),
];

/// The render-scale patches for `scale`, with the image at `base`:
/// - the own upscaler's minimum scale (an immediate, 2/3 by default) set to
///   `scale` and its maximum made equal to the minimum (`vmaxss` → `vmovss`),
///   so the scale is fixed;
/// - FSR's scale (a load of 2/3 on Series S) pointed at a constant equal to
///   `scale`, when this build has one, and its maximum size made the scaled
///   size (vtable slot 11 → slot 10's function).
fn render_scale_patches(base: usize, scale: f32, fsr: bool) -> Vec<OwnedPatch> {
    let mut patches = vec![
        OwnedPatch {
            what: "render scale: own upscaler minimum",
            rva: 0x28f1e7e,
            expect: vec![0xAB, 0xAA, 0x2A, 0x3F],
            new: scale.to_le_bytes().to_vec(),
        },
        OwnedPatch {
            what: "render scale: own upscaler maximum = minimum",
            rva: 0x28f1e87,
            expect: vec![0xC5, 0xFA, 0x5F, 0x86, 0x90, 0, 0, 0],
            new: vec![0xC5, 0xFA, 0x10, 0x86, 0x90, 0, 0, 0],
        },
    ];
    if !fsr {
        return patches;
    }
    match FSR_SCALES.iter().find(|(v, _)| (v - scale).abs() < 1e-3) {
        Some(&(_, constant)) => {
            // vmovss xmm0, [rip + disp32]; the next instruction is at +8.
            const LOAD: usize = 0x28ef6b2;
            let disp = (constant as i64 - (LOAD as i64 + 8)) as i32;
            let mut new = vec![0xC5, 0xFA, 0x10, 0x05];
            new.extend_from_slice(&disp.to_le_bytes());
            patches.push(OwnedPatch {
                what: "render scale: FSR scale",
                rva: LOAD,
                expect: vec![0xC5, 0xFA, 0x10, 0x05, 0xA2, 0xE2, 0x86, 0x03],
                new,
            });
            patches.push(OwnedPatch {
                what: "render scale: FSR maximum = scaled size",
                rva: 0x6300ba8,
                expect: ((base + 0x28ef6f0) as u64).to_le_bytes().to_vec(),
                new: ((base + 0x28ef680) as u64).to_le_bytes().to_vec(),
            });
        }
        None => tracing::warn!(
            scale,
            "no FSR constant for this scale (0.5, 0.4, 1/3, 0.75); FSR keeps its own (use {OWN_UPSCALER_ENV}=1)"
        ),
    }
    patches
}

/// The scale `VICTORY_RENDER_SCALE` asks for, if valid.
fn parse_scale(text: &str) -> Option<f32> {
    let v: f32 = text.trim().parse().ok()?;
    (0.2..=1.0).contains(&v).then_some(v)
}

/// Applies the resolution levers asked for in the environment
/// ([`RENDER_SCALE_ENV`], [`OWN_UPSCALER_ENV`]). Returns how many applied.
///
/// # Safety
/// As `disarm_watchdog`.
pub(crate) unsafe fn resolution_levers(base: usize, hash: &blake3::Hash) -> usize {
    let scale = std::env::var(RENDER_SCALE_ENV).ok();
    let own = std::env::var_os(OWN_UPSCALER_ENV).is_some_and(|v| v != "0");
    let output = std::env::var(OUTPUT_ENV).ok();
    let mut x_heaps = std::env::var_os(X_HEAPS_ENV).is_some_and(|v| v == "1");
    if scale.is_none() && !own && output.is_none() && !x_heaps {
        return 0;
    }
    // Every image the loader maps comes here (the title's DLLs too); only
    // the 1.0.2.1 executable has the patched places.
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        tracing::debug!("resolution levers: not the 1.0.2.1 executable; nothing patched");
        return 0;
    }
    let mut applied = 0;
    if let Some(text) = output {
        match parse_output(&text) {
            Some((w, h)) => {
                let code = output_code(w, h);
                let p = Patch {
                    what: "output size: the size asked for written into the settings",
                    rva: OUTPUT_AT,
                    expect: &OUTPUT_BYTES,
                    new: &code,
                };
                // SAFETY: forwarded from this function's contract.
                let done = unsafe { apply(base, &p) };
                applied += usize::from(done);
                if done && (w, h) != (3840, 2160) {
                    // SAFETY: forwarded from this function's contract.
                    applied += usize::from(unsafe { apply(base, &POOL_CHECK) });
                }
                if done && h > 1080 {
                    // SAFETY: forwarded from this function's contract.
                    applied += usize::from(unsafe { apply(base, &POOL_SIZE_S) });
                    x_heaps = std::env::var_os(X_HEAPS_ENV).is_none_or(|v| v != "0");
                }
                tracing::warn!(width = w, height = h, done, "{OUTPUT_ENV}: output size");
            }
            None => tracing::warn!(
                text,
                "{OUTPUT_ENV} wants one of the title's modes: 1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160"
            ),
        }
    }
    if x_heaps {
        // SAFETY: forwarded from this function's contract.
        let done = unsafe { apply(base, &X_HEAPS) };
        applied += usize::from(done);
        if done {
            crate::note_x_heaps();
        }
        for p in &X_SIZES {
            // SAFETY: forwarded from this function's contract.
            applied += usize::from(unsafe { apply(base, p) });
        }
        tracing::warn!(done, "{X_HEAPS_ENV}: memory heaps take their Series X sizes");
    }
    if own {
        // SAFETY: forwarded from this function's contract.
        applied += usize::from(unsafe { apply(base, &OWN_UPSCALER) });
    }
    if let Some(text) = scale {
        match parse_scale(&text) {
            Some(scale) => {
                // With the own upscaler forced, FSR is left as it is.
                for p in render_scale_patches(base, scale, !own) {
                    let p = Patch {
                        what: p.what,
                        rva: p.rva,
                        expect: &p.expect,
                        new: &p.new,
                    };
                    // SAFETY: forwarded from this function's contract.
                    applied += usize::from(unsafe { apply(base, &p) });
                }
            }
            None => tracing::warn!(text, "{RENDER_SCALE_ENV} wants a number in 0.2..=1.0"),
        }
    }
    applied
}

/// Parses `VICTORY_UNLOCK_FPS` (`30..=1000`; `0` or empty disables).
fn parse_unlock_fps(text: &str) -> Option<u32> {
    let v: u32 = text.trim().parse().ok()?;
    (30..=1000).contains(&v).then_some(v)
}

/// Patches for native target FPS `fps` on build `1.0.2.1`:
/// 1. `0x2241fd0` (`get_target_fps`): return `fps as f32` directly in `xmm0`
///    (`mov eax, f32_bits; vmovd xmm0, eax; ret; nop`). Used both at boot
///    (`fwTimer::Init(1.0 / fps)`) and on preset apply (`[0x6849844] = 1/fps`)
///    so `fwTimer::Update` never clamps real QPC delta-time up to 1/30s.
/// 2. `0x1e0fc62` (`apply_preset1` load of `[rdi+0x210]`): `mov eax, fps; nop`
///    so `target_frame_interval_us` (`[0x98f84ac]`) becomes `1_000_000 / fps`.
/// 3. `0x224359a` (`apply_preset2` load of `[rsi+0x210]`): `mov eax, fps; nop`
///    so both `[0x98f84ac]` (internal QPC limiter + `SetFrameIntervalX`) and
///    `[0x6849844]` (`fwTimer` min-dt floor) match `fps`.
fn fps_unlock_patches(fps: u32) -> Vec<OwnedPatch> {
    let fbits = (fps as f32).to_bits().to_le_bytes();
    let ibits = fps.to_le_bytes();
    vec![
        OwnedPatch {
            what: "fps unlock: get_target_fps() returns target f32",
            rva: 0x2241fd0,
            // push rsi; push rdi; sub rsp, 0x28; call 0x504c1b0
            expect: vec![0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0xE8, 0xD5, 0xA1, 0xE0, 0x02],
            // mov eax, f32_bits; vmovd xmm0, eax; ret; nop
            new: vec![
                0xB8, fbits[0], fbits[1], fbits[2], fbits[3], 0xC5, 0xF9, 0x6E, 0xC0, 0xC3, 0x90,
            ],
        },
        OwnedPatch {
            what: "fps unlock: preset apply #1 target_fps",
            rva: 0x1e0fc62,
            // mov eax, dword ptr [rdi+0x210]
            expect: vec![0x8B, 0x87, 0x10, 0x02, 0x00, 0x00],
            // mov eax, fps; nop
            new: vec![0xB8, ibits[0], ibits[1], ibits[2], ibits[3], 0x90],
        },
        OwnedPatch {
            what: "fps unlock: preset apply #2 target_fps",
            rva: 0x224359a,
            // mov eax, dword ptr [rsi+0x210]
            expect: vec![0x8B, 0x86, 0x10, 0x02, 0x00, 0x00],
            // mov eax, fps; nop
            new: vec![0xB8, ibits[0], ibits[1], ibits[2], ibits[3], 0x90],
        },
    ]
}

/// Applies the native FPS unlock hook (`VICTORY_UNLOCK_FPS=30..=1000`).
/// Returns `(applied_count, Some(fps))` when requested on build 1.0.2.1.
///
/// # Safety
/// As `disarm_watchdog`.
pub(crate) unsafe fn fps_unlock(base: usize, hash: &blake3::Hash) -> (usize, Option<u32>) {
    let Ok(raw) = std::env::var(UNLOCK_FPS_ENV) else {
        return (0, None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "0" {
        return (0, None);
    }
    let Some(fps) = parse_unlock_fps(trimmed) else {
        tracing::warn!(text = raw, "{UNLOCK_FPS_ENV} wants an integer in 30..=1000 (or 0 for off)");
        return (0, None);
    };
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        tracing::debug!("fps unlock: not the 1.0.2.1 executable; nothing patched");
        return (0, None);
    }
    let mut applied = 0;
    for p in fps_unlock_patches(fps) {
        let patch = Patch {
            what: p.what,
            rva: p.rva,
            expect: &p.expect,
            new: &p.new,
        };
        // SAFETY: forwarded from this function's contract.
        applied += usize::from(unsafe { apply(base, &patch) });
    }
    (applied, Some(fps))
}

/// `VICTORY_CODE_PATCH=<image file name>@<rva>:<old hex>=<new hex>[;|<rva>:<old>=<new>...]`:
/// byte patches of a mapped image, applied right after it is mapped (no title
/// code has run), each only where the bytes are the old ones. For experiments
/// on what a title decides from a value; the places come with the switch.
/// (`victory_gpu`'s switch of the same name applies the same at device
/// creation: an image patched here keeps the new bytes, and that one then
/// finds them not the old ones and leaves them.)
pub(crate) const CODE_PATCH_ENV: &str = "VICTORY_CODE_PATCH";

/// Applies [`CODE_PATCH_ENV`] to the image `name` mapped at `base`. Returns how
/// many applied.
///
/// # Safety
/// As `disarm_watchdog`.
pub(crate) unsafe fn code_patch(base: usize, name: &str) -> usize {
    let Ok(spec) = std::env::var(CODE_PATCH_ENV) else {
        return 0;
    };
    let Some((module, patches)) = spec.trim().split_once('@') else {
        return 0;
    };
    if !module.trim().eq_ignore_ascii_case(name) {
        return 0;
    }
    let hex = |s: &str| -> Option<Vec<u8>> {
        let s = s.trim();
        (s.len() % 2 == 0).then(|| {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
                .collect()
        })?
    };
    let mut applied = 0;
    for patch in patches
        .split([';', '|'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        let parsed = patch.split_once(':').and_then(|(rva, change)| {
            let rva = usize::from_str_radix(rva.trim().trim_start_matches("0x"), 16).ok()?;
            let (old, new) = change.split_once('=')?;
            Some((rva, hex(old)?, hex(new)?))
        });
        let Some((rva, expect, new)) = parsed else {
            tracing::warn!(patch, "{CODE_PATCH_ENV}: not understood");
            continue;
        };
        if expect.is_empty() || expect.len() != new.len() || expect.len() > 64 {
            tracing::warn!(
                patch,
                "{CODE_PATCH_ENV}: old and new must be 1 to 64 bytes, the same length"
            );
            continue;
        }
        // SAFETY: forwarded from this function's contract; `apply` checks the
        // bytes before it writes.
        applied += usize::from(unsafe {
            apply(
                base,
                &Patch {
                    what: "code patch (VICTORY_CODE_PATCH)",
                    rva,
                    expect: &expect,
                    new: &new,
                },
            )
        });
    }
    applied
}

/// # Safety
/// See `disarm_watchdog`.
unsafe fn apply(base: usize, p: &Patch<'_>) -> bool {
    let at = (base + p.rva) as *mut u8;
    // SAFETY: the offset is inside the mapped .text of this exact build.
    let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
    if now != p.expect || p.new.len() != p.expect.len() {
        tracing::warn!(what = p.what, "hook skipped: the bytes are not the expected ones");
        return false;
    }
    let mut old = 0;
    // SAFETY: changing the protection of those bytes only, restored below.
    if unsafe { VirtualProtect(at as _, p.new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: writable now; the bytes are the ones checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(p.new.as_ptr(), at, p.new.len());
        VirtualProtect(at as _, p.new.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, p.new.len());
    }
    tracing::info!(what = p.what, "hook applied");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_sizes_are_the_titles_modes() {
        assert_eq!(parse_output("2560x1440"), Some((2560, 1440)));
        assert_eq!(parse_output(" 1920X1080 "), Some((1920, 1080)));
        assert_eq!(parse_output("1600x900"), None);
        assert_eq!(parse_output("1440p"), None);
    }

    /// The calls and loads of the block compared are the ones the
    /// replacement keeps, and both of its exits land at the block's end.
    #[test]
    fn the_output_code_keeps_the_titles_path() {
        let target = |b: &[u8], op_end: usize| {
            (OUTPUT_AT + op_end) as i64 + i64::from(i32::from_le_bytes(b[op_end - 4..op_end].try_into().unwrap()))
        };
        let b = &OUTPUT_BYTES;
        assert_eq!(target(b, 27), SET_SCREEN_SIZE as i64);
        assert_eq!(target(b, 50), SET_SCREEN_SIZE as i64);
        assert_eq!(target(b, 61), HEIGHT_CHANGED as i64);
        assert_eq!(target(b, 41), SCREEN_HEIGHT as i64);
        let c = output_code(2560, 1440);
        assert_eq!(c.len(), OUTPUT_BYTES.len());
        assert_eq!(c[1..5], 2560u32.to_le_bytes());
        assert_eq!(c[12..16], 1440u32.to_le_bytes());
        assert_eq!(target(&c, 28), SCREEN_HEIGHT as i64);
        assert_eq!(target(&c, 37), SET_SCREEN_SIZE as i64);
        assert_eq!(target(&c, 48), HEIGHT_CHANGED as i64);
        assert_eq!(41 + c[40] as usize, 61, "je lands at the end");
        assert_eq!(50 + c[49] as usize, 61, "jmp lands at the end");
        assert!(c[50..].iter().all(|&x| x == 0xcc));
        assert_eq!(POOL_CHECK.new.len(), POOL_CHECK.expect.len());
        assert_eq!(POOL_SIZE_S.new.len(), POOL_SIZE_S.expect.len());
        assert_eq!(u32::from_le_bytes(POOL_SIZE_S.expect[1..5].try_into().unwrap()), 82 << 20);
        assert_eq!(u32::from_le_bytes(POOL_SIZE_S.new[1..5].try_into().unwrap()), 128 << 20);
        assert_eq!(POOL_SIZE_S.new[5..], POOL_SIZE_S.expect[5..], "Series X's 64 MiB kept");
    }

    #[test]
    fn scales_outside_the_floor_are_refused() {
        assert_eq!(parse_scale("0.5"), Some(0.5));
        assert_eq!(parse_scale(" 1 "), Some(1.0));
        assert_eq!(parse_scale("0.1"), None);
        assert_eq!(parse_scale("1.5"), None);
        assert_eq!(parse_scale("half"), None);
    }

    #[test]
    fn half_scale_patches_both_upscalers() {
        let base = 0x7ff0_0000_0000;
        let p = render_scale_patches(base, 0.5, true);
        assert_eq!(p.len(), 4);
        assert_eq!(p[0].new, 0.5f32.to_le_bytes());
        // The FSR load now reads 0.5 at 0x5fc6edc: disp from the next instruction.
        assert_eq!(p[2].new, [0xC5, 0xFA, 0x10, 0x05, 0x22, 0x78, 0x6D, 0x03]);
        assert_eq!(p[3].new, ((base + 0x28ef680) as u64).to_le_bytes());
        assert!(p.iter().all(|p| p.new.len() == p.expect.len()));
    }

    #[test]
    fn odd_scales_patch_only_the_own_upscaler() {
        assert_eq!(render_scale_patches(0, 0.6, true).len(), 2);
        assert_eq!(render_scale_patches(0, 0.5, false).len(), 2);
    }

    #[test]
    fn fps_unlock_parses_and_encodes_cleanly() {
        assert_eq!(parse_unlock_fps("60"), Some(60));
        assert_eq!(parse_unlock_fps(" 165 "), Some(165));
        assert_eq!(parse_unlock_fps("0"), None);
        assert_eq!(parse_unlock_fps("29"), None);
        assert_eq!(parse_unlock_fps("1001"), None);
        let patches = fps_unlock_patches(60);
        assert_eq!(patches.len(), 3);
        assert!(patches.iter().all(|p| p.new.len() == p.expect.len()));
        assert_eq!(&patches[0].new[1..5], &60.0f32.to_bits().to_le_bytes());
        assert_eq!(&patches[1].new[1..5], &60u32.to_le_bytes());
        assert_eq!(&patches[2].new[1..5], &60u32.to_le_bytes());
    }
}

