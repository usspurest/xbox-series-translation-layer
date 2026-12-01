//! What DLSS Ray Reconstruction takes of the title's frame beside the
//! upscaling's textures (`VICTORY_DLSS_RR=1`, off by default;
//! `crate::streamline`'s `Guides`): the diffuse albedo, the specular albedo,
//! the shading normals and the roughness, at the render size.
//!
//! The title keeps them in the targets of its main pass, the six colour
//! targets its opaque draws render into together (147 draws a frame at the
//! load-in point, 2026-11-29): in this order an 8-bit RGBA colour (the
//! albedo), three more 8-bit RGBA targets (normals packed over the bytes,
//! the specular reflectance, the material's words), the motion vectors
//! (two 16-bit floats) and a sixth 8-bit RGBA target, with the scene's
//! depth. Some 18 compute programs read them back for the lighting.
//!
//! The pass is found while the title runs, by the formats its six targets
//! are bound with ([`targets`]). At the upscaling a pass of ours
//! ([`guides`]) writes the three guides from them, as the title's own
//! programs take the targets apart (its main pass's pixel program
//! 89069e131eabee03 writes them, 65de113e23fa4fdd and 0ae87df57872cddb read
//! them; worked out from their code, 2026-11-29):
//!
//! - the first target's colour is the diffuse albedo as it is (the base
//!   colour less the metal's share), stored sRGB: read through an sRGB view;
//! - the second target's first byte is one less the roughness, and its other
//!   three one 24-bit word, an octahedral normal of 12 + 12 bits, in the
//!   world's space;
//! - the third target's colour is the specular reflectance F0, stored as e
//!   with F0 = e^2 (2 - e^2).
//!
//! shortcut: Ray Reconstruction's specular albedo is meant to be the
//! reflectance as seen from the eye (the guide's `EnvBRDFApprox2(F0,
//! roughness^2, N.V)`); the title hands the upscaling no camera, so F0
//! itself is given. And the roughness is given as stored (whether the title
//! means the perceptual one or its square is not settled).
//! Sky and cleared pixels are all zeros in the targets: they get no albedo,
//! no reflectance, a normal along z and a roughness of one.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::{HostList, host};
use crate::object::This;

/// `VICTORY_DLSS_RR=1`.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DLSS_RR").is_some_and(|v| v == "1"))
}

/// `VICTORY_DLSS_RR_SHOW=<gain>` (a look at the guides, not a way to play):
/// the upscaling is given, as its colour, the four guides side by side at
/// half size, times the gain: the albedo and the normals (halved and raised
/// by a half) above, the specular albedo and the roughness below. Ray
/// Reconstruction itself is not run then.
pub(crate) fn show() -> Option<f32> {
    static SHOW: OnceLock<Option<f32>> = OnceLock::new();
    *SHOW.get_or_init(|| {
        std::env::var("VICTORY_DLSS_RR_SHOW")
            .ok()?
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|g| g.is_finite() && *g > 0.0)
    })
}

/// The title's programs whose constants the switches below change.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Probe {
    /// `CS_ScreenProbes_ActivateRays`: how many rays a probe asks for.
    Activate,
    /// `CS_ScreenProbes_EvaluateRayRequests*`: how many of them it gets.
    Evaluate,
    /// `CS_ScreenProbes_RadianceSpatialFilter`: the probes' own light,
    /// gathered over the probes around and over frames.
    Filter,
    /// `CS_ScreenProbes_TemporalResolve*`: a pixel's light gathered over
    /// frames (known by `crate::ambient::role`).
    Resolve,
}

/// The program's part in the screen probes, by its name in the container
/// (the resolve is known by its part in the stand-in for the indirect
/// light).
pub(crate) fn probe(container: &[u8]) -> Option<Probe> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_ActivateRays") {
        Some(Probe::Activate)
    } else if has(b"CS_ScreenProbes_EvaluateRayRequests") {
        Some(Probe::Evaluate)
    } else if has(b"CS_ScreenProbes_RadianceSpatialFilter") {
        Some(Probe::Filter)
    } else {
        None
    }
}

/// Where a program has the screen probes' constants (544 bytes, one copy a
/// frame for all of them): root parameter and place in its table, in
/// dwords.
pub(crate) fn probe_constants(part: Probe) -> (u8, u32) {
    match part {
        Probe::Resolve => (1, 224),
        _ => (1, 128),
    }
}

/// One of the switches over the screen probes' constants: its name, the
/// key that steps it while any of them is set, what the key steps through,
/// the title's own value, and the value now (`u32::MAX`: not read yet).
struct Knob {
    name: &'static str,
    key: u16,
    steps: &'static [u32],
    own: u32,
    now: AtomicU32,
}

/// The switches (all off by default; read from the title's programs,
/// 2026-11-29, notes in the working data's logs/rr-knobs and
/// logs/rr-temporal). Any of them set turns the keys on for all four.
///
/// - `VICTORY_PROBE_RAYS=<n>` (0 to 96, F8): a probe has room for 128 rays
///   and always traces 32; the other 96 it asks for by how new its light is
///   (none once it has settled, but for a least number, 16 in the title).
///   The least is raised to `n` and the budget a tile to hold them: at most
///   3,600 x 96 rays more a frame at the native size. Measured at the deck
///   with nothing gathered over frames: 96 against 16 takes the frame's
///   noise down by 40 to 70 % for no frame rate that could be measured.
/// - `VICTORY_PROBE_FRAMES=<k>` (1 to 16, F7): the title gathers a pixel's
///   light over frames with a weight of one over the frames so far and no
///   test of the colour (what a moving thing leaves behind it on the
///   walls). The frames are held to `k`; the title's own 16 is also the
///   most the 4 bits it counts them in can say. At 1 the light boils.
/// - `VICTORY_PROBE_CONFIDENCE=<x>` (1 to 8, F6): the title shortens that
///   gathering where it trusts the old light less (16 x confidence x
///   responsiveness x this scale, 1.0 in the title). shortcut: the same
///   scale weighs the old light of the two caustics' signals, and above 1
///   that weight can pass one there (water's caustics may flare).
/// - `VICTORY_PROBE_ATLAS_FRAMES=<n>` (16 to 128, F5): the probes' own
///   light is gathered over frames before pixels take it, 16 at most in the
///   title (a byte a probe counts them, and a clamp to the probes around
///   holds the old light). Up to 255 (the byte).
/// - `VICTORY_PROBE_CACHE=<n>` (256 to 4,096, F4): the world caches' probes
///   brought up to date a frame (the budget the title's two schedule
///   programs take as a root constant, 256 in the title: `CS_IrradianceCache_Schedule`,
///   whose list holds 32,768, and `CS_Primary_Schedule`, 4,096). More makes
///   the rooms' bounced light follow and settle sooner, for more rays of
///   the card (64 a probe). 0 freezes the cache but for the probes the title
///   schedules whatever the budget (its urgent ones): a check of whether the
///   cache is what moves.
/// - `VICTORY_PROBE_HISTORY_CLAMP=<x>` (1.5 to 100, F2): how far the probes' old light may
///   lie outside the range of the probes around before it is clamped back (CB[0x218], 1.5 in
///   the title). A diagnostic: opened wide, the probes keep their history even where the
///   probes around are noisy (more ghosting): if the boiling calms, they were throwing their
///   history away because of noisy neighbours.
static KNOBS: [Knob; 6] = [
    Knob {
        name: "VICTORY_PROBE_RAYS",
        key: 0x77,
        steps: &[0, 24, 48, 72, 96],
        own: 0,
        now: AtomicU32::new(u32::MAX),
    },
    Knob {
        name: "VICTORY_PROBE_FRAMES",
        key: 0x76,
        steps: &[16, 12, 8, 6, 4, 3, 2, 1],
        own: 16,
        now: AtomicU32::new(u32::MAX),
    },
    Knob {
        name: "VICTORY_PROBE_CONFIDENCE",
        key: 0x75,
        steps: &[100, 150, 200, 400],
        own: 100,
        now: AtomicU32::new(u32::MAX),
    },
    Knob {
        name: "VICTORY_PROBE_ATLAS_FRAMES",
        key: 0x74,
        steps: &[16, 32, 64, 128, 255],
        own: 16,
        now: AtomicU32::new(u32::MAX),
    },
    Knob {
        name: "VICTORY_PROBE_CACHE",
        key: 0x73,
        steps: &[256, 512, 1024, 2048, 4096, 0],
        own: 256,
        now: AtomicU32::new(u32::MAX),
    },
    Knob {
        name: "VICTORY_PROBE_HISTORY_CLAMP",
        key: 0x71,
        steps: &[150, 300, 1000, 10000],
        own: 150,
        now: AtomicU32::new(u32::MAX),
    },
];

/// The world caches' schedule programs ([`cache_budget`]) and the most each one's list holds.
const SCHEDULES: [(&str, u32); 2] = [("29cb081b31c4db70", 32_768), ("321cc098721d9ca3", 4_096)];

/// Before a dispatch of program `hash`: where one of the world caches' schedule programs
/// has its budget among the root constants `words` (each root's), the budget
/// `VICTORY_PROBE_CACHE` gives it: (root, place in it, the new value), for the caller to
/// write and put back after binding; else none. The budget is the one constant that is
/// 256, the title's (else the program is not as read, and is left alone).
pub(crate) fn cache_budget(hash: &str, words: &[Option<&[u32]>]) -> Option<(usize, usize, u32)> {
    if !knobs_on() {
        return None;
    }
    let &(_, most) = SCHEDULES.iter().find(|(h, _)| *h == hash)?;
    let want = knob_now(CACHE).min(most);
    if want == 256 {
        return None;
    }
    let mut at = words.iter().enumerate().flat_map(|(root, w)| {
        w.iter().flat_map(move |w| {
            w.iter()
                .enumerate()
                .filter(|(_, v)| **v == 256)
                .map(move |(i, _)| (root, i))
        })
    });
    let (Some(first), None) = (at.next(), at.next()) else {
        CACHED[1].fetch_add(1, Relaxed);
        return None;
    };
    CACHED[0].fetch_add(1, Relaxed);
    Some((first.0, first.1, want))
}

/// Since the last line: schedule dispatches given the budget, and left alone.
static CACHED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const RAYS: usize = 0;
const FRAMES: usize = 1;
const CONFIDENCE: usize = 2;
const ATLAS: usize = 3;
const CACHE: usize = 4;
const HISTORY_CLAMP: usize = 5;
/// The probes' history clamp (`VICTORY_PROBE_HISTORY_CLAMP`).
const PROBE_CLAMP: usize = 0x218;

/// Whether any of the switches is set.
pub(crate) fn knobs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| KNOBS.iter().any(|k| std::env::var_os(k.name).is_some()))
}

/// A switch's value as its text says it (the confidence in hundredths), or
/// none where the text is not one of its values.
fn parse_knob(which: usize, text: &str) -> Option<u32> {
    let text = text.trim();
    match which {
        RAYS => text.parse::<u32>().ok().filter(|n| *n <= 96),
        FRAMES => text.parse::<u32>().ok().filter(|k| (1..=16).contains(k)),
        CONFIDENCE => text
            .parse::<f32>()
            .ok()
            .filter(|x| (1.0..=8.0).contains(x))
            .map(|x| (x * 100.0).round() as u32),
        CACHE => text
            .parse::<u32>()
            .ok()
            .filter(|n| *n == 0 || (256..=4096).contains(n)),
        HISTORY_CLAMP => text
            .parse::<f32>()
            .ok()
            .filter(|x| (1.5..=100.0).contains(x))
            .map(|x| (x * 100.0).round() as u32),
        _ => text.parse::<u32>().ok().filter(|n| (16..=255).contains(n)),
    }
}

/// A switch's value now: the key's, else its text's, else the title's own.
fn knob_now(which: usize) -> u32 {
    let knob = &KNOBS[which];
    match knob.now.load(Relaxed) {
        u32::MAX => {
            let first = std::env::var(knob.name)
                .ok()
                .and_then(|t| parse_knob(which, &t))
                .unwrap_or(knob.own);
            knob.now.store(first, Relaxed);
            first
        }
        now => now,
    }
}

/// The switches' values, for the window's text; none while none is set.
pub(crate) fn knobs_text() -> Option<String> {
    knobs_on().then(|| {
        format!(
            " | F8 rays +{} | F7 frames {} | F6 confidence x{:.1} | F5 probe frames {} | F4 cache probes {} | F2 probe history clamp x{:.1}",
            knob_now(RAYS),
            knob_now(FRAMES),
            knob_now(CONFIDENCE) as f32 / 100.0,
            knob_now(ATLAS),
            knob_now(CACHE),
            knob_now(HISTORY_CLAMP) as f32 / 100.0
        )
    })
}

/// The keys, looked at once a frame: one pressed with our window in front
/// takes its switch to the next of its steps (after the last, the first).
fn knob_keys() {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    static DOWN: [std::sync::atomic::AtomicBool; 6] =
        [const { std::sync::atomic::AtomicBool::new(false) }; 6];
    for (which, knob) in KNOBS.iter().enumerate() {
        // SAFETY: a plain query of the keyboard.
        let down = unsafe { GetAsyncKeyState(i32::from(knob.key)) } < 0;
        if DOWN[which].swap(down, Relaxed) || !down {
            continue;
        }
        let mut process = 0;
        // SAFETY: plain queries; room for the answer.
        unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
        if process != std::process::id() {
            continue;
        }
        let was = knob_now(which);
        let at = knob.steps.iter().position(|&s| s == was);
        let next = knob.steps[at.map_or(0, |i| (i + 1) % knob.steps.len())];
        knob.now.store(next, Relaxed);
        tracing::info!(
            "{} is {next} from here by its key (it was {was}; the title's own is {})",
            knob.name,
            knob.own
        );
    }
}

/// Places in the constants: the least rays more a probe asks for (of 96)
/// and the rays more a tile may have; the most frames a pixel's light is
/// gathered over (most pixels, and two classes of them by stencil) and the
/// scale of its shortening; the most frames a probe's own light is.
const RAYS_LEAST: usize = 0x1b8;
const RAYS_BUDGET: usize = 0x1c0;
const FRAMES_MOST: [usize; 2] = [0x84, 0x88];
const FRAMES_SCALE: usize = 0x1e8;
const ATLAS_MOST: usize = 0x1c8;

/// Since the last line, by program ([`Probe`] in its order): dispatches
/// with constants as expected, and with constants not found or not so.
static KNOBBED: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];

/// Since the last line, the resolves whose constants were sound: with the title's history
/// off (CB[0x20] = 0), with a pixel's most frames at 1 (CB[0x84]), and all of them.
static HISTORY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last line, the probes' jitter seed (CB[0x28], read at the ray activation):
/// activations, those where it moved on from the last one, moved by exactly one, and the
/// seed's low two bits seen (a bit each; they pick the probes' checkerboard place).
static SEED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SEED_LAST: AtomicU32 = AtomicU32::new(u32::MAX);

/// Since the last line, at the probes' filter (`CS_ScreenProbes_RadianceSpatialFilter`): its
/// sound dispatches, those with the probes' history weight cap CB[0x38] at 0 (no light of
/// last frame kept), and the last CB[0x38] and CB[0x1c8] seen (as bits).
static KEEP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEEP_LAST: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Before a dispatch of one of the programs: its part of the switches is
/// written over the title's words in its `constants` (their address in the
/// title's memory and their size). The title writes these constants anew
/// each frame and the card is given them when the list is sent, so the
/// words are changed where the title put them. A word is only ever taken
/// further from the title's own than the title has it.
pub(crate) fn knob(part: Probe, constants: Option<(u64, u32)>) {
    if !knobs_on() {
        return;
    }
    if part == Probe::Resolve {
        knob_keys();
        knob_line();
    }
    let mut bytes = [0u8; 0x220];
    let found = constants.filter(|&(address, size)| {
        size as usize >= bytes.len() && crate::host::read_into(address as *const u8, &mut bytes)
    });
    let word =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let float = |at: usize| f32::from_bits(word(at));
    // (The probes' grid and layers, and the words themselves, as the
    // programs use them: else these are not the constants read from the
    // code, as in the first frames, and they are left alone.)
    let sound = found.is_some()
        && (8..=64).contains(&word(0x48))
        && (1..=8).contains(&word(0x1f4))
        && (1..=1024).contains(&word(0x40))
        && (1..=1024).contains(&word(0x44))
        && word(RAYS_LEAST) <= 96
        && FRAMES_MOST.iter().all(|&at| (1..=64).contains(&word(at)))
        && (1..=255).contains(&word(ATLAS_MOST))
        && (0.25..=8.0).contains(&float(FRAMES_SCALE));
    static SAID: Mutex<(u32, [u32; 7])> = Mutex::new((0, [u32::MAX; 7]));
    let now = [
        word(RAYS_LEAST),
        word(RAYS_BUDGET),
        word(FRAMES_MOST[0]),
        word(FRAMES_MOST[1]),
        word(FRAMES_SCALE),
        word(ATLAS_MOST),
        word(0x20),
    ];
    let say = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let say = said.0 < 12 && said.1 != now;
        if say {
            *said = (said.0 + 1, now);
        }
        say
    };
    if sound && part == Probe::Filter {
        KEEP[0].fetch_add(1, Relaxed);
        KEEP[1].fetch_add(u64::from(float(0x38) <= 0.0), Relaxed);
        KEEP_LAST[0].store(word(0x38), Relaxed);
        KEEP_LAST[1].store(word(ATLAS_MOST), Relaxed);
    }
    if sound && part == Probe::Activate {
        let seed = word(0x28);
        let last = SEED_LAST.swap(seed, Relaxed);
        SEED[0].fetch_add(1, Relaxed);
        SEED[1].fetch_add(u64::from(seed != last), Relaxed);
        SEED[2].fetch_add(u64::from(seed == last.wrapping_add(1)), Relaxed);
        SEED[3].fetch_or(1 << (seed & 3), Relaxed);
    }
    if sound && part == Probe::Resolve {
        HISTORY[0].fetch_add(u64::from(word(0x20) == 0), Relaxed);
        HISTORY[1].fetch_add(u64::from(word(FRAMES_MOST[0]) == 1), Relaxed);
        HISTORY[2].fetch_add(1, Relaxed);
    }
    if say {
        tracing::info!(
            ?part,
            constants = ?constants.map(|(a, s)| (format!("{a:#x}"), s)),
            sound,
            cells = ?[word(0x40), word(0x44)],
            cell = word(0x48),
            layers = word(0x1f4),
            least_more = word(RAYS_LEAST),
            bias = float(0x1bc),
            budget_a_tile = word(RAYS_BUDGET),
            most_frames = ?FRAMES_MOST.map(word),
            history_on = word(0x20),
            confidence_scale = float(FRAMES_SCALE),
            confidence_terms = ?[float(0xdc), float(0x208), float(0xb8), float(0xbc)],
            probe_most = word(ATLAS_MOST),
            probe_keep = float(0x38),
            probe_clamp = float(0x218),
            ray_lengths = ?[float(0xa0), float(0xa4)],
            "the screen probes' constants, as the title wrote them (VICTORY_PROBE_RAYS, _FRAMES, _CONFIDENCE, _ATLAS_FRAMES)"
        );
    }
    let Some((address, _)) = found.filter(|_| sound) else {
        KNOBBED[part as usize][1].fetch_add(1, Relaxed);
        return;
    };
    // SAFETY (the writes below): words inside constants just read, in
    // memory the title writes each frame; written as the title writes them.
    let put = |at: usize, value: u32| unsafe {
        ((address as usize + at) as *mut u32).write_unaligned(value)
    };
    match part {
        Probe::Activate | Probe::Evaluate => {
            let rays = knob_now(RAYS);
            if rays > word(RAYS_LEAST) {
                put(RAYS_LEAST, rays);
                // (Room for every probe of a tile asking for all 96.)
                if word(RAYS_BUDGET) < 256 * 96 {
                    put(RAYS_BUDGET, 256 * 96);
                }
            }
        }
        Probe::Filter => {
            let most = knob_now(ATLAS);
            if most > word(ATLAS_MOST) {
                put(ATLAS_MOST, most);
            }
            let clamp = knob_now(HISTORY_CLAMP) as f32 / 100.0;
            if clamp > float(PROBE_CLAMP) {
                put(PROBE_CLAMP, clamp.to_bits());
            }
        }
        Probe::Resolve => {
            let frames = knob_now(FRAMES);
            for at in FRAMES_MOST {
                if frames < word(at) {
                    put(at, frames);
                }
            }
            let scale = knob_now(CONFIDENCE) as f32 / 100.0;
            if scale > float(FRAMES_SCALE) {
                put(FRAMES_SCALE, scale.to_bits());
            }
        }
    }
    KNOBBED[part as usize][0].fetch_add(1, Relaxed);
}

/// Every ten seconds or so: the switches' values and how often each
/// program's constants were as expected.
fn knob_line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last
        .get_or_insert_with(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
        < 10.0
    {
        return;
    }
    *last = Some(std::time::Instant::now());
    let counts = KNOBBED
        .each_ref()
        .map(|c| [c[0].swap(0, Relaxed), c[1].swap(0, Relaxed)]);
    let history = HISTORY.each_ref().map(|c| c.swap(0, Relaxed));
    let cached = CACHED.each_ref().map(|c| c.swap(0, Relaxed));
    let seed = SEED.each_ref().map(|c| c.swap(0, Relaxed));
    let keep = KEEP.each_ref().map(|c| c.swap(0, Relaxed));
    tracing::info!(
        "the screen probes' constants{}: dispatches with them as expected and not, the rays' asking {:?}, their granting {:?}, the probes' filter {:?}, the resolve {:?}; resolves with the title's history off {} and a pixel's frames at 1 {} of {}; the caches' schedules given the budget {} and not {}; the jitter seed at {} activations moved {} (by one {}), low bits seen {:#06b}; the probes' filter: {} dispatches, {} with the history cap CB[0x38] at 0 (last {} / frames {})",
        knobs_text().unwrap_or_default(),
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        history[0],
        history[1],
        history[2],
        cached[0],
        cached[1],
        seed[0],
        seed[1],
        seed[2],
        seed[3],
        keep[0],
        keep[1],
        f32::from_bits(KEEP_LAST[0].load(Relaxed)),
        KEEP_LAST[1].load(Relaxed)
    );
}

/// The main pass's targets as last seen: the frame, the title's six colour
/// targets and its depth, the formats they were bound with (the depth's
/// last), and their size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Seen {
    pub frame: u64,
    pub targets: [usize; 6],
    pub depth: usize,
    pub formats: [u32; 7],
    pub size: [u32; 2],
}

/// The sets of such targets seen lately, one a size: the title renders more
/// than one view into targets of these formats (beside the frame's, at the
/// render size, a square one of 960x960 was seen every few frames), and the
/// upscaling asks for the one of its own size.
static SEEN: Mutex<Vec<Seen>> = Mutex::new(Vec::new());

/// Since the last line: times the main pass's targets were set, and the
/// frames that had them.
static SETS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// 8-bit RGBA as a target is bound: typeless, plain or sRGB.
fn rgba8(format: u32) -> bool {
    matches!(format, 27..=29)
}

/// Whether six colour targets bound with `formats` are the main pass's: the
/// motion vectors (two 16-bit floats, 34) fifth among 8-bit RGBA targets.
fn main_pass(formats: &[u32]) -> bool {
    formats.len() >= 6
        && formats[..4].iter().all(|&f| rgba8(f))
        && formats[4] == 34
        && rgba8(formats[5])
}

/// The title set `targets` (its resources) and `depth` for the draws that
/// follow, bound with `formats` (eight colour formats, then the depth's).
/// Called where targets are set: one length test for any set that is not
/// of six.
pub(crate) fn targets(targets: &[usize], depth: usize, formats: &[u32; 9]) {
    if targets.len() != 6 || !main_pass(&formats[..6]) {
        return;
    }
    let frame = crate::frame::current();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let six: [usize; 6] = std::array::from_fn(|i| targets[i]);
    let mut bound = [0u32; 7];
    bound[..6].copy_from_slice(&formats[..6]);
    bound[6] = formats[8];
    SETS[0].fetch_add(1, Relaxed);
    let same = seen
        .iter()
        .position(|s| s.targets == six && s.depth == depth && s.formats == bound);
    match same {
        Some(i) => {
            if seen[i].frame != frame {
                SETS[1].fetch_add(1, Relaxed);
                seen[i].frame = frame;
            }
        }
        None => {
            SETS[1].fetch_add(1, Relaxed);
            let size =
                crate::resource::host_resource(six[0] as crate::object::This).map_or([0, 0], |r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    [d.Width as u32, d.Height]
                });
            let found = Seen {
                frame,
                targets: six,
                depth,
                formats: bound,
                size,
            };
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 16 {
                tracing::info!(
                    frame,
                    size = ?size,
                    formats = ?&bound[..6],
                    depth_format = bound[6],
                    "Ray Reconstruction (VICTORY_DLSS_RR=1): the title's main pass was found by its six targets (albedo, three of 8-bit RGBA, motion vectors, a sixth)"
                );
            }
            // (One a size; a set not seen for a while goes.)
            seen.retain(|s| s.size != size && s.frame + 600 >= frame);
            seen.push(found);
        }
    }
    drop(seen);
    line(frame);
}

/// The main pass's targets of `size`, if this frame or the one before had
/// them.
pub(crate) fn seen(size: [u32; 2]) -> Option<Seen> {
    let frame = crate::frame::current();
    SEEN.lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|s| s.size == size && s.frame + 1 >= frame)
        .copied()
}

/// Every ten seconds or so: how often the pass was seen.
fn line(frame: u64) {
    static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (since, from) = *last.get_or_insert((std::time::Instant::now(), frame));
    if since.elapsed().as_secs_f64() < 10.0 {
        return;
    }
    *last = Some((std::time::Instant::now(), frame));
    let frames = frame.saturating_sub(from).max(1);
    let (sets, with) = (SETS[0].swap(0, Relaxed), SETS[1].swap(0, Relaxed));
    let seen: Vec<([u32; 2], u64)> = SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|s| (s.size, s.frame))
        .collect();
    let [guides, none] = made();
    tracing::info!(
        "Ray Reconstruction (VICTORY_DLSS_RR=1), the main pass: targets of its formats set {:.1} times a frame, {with} frames-and-sizes in {frames} frames; the sizes and the frame each was last seen in: {seen:?} (now {frame}); guides written for {guides} upscalings, {none} upscalings found no main pass of their size",
        sets as f64 / frames as f64
    );
}

/// The guides' pass: one thread a pixel of the render size.
const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0, numDescriptors=3))"
cbuffer Constants : register(b0) { uint2 size; uint show; float gain; }
Texture2D<float4> first : register(t0);
Texture2D<float4> second : register(t1);
Texture2D<float4> third : register(t2);
RWTexture2D<float4> albedo : register(u0);
RWTexture2D<float4> specular : register(u1);
RWTexture2D<float4> normal_roughness : register(u2);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void guides(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) return;
    // (The look at the guides: each quarter of the picture is the whole
    // frame at half size.)
    uint2 half_size = max(size / 2, 1);
    uint2 quarter = show != 0 ? min(id.xy / half_size, 1) : 0;
    uint2 from = show != 0 ? min((id.xy - quarter * half_size) * 2, size - 1) : id.xy;
    float4 a = first[from];
    float4 n = second[from];
    float4 s = third[from];
    // The normal's word: three bytes, 12 bits an axis of the octahedron.
    uint3 b = (uint3)(n.gba * 255.0 + 0.5);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    // (Nothing was drawn here: the sky, or a cleared pixel.)
    if (p == 0 && n.r == 0.0 && a.a == 0.0) {
        albedo[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        specular[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normal_roughness[id.xy] = float4(0.0, 0.0, 1.0, 1.0);
        return;
    }
    float2 o = float2(p & 0xFFF, (p >> 12) & 0xFFF) * (2.0 / 4095.0) - 1.0;
    float z = 1.0 - abs(o.x) - abs(o.y);
    float t = saturate(-z);
    o.x += o.x >= 0.0 ? -t : t;
    o.y += o.y >= 0.0 ? -t : t;
    float3 normal = normalize(float3(o, z));
    float3 e2 = s.rgb * s.rgb;
    if (show != 0) {
        float3 shown = quarter.y == 0 ? (quarter.x == 0 ? a.rgb : normal * 0.5 + 0.5)
                                      : (quarter.x == 0 ? e2 * (2.0 - e2) : (1.0 - n.r));
        albedo[id.xy] = float4(shown * gain, 1.0);
        return;
    }
    albedo[id.xy] = float4(a.rgb, 1.0);
    specular[id.xy] = float4(e2 * (2.0 - e2), 1.0);
    normal_roughness[id.xy] = float4(normal, 1.0 - n.r);
}
"#;

/// Sets of six views kept in the pass's heap, used one after the other (a
/// set is read by the list it was made for: twice the frames a list can be
/// in the air and more).
const SETS_OF_VIEWS: u32 = 64;

struct Pass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
    /// The three guides of a size, and whether they are in the state shaders
    /// read them in (else the one they are written in).
    made: Mutex<Option<([u32; 2], [ID3D12Resource; 3], bool)>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let code = crate::host::compile(SOURCE, s!("guides"), s!("cs_5_1"))?;
    // SAFETY: the root signature is inside the shader; plain creations.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pipeline = device.CreateComputePipelineState(&desc)?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let views: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: SETS_OF_VIEWS * 6,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
        Ok(Pass {
            root,
            pipeline,
            views,
            step: device.GetDescriptorHandleIncrementSize(kind),
            next: AtomicU32::new(0),
            made: Mutex::new(None),
        })
    }
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device)
            .inspect_err(
                |e| tracing::warn!(error = %e, "Ray Reconstruction: no pass for its guides"),
            )
            .ok()
    })
    .as_ref()
}

const WRITTEN: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
const READ: u32 = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32;

fn guide(device: &ID3D12Device, size: [u32; 2]) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain texture creation.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATES(WRITTEN as i32),
            None,
            &mut made,
        )?
    };
    let made = made.ok_or_else(windows::core::Error::empty)?;
    crate::host::name(&made, || {
        format!("a guide of Ray Reconstruction {}x{}", size[0], size[1])
    });
    Ok(made)
}

/// Since the last line: guides made, and upscalings that found no main pass
/// of their size.
static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The three guides of this frame for an upscaling of a `size` render,
/// written into `list` from the main pass's targets, in the state shaders
/// read them in: the albedo, the specular albedo, the normals with the
/// roughness. None where the main pass was not seen at that size, or
/// something of it has no host texture.
pub(crate) fn guides(list: &HostList, size: [u32; 2]) -> Option<[(ID3D12Resource, u32); 3]> {
    let (pass, host) = (pass()?, host()?);
    let Some(seen) = seen(size) else {
        MADE[1].fetch_add(1, Relaxed);
        return None;
    };
    // The title's three targets, as a compute program of its own reads them.
    const SHADER_READ: u32 = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0) as u32;
    let mut sources = Vec::with_capacity(3);
    for &t in &seen.targets[..3] {
        crate::external::prepare_input(list, t as This)?;
        sources.push(crate::external::host_texture(list, t as This, SHADER_READ)?.0);
    }
    let mut made = pass.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.as_ref().is_none_or(|m| m.0 != size) {
        let three = (|| -> windows::core::Result<[ID3D12Resource; 3]> {
            Ok([
                guide(&host.device, size)?,
                guide(&host.device, size)?,
                guide(&host.device, size)?,
            ])
        })()
        .inspect_err(
            |e| tracing::warn!(error = %e, ?size, "Ray Reconstruction: its guides were not made"),
        )
        .ok()?;
        tracing::info!(
            ?size,
            "Ray Reconstruction: three guides of 16-bit floats made (albedo, specular albedo, normals and roughness)"
        );
        *made = Some((size, three, false));
    }
    let (_, three, read) = made.as_mut()?;
    let l = &list.list;
    let slot = pass.next.fetch_add(1, Relaxed) % SETS_OF_VIEWS * 6;
    let view_of = |format| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let written = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    for t in &sources {
        list.keep(t);
    }
    for t in three.iter() {
        list.keep(t);
    }
    let words = [
        size[0],
        size[1],
        u32::from(show().is_some()),
        show().unwrap_or(1.0).to_bits(),
    ];
    // SAFETY: an open list; slots of our heap; live textures in the states
    // the pass reads and writes them in, kept by the list.
    unsafe {
        if *read {
            let back: Vec<_> = three
                .iter()
                .map(|t| {
                    crate::host::transition(
                        t,
                        D3D12_RESOURCE_STATES(READ as i32),
                        D3D12_RESOURCE_STATES(WRITTEN as i32),
                    )
                })
                .collect();
            l.ResourceBarrier(&back);
        }
        let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: pass.views.GetCPUDescriptorHandleForHeapStart().ptr
                + ((slot + i) * pass.step) as usize,
        };
        // (The albedo through an sRGB view: the title binds it so.)
        let formats = [
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        ];
        for (i, t) in sources.iter().enumerate() {
            host.device
                .CreateShaderResourceView(t, Some(&view_of(formats[i])), cpu(i as u32));
        }
        for (i, t) in three.iter().enumerate() {
            host.device.CreateUnorderedAccessView(
                t,
                None::<&ID3D12Resource>,
                Some(&written),
                cpu(3 + i as u32),
            );
        }
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: pass.views.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(slot * pass.step),
        };
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, gpu);
        l.SetPipelineState(&pass.pipeline);
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        let turn: Vec<_> = three
            .iter()
            .map(|t| {
                crate::host::transition(
                    t,
                    D3D12_RESOURCE_STATES(WRITTEN as i32),
                    D3D12_RESOURCE_STATES(READ as i32),
                )
            })
            .collect();
        l.ResourceBarrier(&turn);
    }
    *read = true;
    MADE[0].fetch_add(1, Relaxed);
    Some([
        (three[0].clone(), READ),
        (three[1].clone(), READ),
        (three[2].clone(), READ),
    ])
}

/// Since the last line: guides written, and upscalings that found no main
/// pass of their size.
fn made() -> [u64; 2] {
    [MADE[0].swap(0, Relaxed), MADE[1].swap(0, Relaxed)]
}

#[cfg(test)]
mod tests {
    use super::main_pass;

    /// The guides' pass compiles and its pipeline is made (where there is a
    /// host device).
    #[test]
    fn the_pass_builds() {
        let Some(host) = super::host() else {
            return;
        };
        super::make(&host.device).expect("the guides' pass");
    }

    #[test]
    fn the_main_pass_is_known_by_its_six_formats() {
        // As captured: typeless albedo bound plain or sRGB, three plain, the
        // motion vectors, a sixth.
        assert!(main_pass(&[28, 28, 28, 28, 34, 28]));
        assert!(main_pass(&[29, 28, 28, 28, 34, 28]));
        // Not six of one kind, not the motion vectors elsewhere, not fewer.
        assert!(!main_pass(&[28, 28, 28, 28, 28, 28]));
        assert!(!main_pass(&[28, 28, 28, 34, 28, 28]));
        assert!(!main_pass(&[28, 28, 28, 28, 34]));
        assert!(!main_pass(&[10, 28, 28, 28, 34, 28]));
    }
}
