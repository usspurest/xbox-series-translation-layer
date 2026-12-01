//! A firefly clamp on the screen probes' gathered diffuse light, before the
//! title's temporal resolve takes it into its history (`VICTORY_GI_CLAMP=<k>`,
//! off by default).
//!
//! Measured 2026-11-30 (frames captured raw with the camera still, an
//! interior): the resolve and its history do what the title asks (the frame to
//! frame change of its output is the change of its input over 16, as a
//! gathering over 16 frames gives), but the light `CS_FinalGather_*` hands it
//! (the texture the resolve reads at root 1 + 88 dwords) changes by some 70 %
//! a frame even in 16x16 blocks of the darkest quarter of the picture, and in
//! a tenth of those blocks single pixels are 30 to 160 times the block's
//! median. Each of those stays in the history for some 16 frames: the dark
//! walls boil in blotches.
//!
//! Here each pixel's light is held to `k` times the mean of the 5x5 pixels
//! around it (itself left out), the hue kept: a sample that is bright where
//! its surroundings are not loses what is over that; a lit patch, whose
//! surroundings are lit too, keeps its light. Beyond what the title does on
//! the console: a picture change, behind the switch until a drive confirms.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};
use crate::object::This;

/// Where the resolve reads the gathered diffuse light: (root slot, place in its table, in
/// dwords). Root 1 + 120: the new radiance, an R9G9B9E5 view the host shows as the R32_UINT
/// texture `CS_FinalGather_*` writes (`VICTORY_ALIAS_CAST`). (Root 1 + 88, first taken for
/// it, is the caustic signal A: a clamp there changed nothing seen, even at k 0.1.)
pub(crate) const READS: [(u8, u32); 1] = [(1, 120)];

/// `VICTORY_GI_CLAMP=<k>` (0.05 to 64; below 1 a check that the clamp is in the path: the light flattens): the multiple of the surroundings' mean a
/// pixel is held to; unset or anything else: off.
pub(crate) fn k() -> Option<f32> {
    static K: OnceLock<Option<f32>> = OnceLock::new();
    *K.get_or_init(|| {
        let k = std::env::var("VICTORY_GI_CLAMP").ok()?.trim().parse::<f32>().ok().filter(|k| (0.05..=64.0).contains(k))?;
        tracing::info!(k, "the gathered diffuse light is held to k times its surroundings before the resolve (VICTORY_GI_CLAMP)");
        Some(k)
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(UAV(u0))"
cbuffer Set : register(b0) { float k; uint radius; };
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
#ifndef PACKED
RWTexture2D<float4> light : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void clamp_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float4 c = light[at.xy];
    if (any((asuint(c.rgb) & 0x7f800000u) == 0x7f800000u)) { light[at.xy] = float4(0.0, 0.0, 0.0, c.a); return; }
    float sum = 0.0;
    float n = 0.0;
    int r = int(radius);
    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(at.xy) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) continue;
            float3 q = light[uint2(p)].rgb;
            if (any((asuint(q) & 0x7f800000u) == 0x7f800000u)) continue;
            sum += dot(q, LUMA);
            n += 1.0;
        }
    }
    float has = dot(c.rgb, LUMA);
    float cap = k * max(sum / max(n, 1.0), 1e-5);
    if (has > cap) light[at.xy] = float4(c.rgb * (cap / has), c.a);
}

#else
// The same on an R32_UINT texture holding R9G9B9E5 words (the gather's diffuse output).
RWTexture2D<uint> packed : register(u0);
float3 unpack9e5(uint v) {
    float scale = exp2(float(int(v >> 27) - 15 - 9));
    return float3(float(v & 0x1ff), float((v >> 9) & 0x1ff), float((v >> 18) & 0x1ff)) * scale;
}
uint pack9e5(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float m = max(c.r, max(c.g, c.b));
    int e = max(-16, int(floor(log2(max(m, 1e-30))))) + 1 + 15;
    float scale = exp2(float(e - 15 - 9));
    uint top = uint(floor(m / scale + 0.5));
    if (top == 512) { e += 1; scale *= 2.0; }
    uint3 q = uint3(floor(c / scale + 0.5));
    q = min(q, 511u);
    return q.r | (q.g << 9) | (q.b << 18) | (uint(clamp(e, 0, 31)) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void clamp_packed(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    packed.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 c = unpack9e5(packed[at.xy]);
    float sum = 0.0;
    float n = 0.0;
    int r = int(radius);
    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(at.xy) + int2(dx, dy);
            if (p.x < 0 || p.y < 0 || p.x >= int(w) || p.y >= int(h)) continue;
            sum += dot(unpack9e5(packed[uint2(p)]), LUMA);
            n += 1.0;
        }
    }
    float has = dot(c, LUMA);
    float cap = k * max(sum / max(n, 1.0), 1e-5);
    if (has > cap) packed[at.xy] = pack9e5(c * (cap / has));
}
#endif
"#;

/// Descriptors in the ring of UAVs (a slot a clamp; 4096 lasts many frames).
const VIEWS: u32 = 4096;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// [`Pass::pso`] for R32_UINT textures of R9G9B9E5 words.
    packed: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicU32,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let made = || -> windows::core::Result<Pass> {
            let code = crate::host::compile(SOURCE, s!("clamp_light"), s!("cs_5_1"))?;
            // SAFETY: the root signature is inside the shader; plain creations.
            unsafe {
                let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code)?;
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                };
                let pso = host.device.CreateComputePipelineState(&desc)?;
                let code2 = crate::host::compile(
                    &format!(
                        "#define PACKED
{SOURCE}"
                    ),
                    s!("clamp_packed"),
                    s!("cs_5_1"),
                )?;
                let desc2 = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code2.as_ptr().cast(),
                        BytecodeLength: code2.len(),
                    },
                    ..Default::default()
                };
                let packed = host.device.CreateComputePipelineState(&desc2)?;
                let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
                let views = host
                    .device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })?;
                let step = host.device.GetDescriptorHandleIncrementSize(kind);
                Ok(Pass {
                    root,
                    pso,
                    packed,
                    views,
                    step,
                    next: AtomicU32::new(0),
                })
            }
        };
        made()
            .inspect_err(
                |e| tracing::warn!(error = %e, "no clamp of the gathered light (VICTORY_GI_CLAMP)"),
            )
            .ok()
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Clamps made, and images refused (not a 2D texture with unordered access).
static DONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the clamp is on now: F3 (with the game's window in front) turns it
/// off and on while the switch is set, for a look at the same place both ways.
static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Looks at F3 (once a resolve), and whether the clamp is on.
fn on_now() -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F3};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    static DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // SAFETY: a plain query of the keyboard.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    let ours = || {
        let mut process = 0;
        // SAFETY: plain queries; room for the answer.
        unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
        process == std::process::id()
    };
    if down && !DOWN.swap(true, Relaxed) && ours() {
        let now = !ON.fetch_xor(true, Relaxed);
        tracing::info!(
            on = now,
            "VICTORY_GI_CLAMP turned {} by F3",
            if now { "on" } else { "off" }
        );
    } else if !down {
        DOWN.store(false, Relaxed);
    }
    ON.load(Relaxed)
}

/// For the window's caption: the clamp's state, while the switch is set.
pub(crate) fn caption() -> Option<String> {
    k().map(|k| {
        format!(
            " | F3 GI clamp {}",
            if ON.load(Relaxed) {
                format!("x{k}")
            } else {
                "off".into()
            }
        )
    })
}

/// Before the resolve: clamps `image` (the gathered light it reads) in `list`.
/// Whether anything was recorded (the caller's bindings are then stale).
pub(crate) fn clamp(list: &HostList, image: This) -> bool {
    let (Some(k), Some(pass), Some(host)) = (k(), pass(), host()) else {
        return false;
    };
    if !on_now() {
        return false;
    }
    let Some(texture) = crate::resource::host_resource(image) else {
        return false;
    };
    // SAFETY: live resource.
    let d = unsafe { texture.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
    {
        if DONE[1].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                format = d.Format.0,
                flags = d.Flags.0,
                width = d.Width,
                "gathered light: an image that cannot be clamped"
            );
        }
        return false;
    }
    let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: d.Format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    const WRITTEN: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
    const READ: u32 = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0) as u32;
    crate::list::ensure_state(list, image, WRITTEN);
    list.keep(texture);
    let slot = pass.next.fetch_add(1, Relaxed) % VIEWS;
    let words = [k.to_bits(), 2u32];
    let l = &list.list;
    uav_barrier(l);
    // SAFETY: an open list; a slot of our heap; a live texture in the UAV state.
    unsafe {
        let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: pass.views.GetCPUDescriptorHandleForHeapStart().ptr + (slot * pass.step) as usize,
        };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: pass.views.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(slot * pass.step),
        };
        host.device
            .CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, Some(&view), cpu);
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 2, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, gpu);
        // R32_UINT (42): R9G9B9E5 words; else a float format.
        l.SetPipelineState(if d.Format.0 == 42 {
            &pass.packed
        } else {
            &pass.pso
        });
        l.Dispatch((d.Width as u32).div_ceil(8), d.Height.div_ceil(8), 1);
    }
    uav_barrier(l);
    crate::list::ensure_state(list, image, READ);
    let n = DONE[0].fetch_add(1, Relaxed);
    if n < 3 || n.is_power_of_two() {
        tracing::info!(
            clamps = n + 1,
            refused = DONE[1].load(Relaxed),
            width = d.Width,
            height = d.Height,
            format = d.Format.0,
            k,
            "the gathered light clamped before the resolve (VICTORY_GI_CLAMP)"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::SOURCE;
    use windows::core::s;

    /// Both clamps compile (float textures, and R32_UINT of R9G9B9E5 words).
    #[test]
    fn gi_clamp_shaders_compile() {
        crate::host::compile(SOURCE, s!("clamp_light"), s!("cs_5_1")).expect("float clamp");
        crate::host::compile(
            &format!("#define PACKED\n{SOURCE}"),
            s!("clamp_packed"),
            s!("cs_5_1"),
        )
        .expect("packed clamp");
    }
}
