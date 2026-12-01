//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels from `base` on.
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

#[cfg(test)]
pub(crate) fn readback_test_descriptions() -> (HeapProperties, ResourceDesc) {
    (
        HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 0,
            visible_nodes: 0,
        },
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 41,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 4,
        },
    )
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
// placed_resource_words copies the two field spans on either side of the padding.
const _: () = assert!(std::mem::offset_of!(ResourceDesc, alignment) == 8);
const _: () = assert!(std::mem::offset_of!(ResourceDesc, flags) == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 | 191 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
/// `VICTORY_E5_TARGETS=r11g11b10` (default off): stands in for console
/// `R9G9B9E5` (67) render targets with `R11G11B10_FLOAT` (26) instead of
/// `R16G16B16A16_FLOAT` (10). Like `R9G9B9E5`, `R11G11B10_FLOAT` has no alpha
/// channel (reads 1) and clamps negatives to 0 instead of keeping negative
/// channels that can linger as blotchy walls/skin.
fn e5_stand_in() -> u32 {
    static FMT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *FMT.get_or_init(|| {
        let r11 = std::env::var("VICTORY_E5_TARGETS")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "r11g11b10" | "1" | "26"));
        if r11 { 26 } else { 10 }
    })
}

pub(crate) fn target_format(format: u32) -> u32 {
    let stand_ins: [(u32, u32); 3] = [(86, 28), (115, 28), (67, e5_stand_in())];
    let Some(i) = stand_ins.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            stand_ins.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return stand_ins[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Uploads recorded into this host copy so far: the second and later ones
    /// may leave parts out ([`crate::texture::delta`]).
    pub(crate) uploads: std::sync::atomic::AtomicU32,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// For want of the card's room its host copy is made from this level on
    /// ([`make_small`]; 0: none): the texture shows its small levels, not a
    /// stand-in or another texture, until [`grow_small`] lets it have the
    /// levels its views ask for. Upstream (another project).
    small: std::sync::atomic::AtomicU32,
    /// A copy's source or destination named it ([`host_resource_whole`],
    /// `VICTORY_MUST_SMALL=1` only): never made small on a draw's need.
    whole: std::sync::atomic::AtomicBool,
    /// Grown past the room into free pieces of the blocks ([`grow_small`]
    /// with [`small_in_free`]) from a small copy that began at this level (0:
    /// not so): its next copy goes into a free piece only, else it is made
    /// small again from this level ([`hosted`]).
    free_grown: std::sync::atomic::AtomicU32,
    /// Since when it waits to grow (ms; 0: not so), and its failures to
    /// grow past the room since it last grew or was held for
    /// (`VICTORY_GROW_HOLD=1` only): [`grow_hold`].
    small_since: std::sync::atomic::AtomicU64,
    grow_fails: std::sync::atomic::AtomicU32,
    /// When slot eviction (`crate::slot_evict`) last let its host copy go
    /// with its slots (`crate::host::moment`; 0: not since it came back), and
    /// when a copy made after that came back: not taken so again for a while.
    /// Upstream another project (another project, GPL-3.0-or-later).
    slot_evicted: std::sync::atomic::AtomicU64,
    slot_returned: std::sync::atomic::AtomicU64,
    /// Slot eviction let a host copy of it go with slots shaders pick by
    /// index (`VICTORY_SLOT_EVICT_BY_INDEX`): not let go so again
    /// (`crate::slot_evict::Look`).
    slot_by_index: std::sync::atomic::AtomicBool,
    /// The lowest first level its views asked in the census's window under
    /// way and the one before (`VICTORY_MIP_CENSUS=1` only: [`mip_census`]).
    mip_seen: std::sync::atomic::AtomicU64,
}

/// `VICTORY_MIP_CENSUS=1`: the copies counted by the levels above what
/// their views ask (log only).
#[cfg(windows)]
mod mip_census;
#[cfg(windows)]
pub(crate) use mip_census::view as mip_census_view;

/// Textures waiting to grow: the oldest for the log, `VICTORY_GROW_HOLD`.
#[cfg(windows)]
mod grow_hold;

/// `VICTORY_SWEEP_LIVE=1`: the sweep walks only textures with a host copy.
#[cfg(windows)]
mod live;

/// `VICTORY_SWEEP_URGENT=1`: a block made without room asks for the sweep.
#[cfg(windows)]
mod urgent;
#[cfg(windows)]
pub(crate) use urgent::{due as sweep_urgent_due, note as sweep_urgent_note};

/// `VICTORY_DUP_RANGES=1`: host copies over the same title memory.
#[cfg(windows)]
mod dup_ranges;

/// `VICTORY_SUPERSEDE=1`: placed textures another description took the
/// address of go first at the next sweep.
#[cfg(windows)]
mod supersede;
#[cfg(windows)]
pub(crate) use supersede::said as supersede_said;

/// `VICTORY_RAYS_FIRST=1`: the rays' room is taken before windows and the
/// card's reserve.
#[cfg(windows)]
pub(crate) mod rays_first;

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    // A copy made small (for want of room, or shrunk) keeps its small levels
    // until `grow_small` lets it have more: replaced here, it was made small
    // again at once, and again at the next view of it, each old copy held for
    // a second before it went (upstream, another project: 18 GB of the card's
    // 11 in use within a minute, then a list that would not close). Never
    // marked unless `VICTORY_SMALL_WHEN_FULL=1`.
    if r.host.small.load(Relaxed) != 0 {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    }
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        live::gone(this as usize);
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Whether a new texture the title fills is made from its small levels when
/// the card has no room ([`make_small`]) instead of waiting for room.
/// `VICTORY_SMALL_WHEN_FULL=1` (off unless set here; upstream 38b983ea by
/// another project has it on). Waiting, a slot of it shows a NULL view or the neutral
/// texture (black surfaces, indoors above all) or goes on showing the
/// texture it showed before: the card stays full in play. A texture streamer
/// shows a texture from its small levels until the large ones are in; so
/// does this. Only with [`held_only`] (copies that begin at a later level).
#[cfg(windows)]
pub(crate) fn small_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SMALL_WHEN_FULL")) && held_only()
}

/// `VICTORY_MUST_SMALL=1` (off by default): a texture the title fills whose
/// host copy a draw needs now, to read it through a shader view of a table
/// ([`host_copy_shown`]), gets a copy of its small levels ([`small_base`])
/// when its whole copy would take new memory of the card past the line
/// [`must_small_past`] draws: a block of the texture pool made for a
/// texture that cannot wait (`crate::pool`'s `Grow::Must`), or memory of its
/// own. It is one made small as the queue makes them ([`make_small`]): on
/// the list [`grow_small`] lets grow when there is room. The draw samples a
/// blurrier texture; the card stays within its budget. In the drive of
/// 2026-11-30 the card went past its budget by 2.6 GB, 1.47 GB of it blocks
/// made so, and frame generation stopped ("out of VRAM"). Only with
/// [`held_only`].
#[cfg(windows)]
pub(crate) fn must_small() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_MUST_SMALL")) && held_only()
}

/// Whether host copies may be made small, by [`small_when_full`] or
/// [`must_small`]: views of a copy are then cut to the levels it has
/// (`crate::descriptor::host`'s `from_base`), and copies made small grow.
#[cfg(windows)]
pub(crate) fn small_copies() -> bool {
    small_when_full() || must_small()
}

#[cfg(windows)]
thread_local! {
    /// The host copy asked for on this thread is for a shader view a draw
    /// reads ([`host_copy_shown`]); taken by the first [`hosted`] asked.
    static SHOWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The host copy asked for on this thread is a copy's source or
    /// destination ([`host_resource_whole`]); taken by the first [`hosted`].
    static WHOLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The last [`host_resource_whole`] on this thread made a copy of small
    /// levels whole ([`made_whole_now`]).
    static MADE_WHOLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`host_copy`], for a shader view of a table a draw reads
/// (`crate::descriptor::host`, `crate::draw`) or a barrier (whole
/// resources, no subresource: `crate::list`, `HostList::transition`): what
/// the levels a view shows alone serve, so under `VICTORY_MUST_SMALL=1` the
/// copy may be made of its small levels ([`on_need`]). Copies' sources and
/// destinations ask [`host_resource_whole`] and get whole copies.
#[cfg(windows)]
pub(crate) fn host_copy_shown(this: This) -> Option<std::sync::Arc<HostTexture>> {
    let was = SHOWN.replace(true);
    let copy = host_copy(this);
    SHOWN.set(was);
    copy
}

/// [`host_resource`], for a copy's source or destination (or a read back):
/// the title's subresources, levels and boxes. Under `VICTORY_MUST_SMALL=1`
/// a copy of its small levels (made on a draw's need, or by the queue for
/// want of room) is made whole now, its slots shown from the new one once
/// it is filled ([`want_level`] replaces copies so), and the texture is
/// never made small on a draw's need again ([`on_need`]): a copy into a
/// copy of fewer levels would write past them (a box of the title's level
/// 0 in the small copy's), and [`grow_small`] would make it again from
/// title memory without what the copy wrote. As [`host_resource`] without
/// the switch.
#[cfg(windows)]
pub(crate) fn host_resource_whole<'a>(this: This) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    MADE_WHOLE.set(false);
    if this.is_null() || !must_small() {
        return host_resource(this);
    }
    let was = WHOLE.replace(true);
    let host = host_resource(this);
    WHOLE.set(was);
    host
}

/// Whether the last [`host_resource_whole`] on this thread made a copy of
/// small levels whole: one a draw sampled, whose new copy holds the
/// title's bytes (as the copy it replaced did) before a copy writes it.
#[cfg(windows)]
pub(crate) fn made_whole_now() -> bool {
    MADE_WHOLE.replace(false)
}

/// Since the start: copies of small levels made whole for a copy's source
/// or destination ([`host_resource_whole`], `VICTORY_MUST_SMALL=1`).
#[cfg(windows)]
pub(crate) static SMALL_MADE_WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the start: textures made from their small levels on a draw's need
/// ([`on_need`], `VICTORY_MUST_SMALL=1`); counted in [`SMALL_COUNTS`] too.
#[cfg(windows)]
pub(crate) static SMALL_ON_NEED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_MUST_SMALL`: the level a host copy of title texture `this`
/// (`r`), being made now with its views showing levels from `base` on,
/// begins at if its whole copy finds no room ([`on_need_level`]; 0: whole,
/// as before). `shown`: asked by [`host_copy_shown`].
#[cfg(windows)]
fn on_need(this: This, r: &Resource, shown: bool, base: u32) -> u32 {
    if !shown || !must_small() {
        return 0;
    }
    // (A copy's source or destination once, [`host_resource_whole`]: as
    // one the host wrote.)
    on_need_level(
        fills(&r.desc),
        shown,
        crate::pool::can_wait(),
        crate::texture::host_wrote(this as usize) || r.host.whole.load(std::sync::atomic::Ordering::Relaxed),
        || small_base(&r.desc, small_copy_most()),
        base,
    )
}

/// [`on_need`]'s decision: the level a host copy asked for now begins at if
/// its whole copy finds no room (0: whole, as before). Only a texture the
/// title fills (`fills`: no render target, depth or unordered access
/// texture, whose contents are on the host alone), read through a shader
/// view of a draw's table (`shown`: never a copy's source or destination,
/// whose subresources are the title's, an unordered view or a barrier),
/// that cannot wait (`waits`: the queue makes its own small copies,
/// [`make_small`]), that the host never wrote (`written`: what a copy put
/// there is on the host alone); and only if its small levels (`small`,
/// [`small_base`], asked last: 0 for one level or none the host can begin
/// at) are fewer than its views show (`base`).
#[cfg(any(windows, test))]
fn on_need_level(fills: bool, shown: bool, waits: bool, written: bool, small: impl FnOnce() -> u32, base: u32) -> u32 {
    if !fills || !shown || waits || written {
        return 0;
    }
    let small = small();
    if small > base { small } else { 0 }
}

/// Whether `len` new bytes of the card's memory for a host copy a draw
/// needs now go past the line `VICTORY_MUST_SMALL` keeps ([`past_need_line`]).
#[cfg(windows)]
pub(crate) fn must_small_past(len: u64) -> bool {
    crate::host::host()
        .and_then(|h| h.video_memory())
        .is_some_and(|[budget, used, ..]| past_need_line(budget, used, len, keep_free_bytes(), room_line(budget)))
}

/// Whether `len` new bytes of the card's memory with `used` of `budget` in
/// use go past the budget less the reserve `keep` ([`keep_line`],
/// `VICTORY_TEXTURE_KEEP_FREE_MB`), or without one past the texture room
/// line `line` ([`room_line`]).
#[cfg(any(windows, test))]
fn past_need_line(budget: u64, used: u64, len: u64, keep: u64, line: u64) -> bool {
    used.saturating_add(len) > if keep > 0 { keep_line(budget, keep) } else { line }
}

/// The most bytes of the console layout a host copy made for want of room
/// may take (`VICTORY_SMALL_COPY_KB`, 256 KiB by default, 16 at least: a
/// 256x256 texture of a byte a texel and its smaller levels).
#[cfg(windows)]
pub(crate) fn small_copy_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SMALL_COPY_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            .max(16)
            << 10
    })
}

/// The level a small host copy of a texture described by `desc` begins at:
/// the first level the host can have as level 0 ([`base_level`]) whose
/// levels from it on take at most `most` bytes of the console layout; 0: the
/// texture cannot be cut so (one level, not 2D, an XOR layout, sides in
/// whole blocks only at levels larger than that ...).
#[cfg(windows)]
fn small_base(desc: &ResourceDesc, most: u64) -> u32 {
    let levels = u32::from(desc.mip_levels);
    if levels <= 1 {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    // (Weighed at the level the copy begins at: [`base_level`] may move it
    // to a larger one, in whole blocks; a 1920x1080 BC7 texture has only
    // levels 0 and 1 so, and 700 KB from level 1 is no small copy.)
    (1..levels)
        .map(|level| base_level(desc, level))
        .find(|&base| base > 0 && layout.bytes_from(read_from(layout, base)) <= most)
        .unwrap_or(0)
}

/// Textures made small for want of room ([`make_small`]), oldest first, for
/// [`grow_small`].
#[cfg(windows)]
static SMALL: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Since the start: textures made small for want of room; those grown to
/// their levels again; those gone before they grew.
#[cfg(windows)]
pub(crate) static SMALL_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the start: textures without a smaller level, small whole, made whole
/// for want of room ([`make_small`]).
#[cfg(windows)]
pub(crate) static SMALL_COUNTS_WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Since the start, why a texture waiting for room was not made small: the
/// switch off; not a texture the title fills; not placed; an alias; it has a
/// host copy; refused; no smaller level the host can begin at; then, counted
/// by the pass (`draw.rs`): the pass's count reached, the card past 97 % with
/// the blocks' free part, the slot's view neither a shader view of a texture
/// nor a view of a texture placed in the title's heap.
#[cfg(windows)]
pub(crate) static SMALL_WHY: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Of the slots counted as with no texture view in [`SMALL_WHY`]: no view
/// read; a view of a buffer; an unordered access view; another view.
#[cfg(windows)]
pub(crate) static SMALL_NO_VIEW: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The memory line's report on textures made small for want of room ([`make_small`],
/// `VICTORY_SMALL_WHEN_FULL=1`; upstream another project): printed once there are any.
pub(crate) fn log_small_levels() {
    use std::sync::atomic::Ordering;
    // (Texture memory made by path, and `VICTORY_SMALL_HARD_STOP`, every
    // line: `crate::pool::paths`. Host copies over the same title memory,
    // `VICTORY_DUP_RANGES=1`.)
    tracing::info!("{}", crate::pool::paths::line());
    dup_ranges::line_due();
    let s = SMALL_COUNTS.each_ref().map(|n| n.load(Ordering::Relaxed));
    let w = SMALL_WHY.each_ref().map(|n| n.load(Ordering::Relaxed));
    let v = SMALL_NO_VIEW.each_ref().map(|n| n.load(Ordering::Relaxed));
    if s[0] > 0 || w.iter().any(|&n| n > 0) {
        tracing::info!(
            "textures made from their small levels for want of room (VICTORY_SMALL_WHEN_FULL), since the \
             start: {}, grown to their levels since {}, gone before they grew {}; waiting to grow now {}; \
             not made small: switch off {}, not filled by the title {}, not placed {}, an alias {}, refused \
             {}, no smaller level {}, the pass's count reached {}, the card past 97 % {}, no texture view {} \
             (none {}, of a buffer {}, unordered {}, other {}); shown from the host copy they had {}; made \
             whole, small whole {}{}{}{}{}",
            s[0],
            s[1],
            s[2],
            small_waiting(),
            w[0],
            w[1],
            w[2],
            w[3],
            w[5],
            w[6],
            w[7],
            w[8],
            w[9],
            v[0],
            v[1],
            v[2],
            v[3],
            w[4],
            SMALL_COUNTS_WHOLE.load(Ordering::Relaxed),
            // (Only with `VICTORY_MUST_SMALL=1`: without it, the line as before.)
            if must_small() {
                format!(
                    "; made small on a draw's need (VICTORY_MUST_SMALL) {}, made whole for a copy {}",
                    SMALL_ON_NEED.load(Ordering::Relaxed),
                    SMALL_MADE_WHOLE.load(Ordering::Relaxed)
                )
            } else {
                String::new()
            },
            // (Only with `VICTORY_SMALL_IN_FREE=1`.)
            if let Some(floor) = small_in_free_floor() {
                let f = SMALL_IN_FREE.each_ref().map(|n| n.load(Ordering::Relaxed));
                format!(
                    "; past the 97 % into free pieces of blocks (VICTORY_SMALL_IN_FREE): made small {}, refused left {} \
                     (no free piece by the look {}, none at the making {}); grown into free pieces past the room {}, \
                     kept small for no piece or the floor of {} MB {}, small again for no piece at the making {}",
                    f[IN_FREE_MADE],
                    f[IN_FREE_NO_PIECE] + f[IN_FREE_NOT_MADE],
                    f[IN_FREE_NO_PIECE],
                    f[IN_FREE_NOT_MADE],
                    f[IN_FREE_GROWN],
                    floor >> 20,
                    f[IN_FREE_KEPT_SMALL],
                    f[IN_FREE_SMALL_AGAIN]
                )
            } else {
                String::new()
            },
            // (The oldest waiting to grow, every 5 s; `VICTORY_GROW_HOLD`.)
            grow_hold::line(),
            // (Only with `VICTORY_SMALL_RESERVE_MB`.)
            crate::pool::reserve_line()
        );
    }
}

/// Textures made small for want of room and not grown yet.
#[cfg(windows)]
pub(crate) fn small_waiting() -> usize {
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The card has no room for new textures (`room`): title texture `this`,
/// which has no host copy yet, gets one of its small levels only
/// ([`small_base`]), and is grown when there is room ([`grow_small`]).
/// False if it cannot be (not a placed 2D texture the title fills with
/// several levels, the host refused it, the switch is off): it waits for
/// room as before. Upstream (another project).
#[cfg(windows)]
pub(crate) fn make_small(this: This) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let why = |reason: usize| {
        SMALL_WHY[reason].fetch_add(1, Relaxed);
        false
    };
    if this.is_null() || !small_when_full() {
        return why(0);
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !fills(&r.desc) {
        return why(1);
    }
    if !r.host.placed.load(Relaxed) {
        return why(2);
    }
    // (Asked without a pin: nothing here may drop a title texture's last
    // reference.)
    if is_aliased(this) {
        return why(3);
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    // It has a host copy already (a slot written with another view of it, or
    // a new record of the same view): shown from that copy, which takes no
    // more of the card. Held instead, the slot showed the neutral texture
    // while the card was full. A copy without all its levels is marked
    // small, so that its views do not replace it (`want_level`) before there
    // is room.
    if let Some((host, _)) = made.as_ref() {
        SMALL_WHY[4].fetch_add(1, Relaxed);
        if host.base > 0 && r.host.small.load(Relaxed) == 0 {
            r.host.small.store(host.base, Relaxed);
            grow_hold::waits_from(r);
            drop(made);
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
            SMALL_COUNTS[0].fetch_add(1, Relaxed);
        }
        return true;
    }
    if r.host.refused.load(Relaxed) {
        return why(5);
    }
    if r.host.small.load(Relaxed) != 0 {
        return true;
    }
    let base = small_base(&r.desc, small_copy_most());
    if base == 0 {
        // No smaller level to begin at (one level, a layout not cut so),
        // but small whole: all of it, as cheap as a small copy.
        if footprint(&r.desc).is_some_and(|f| f.size <= small_copy_most()) {
            SMALL_COUNTS_WHOLE.fetch_add(1, Relaxed);
            return true;
        }
        return why(6);
    }
    r.host.small.store(base, Relaxed);
    grow_hold::waits_from(r);
    drop(made);
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
    SMALL_COUNTS[0].fetch_add(1, Relaxed);
    true
}

/// With room again: textures made small ([`make_small`]) get the levels
/// their views ask for, the oldest first, up to `most` bytes of their whole
/// console layouts this call. A host copy made small is replaced (as by
/// [`want_level`]: made and uploaded at the next texture pass, its slots
/// showing the small one until that upload has run); one not made yet just
/// loses the mark. Returns how many grew. Upstream (another project); here
/// the slots are made due after the table's lock is let go.
///
/// `in_free` (the card without room, [`small_in_free`]): its floor. A copy
/// is replaced only if its whole layout fits a free piece of a block there
/// is (`crate::pool::fits_free`) and leaves the floor free in the blocks
/// with what grew before it this call ([`grow_keeps_floor`]); else it stays
/// small, its copy kept, and at the back of the list. (A probe: the copy's
/// making may still find no free piece, the free bytes in holes too short:
/// it is made small again then, never into a new block, [`hosted`].)
#[cfg(windows)]
pub(crate) fn grow_small(most: u64, in_free: Option<u64>) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    // (`VICTORY_SMALL_HARD_STOP`: at the budget nothing grows, `crate::pool::paths`.)
    if crate::pool::paths::growth_held() {
        return 0;
    }
    let list = std::mem::take(&mut *SMALL.lock().unwrap_or_else(|e| e.into_inner()));
    if list.is_empty() {
        return 0;
    }
    let free = if in_free.is_some() { crate::pool::texture_room() } else { 0 };
    let mut failed_looks = 0u32;
    // (The shortest whole layout that failed a look this call, and those
    // that failed: [`small_in_free`] only.)
    let mut failed_least = u64::MAX;
    let mut failed = Vec::new();
    let mut keep = Vec::new();
    let mut due = Vec::new();
    let mut grew = 0;
    let mut bytes = 0u64;
    // (`VICTORY_GROW_HOLD=1`, past the room only: the texture held for, no
    // other grows; the one whose hold ran out counts again. [`grow_hold`].)
    let (held, expired) = if in_free.is_some() { grow_hold::begin() } else { (None, None) };
    let mut held_seen = false;
    {
        // (Not waited for: the sweep holds the table a while.)
        let Some(all) = textures_now() else {
            SMALL.lock().unwrap_or_else(|e| e.into_inner()).extend(list);
            grow_hold::not_cooled(expired);
            return 0;
        };
        for at in list {
            if !all.contains(&at) {
                SMALL_COUNTS[2].fetch_add(1, Relaxed);
                continue;
            }
            // SAFETY: in the table, under its lock: a texture leaves it
            // before it is freed.
            let r = unsafe { &*(at as *const Resource) };
            if expired == Some(at) {
                grow_hold::cooled(r);
            }
            if r.host.small.load(Relaxed) == 0 {
                continue;
            }
            if let Some(held) = held {
                if held != at {
                    keep.push(at);
                    continue;
                }
                held_seen = true;
            }
            if bytes >= most {
                keep.push(at);
                continue;
            }
            let mut made = match r.host.made.try_lock() {
                Ok(made) => made,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    keep.push(at);
                    continue;
                }
            };
            // (A copy that holds the levels its views asked for, as one made
            // small for having a copy already may: kept, not made again.)
            // (`VICTORY_MUST_SMALL=1`: nor one a copy wrote, which title
            // memory has not: never so, [`host_resource_whole`], but kept.)
            let asked = r.host.wanted.load(Relaxed);
            let wrote = must_small() && crate::texture::host_wrote(at);
            let replace = !wrote
                && made.as_ref().is_some_and(|(host, _)| {
                    host.base > 0 && (asked == u32::MAX || host.base > base_level(&r.desc, asked))
                });
            // (Past the room into free pieces only: it stays small unless
            // its whole copy fits one and the floor stays free.)
            // (Looked at as [`grow_looks`] says. One at least as long as one
            // that failed this call fails as well: no free piece holds it,
            // and the floor only comes nearer. One that failed goes to the
            // back of the list,
            // so that the next call looks at those behind it: kept in its
            // place, the same large ones at the head took every look of
            // every call, and the small ones behind them never grew.)
            if replace && let Some(floor) = in_free {
                let len = footprint(&r.desc).map_or(0, |f| f.size);
                if !grow_looks(failed_looks, len, failed_least) {
                    keep.push(at);
                    continue;
                }
                if !grow_keeps_floor(free, bytes, len, floor) || !crate::pool::fits_free(len) {
                    failed_looks += 1;
                    failed_least = len;
                    SMALL_IN_FREE[IN_FREE_KEPT_SMALL].fetch_add(1, Relaxed);
                    let could = crate::pool::placeable(len) && grow_keeps_floor(free, 0, len, floor);
                    grow_hold::failed(at, r, len, could);
                    failed.push(at);
                    continue;
                }
                SMALL_IN_FREE[IN_FREE_GROWN].fetch_add(1, Relaxed);
                grow_hold::fitted(at, r);
                // (Its whole copy goes into a free piece only, else it is
                // made small again: [`hosted`].)
                if let Some((host, _)) = made.as_ref() {
                    r.host.free_grown.store(host.base, Relaxed);
                }
            }
            r.host.small.store(0, Relaxed);
            SMALL_COUNTS[1].fetch_add(1, Relaxed);
            // (Grown into a free piece past the room: it waits on until its
            // whole copy is made, [`hosted`].)
            if !(replace && in_free.is_some()) {
                grow_hold::grown(r);
            }
            if replace {
                crate::texture::unstage(at as This);
                r.host.grown.store(true, Relaxed);
                if let Some(old) = made.take() {
                    live::gone(at);
                    REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
                }
                drop(made);
                due.push(r.data() as usize);
            }
            bytes += footprint(&r.desc).map_or(0, |f| f.size);
            grew += 1;
        }
    }
    if let Some(held) = held
        && !held_seen
    {
        grow_hold::left(held);
    }
    {
        let mut small = SMALL.lock().unwrap_or_else(|e| e.into_inner());
        small.extend(keep);
        small.extend(failed);
    }
    // Their slots are due at the next pass, which makes the copy with the
    // levels their views show and shows it once its upload has run: until
    // then they show the small one. By the first byte alone (as if its
    // memory had been mapped again: `descriptor::host::remapped`), the slots
    // of views that begin there: the title packs other textures where its
    // larger levels would be, and a range of its whole size made theirs due
    // as well.
    for at in due {
        crate::descriptor::host::remapped(at, 1);
    }
    grew
}

/// `VICTORY_SMALL_IN_FREE=1` (off by default; with
/// `VICTORY_SMALL_WHEN_FULL=1`): a small copy the card past 97 % of its
/// budget refuses ([`small_room`]) is made all the same if it fits a free
/// piece of a texture block there is (`crate::pool::in_free`): that is the
/// card's memory already, and it takes no new memory, nor a block, nor
/// memory of its own. Refused, its slot showed a NULL view (black) while
/// 213 MB stood free in the blocks (drive of 2026-11-30: 430,828 refusals
/// for the 97 %). And the textures made small grow into free pieces of the
/// blocks past the room too ([`grow_small`]), while the blocks keep
/// [`small_in_free_floor`] free for small copies, and a whole copy that fits
/// no free piece stays small. A new block is made as before: within
/// [`block_room`], the reserve with it.
#[cfg(windows)]
pub(crate) fn small_in_free() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SMALL_IN_FREE")) && small_when_full()
}

/// The bytes of the texture blocks growth past the room leaves free for
/// small copies (`VICTORY_SMALL_IN_FREE_FLOOR_MB`, 128 MB): `None` without
/// [`small_in_free`]. (`VICTORY_POOL_MUST_FLOOR_MB`: at least its floor,
/// `crate::pool::must_floor`.)
#[cfg(windows)]
pub(crate) fn small_in_free_floor() -> Option<u64> {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    small_in_free().then(|| {
        let floor =
            *FLOOR.get_or_init(|| in_free_floor_of(std::env::var("VICTORY_SMALL_IN_FREE_FLOOR_MB").ok().as_deref()));
        floor.max(crate::pool::must_floor())
    })
}

/// [`small_in_free_floor`] from the switch's text: 128 MB unset or
/// unreadable, at most 8,192 (0: none).
#[cfg(any(windows, test))]
fn in_free_floor_of(mb: Option<&str>) -> u64 {
    mb.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(128).min(8192) << 20
}

/// Since the start, with [`small_in_free`]: small copies made in free pieces
/// of blocks past the 97 % [`small_room`] weighs; refused all the same for
/// want of a free piece, by the look first (`crate::pool::fits_free`) and at
/// the making (`draw.rs`); textures made small grown into free pieces past
/// the room ([`grow_small`]); kept small there for want of a free piece or
/// of the floor ([`small_in_free_floor`]); and made small again so grown,
/// their whole copy finding no free piece at its making ([`hosted`]). (A
/// copy the texture had already, which the making just found, is none of
/// them.)
#[cfg(windows)]
pub(crate) static SMALL_IN_FREE: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
#[cfg(windows)]
pub(crate) const IN_FREE_MADE: usize = 0;
#[cfg(windows)]
const IN_FREE_NO_PIECE: usize = 1;
#[cfg(windows)]
pub(crate) const IN_FREE_NOT_MADE: usize = 2;
#[cfg(windows)]
const IN_FREE_GROWN: usize = 3;
#[cfg(windows)]
const IN_FREE_KEPT_SMALL: usize = 4;
#[cfg(windows)]
const IN_FREE_SMALL_AGAIN: usize = 5;

/// How a texture the queue makes small is made ([`small_way`]).
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum SmallWay {
    /// Under the 97 % ([`small_room`]): as before, in a free piece or a new
    /// block within [`block_room`].
    Room,
    /// Past it: only into a free piece of a block there is
    /// (`crate::pool::in_free`).
    InFree,
    /// Not made small.
    Refused,
}

/// [`SmallWay`] for a card under the 97 % or not (`room`), with
/// [`small_in_free`] on or not, in a pass that may leave the slot to wait
/// (`may_wait`: not a bake's, not its sources'), and whether a free piece
/// of a block has a place for a small copy (`fits`, asked only past the 97 %).
#[cfg(any(windows, test))]
fn small_way(room: bool, on: bool, may_wait: bool, fits: impl FnOnce() -> bool) -> SmallWay {
    if room {
        SmallWay::Room
    } else if on && may_wait && fits() {
        SmallWay::InFree
    } else {
        SmallWay::Refused
    }
}

/// For the pass over textures picked by index (`draw.rs`): whether a
/// texture without room may be made small with the card's numbers `memory`
/// ([`small_room`]); `in_free` says it may only past the 97 %, into a free
/// piece of a block there is (`crate::pool::in_free`, [`small_in_free`]).
/// `may_wait`: the pass may leave its slot to wait.
#[cfg(windows)]
pub(crate) fn small_may(memory: Option<[u64; 4]>, may_wait: bool, in_free: &mut bool) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    *in_free = false;
    let room = small_room(memory);
    if !room {
        SMALL_WHY[8].fetch_add(1, Relaxed);
    }
    // (`VICTORY_SMALL_RESERVE_MB`: past the 97 % into a free piece of a
    // block or the reserve, `crate::pool::reserve_for`, the switch on
    // alone too.)
    let on = small_in_free() || crate::pool::reserve_on();
    // (The look as it was at most a tenth of a second ago, as
    // [`room_lately`]: asked of many slots a pass. Its making decides.)
    let fits = || {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let tenth = crate::host::now_ms() / 100 + 1;
        let last = LAST.load(Relaxed);
        if last >> 1 == tenth {
            return last & 1 != 0;
        }
        let fits = crate::pool::fits_free(small_copy_most()) || crate::pool::reserve_room(small_copy_most());
        LAST.store((tenth << 1) | u64::from(fits), Relaxed);
        fits
    };
    match small_way(room, on, may_wait, fits) {
        SmallWay::Room => true,
        SmallWay::InFree => {
            *in_free = true;
            true
        }
        SmallWay::Refused => {
            if on && may_wait {
                SMALL_IN_FREE[IN_FREE_NO_PIECE].fetch_add(1, Relaxed);
            }
            false
        }
    }
}

/// The bytes of whole layouts textures made small may grow by this pass
/// without room on the card (`draw.rs`): of `free` bytes free in the
/// texture blocks, what lies past `keep` (512 MiB as before; with
/// [`small_in_free`] its floor), at most `per_pass`; `None`: no growth.
#[cfg(any(windows, test))]
pub(crate) fn grow_most(free: u64, keep: u64, per_pass: u64) -> Option<u64> {
    free.checked_sub(keep).filter(|&f| f > 0).map(|f| f.min(per_pass))
}

/// Whether a whole copy of `len` bytes, grown into free pieces of the
/// blocks after `taken` bytes grown so already, leaves `floor` of `free`
/// free ([`grow_small`] with [`small_in_free`]).
#[cfg(any(windows, test))]
fn grow_keeps_floor(free: u64, taken: u64, len: u64, floor: u64) -> bool {
    taken.checked_add(len).and_then(|n| n.checked_add(floor)).is_some_and(|n| n <= free)
}

/// Whether [`grow_small`] past the room looks for a free piece for a whole
/// copy of `len` bytes after `failed` looks failed this call, the shortest
/// of them `least` long (`u64::MAX`: none): at most 64 failed looks a call
/// (the list may hold tens of thousands, and each look goes through the
/// blocks), and none for a copy as long as one that failed.
#[cfg(any(windows, test))]
fn grow_looks(failed: u32, len: u64, least: u64) -> bool {
    const LOOKS_MOST: u32 = 64;
    failed < LOOKS_MOST && len < least
}

/// Whether the card may still take small copies ([`make_small`]) while it has
/// no room for whole ones: what is in use, less the free part of the texture
/// blocks (a small copy is cut from those first: `crate::pool`), under 97
/// hundredths of its budget (past the budget the system moves the card's
/// memory into the PC's). Upstream (another project).
#[cfg(windows)]
pub(crate) fn small_room(memory: Option<[u64; 4]>) -> bool {
    match memory {
        Some([budget, used, ..]) => used.saturating_sub(crate::pool::texture_room()) < budget / 100 * 97,
        None => true,
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`textures`], or None while another thread holds the table. Upstream
/// (another project).
#[cfg(windows)]
fn textures_now() -> Option<std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>>> {
    match TEXTURES.try_lock() {
        Ok(all) => Some(all),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
///
/// The texture is pinned under the table's lock and handed back held: once
/// the lock is let go the title can drop its last reference, and the
/// caller's alias copy still needs it (a use-after-free, or a copy from the
/// next texture at the same address). One already being released is not
/// returned (upstream 74d6f240). Dropping the handle may free the texture,
/// which takes this table's lock, [`textures`] and the descriptor and
/// texture tables: it must not be dropped with any of them held.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<ResourceRef> {
    alias_with(this, ResourceRef::alive).flatten()
}

/// Whether [`alias_of`] would find a texture for `this`, for callers that
/// only ask: nothing is pinned, so none of them can end up dropping the
/// texture's last reference.
#[cfg(windows)]
pub(crate) fn is_aliased(this: This) -> bool {
    alias_with(this, |_| ()).is_some()
}

/// The lookup behind [`alias_of`]: `found` runs on the texture while the
/// table's lock is still held.
#[cfg(windows)]
fn alias_with<R>(this: This, found: impl FnOnce(This) -> R) -> Option<R> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))?.last()? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    // (Still under `targets`: a texture leaves the table before it is freed.)
    same.then(|| found(other))
}

/// The format the title's shaders write textures as (`R32_UINT`), and the
/// one it reads the same memory as through views it places there
/// (`R9G9B9E5_SHAREDEXP`): every alias of run rdna4-exp-gputiming-lists, 87
/// copies a frame through a buffer and back ([`crate::texture::alias`]),
/// 8.7 ms of the card's time.
#[cfg(windows)]
const CAST_WRITTEN: u32 = 42;
#[cfg(windows)]
const CAST_READ: u32 = 67;

/// Whether textures the host writes as [`CAST_WRITTEN`] are made so that a
/// view of [`CAST_READ`] can show them as they are (relaxed format casting),
/// and views the title places over them in that format show the texture
/// itself instead of a copy of it (`VICTORY_ALIAS_CAST`, on where the
/// device can; `0`: copies, as before).
#[cfg(windows)]
pub(crate) fn cast_on() -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var_os("VICTORY_ALIAS_CAST").is_some_and(|v| v == "0") {
            return false;
        }
        let Some(host) = crate::host::host() else { return false };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        let on = known.is_ok() && o.RelaxedFormatCastingSupported.as_bool() && windows::core::Interface::cast::<ID3D12Device10>(&host.device).is_ok();
        tracing::info!(on, "textures the title writes as R32_UINT and reads as R9G9B9E5 are one texture (VICTORY_ALIAS_CAST)");
        on
    })
}

/// The tag a texture made by [`castable_texture`] carries (private data).
#[cfg(windows)]
const CASTABLE: windows::core::GUID = windows::core::GUID::from_u128(0x5f1c_3a7e_9d24_4b8e_a6f1_27c0_d93e_1b45);

/// A committed texture of the host description `desc` (a 2D one written as
/// [`CAST_WRITTEN`] by unordered access) that views of [`CAST_READ`] can
/// show, in the legacy state `state`; `None` where it is not such a texture
/// or cannot be made (the caller makes it as before).
#[cfg(windows)]
fn castable_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: Option<&[u32; 5]>,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    const TEXTURE2D: u32 = 3;
    const UNORDERED: u32 = 4;
    if !cast_on() || desc.dimension != TEXTURE2D || desc.format != CAST_WRITTEN || desc.flags & UNORDERED == 0 || desc.sample_count > 1 {
        return None;
    }
    // The layout the legacy state is (interop of the two kinds of barriers).
    let layout = match state {
        0 => D3D12_BARRIER_LAYOUT_COMMON,
        0x4 => D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        0x8 => D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        _ => return None,
    };
    let host = crate::host::host()?;
    let device: ID3D12Device10 = windows::core::Interface::cast(&host.device).ok()?;
    // SAFETY: the description has the host layout of `D3D12_RESOURCE_DESC`.
    let plain = unsafe { (&raw const *desc).cast::<D3D12_RESOURCE_DESC>().read() };
    let one = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: as `host_texture_as`'s committed texture; the clear value has
    // the layout of `D3D12_CLEAR_VALUE` (format, then color or depth).
    let made = unsafe {
        device.CreateCommittedResource3(
            &heap,
            crate::host::not_resident(),
            &one,
            layout,
            clear.map(|v| std::ptr::from_ref(v).cast()),
            None::<&ID3D12ProtectedResourceSession>,
            Some(&[DXGI_FORMAT(CAST_READ as i32)]),
            &mut texture,
        )
    };
    if let Err(e) = &made {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(error = %e, desc = ?one, "no castable texture: made as before");
        }
        return None;
    }
    let texture = texture?;
    let tag = 1u8;
    // SAFETY: a live object; one byte of ours.
    unsafe { texture.SetPrivateData(&CASTABLE, 1, Some((&raw const tag).cast())) }.ok()?;
    Some(texture)
}

/// Whether host texture `texture` was made by [`castable_texture`].
#[cfg(windows)]
fn castable(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
    let (mut tag, mut size) = (0u8, 1u32);
    // SAFETY: a live object; room for the one byte.
    unsafe { texture.GetPrivateData(&CASTABLE, &mut size, Some((&raw mut tag).cast())) }.is_ok() && tag == 1
}

/// Placed views of [`CAST_READ`] that a descriptor was made for showing
/// their own host copy ([`cast_source`] was `None` then): those keep being
/// copied into ([`crate::texture::alias`]), as that descriptor may still be
/// in a slot. (A view that is let go and whose address comes again is only
/// copied into once more than it needs.)
#[cfg(windows)]
static UNCAST: std::sync::Mutex<Option<std::collections::HashSet<usize>>> = std::sync::Mutex::new(None);

/// For the placed view `this`: the texture the host writes in its memory
/// ([`alias_of`], held) and its host copy, if a view in the placed view's
/// format can show it ([`castable_texture`]).
#[cfg(windows)]
pub(crate) fn cast_source(
    this: This,
) -> Option<(
    ResourceRef,
    windows::Win32::Graphics::Direct3D12::ID3D12Resource,
)> {
    if this.is_null() || !cast_on() {
        return None;
    }
    let r = resource(this);
    if pc_format(r.desc.format) != CAST_READ {
        return None;
    }
    let source = alias_of(this)?;
    let texture = host_resource(source.as_ptr())?.clone();
    castable(&texture).then_some((source, texture))
}

/// A descriptor of a shader view of `this` was made showing its own host
/// copy: from now on the copies into it stay ([`UNCAST`]).
#[cfg(windows)]
pub(crate) fn shown_uncast(this: This) {
    if !this.is_null() && cast_on() && pc_format(resource(this).desc.format) == CAST_READ {
        UNCAST.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(this as usize);
    }
}

/// The texture a draw's shader view of `this` reads instead of `this`'s
/// host copy, if every descriptor made for it shows that texture (held,
/// [`alias_of`]).
#[cfg(windows)]
pub(crate) fn read_cast(this: This) -> Option<ResourceRef> {
    let (source, _) = cast_source(this)?;
    let uncast = UNCAST.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|u| u.contains(&(this as usize)));
    (!uncast).then_some(source)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether a texture described by `desc` gets its host copy when a view of
/// it is written into a view heap, instead of on its first use: one the
/// host writes through unordered access alone (no target or depth flag)
/// whose texels take `most` bytes or fewer.
///
/// A host copy is made when a list names its texture. A target or a depth
/// texture is always named, by the list that binds it. A texture written
/// through unordered access may never be: the title's programs can take
/// both the view they write and the view they read from the view heap by an
/// index they read from a buffer, and then no list names it. The terrain's
/// virtual texture does: its page table (256x256 R16_UINT, six levels) is
/// written by `terrain_indirection_texture:CS_UpdateIndirection` and read
/// by the tessellated terrain's `PS_TexturedDeferred` that way. Its slot
/// waited for a whole run and read as nothing, so every lookup gave page 0:
/// one tile of the atlas repeated over the ground next to water, and
/// changed as the title drew that page again.
///
/// The size keeps this to tables. Of the 39 such textures nothing else had
/// made after 4,200 frames at a beach, 33 were under 1 MiB (1.9 MiB
/// together, the page table among them); the other six took 91 MiB.
#[cfg(windows)]
fn made_with_view(desc: &ResourceDesc, most: u64) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    const UNORDERED: u32 = 0x4;
    if desc.dimension == BUFFER || desc.flags & TARGET_DEPTH_UNORDERED != UNORDERED {
        return false;
    }
    let Some((bytes, block)) = element(desc.format) else {
        return false;
    };
    let first = desc.width.div_ceil(block)
        * u64::from(desc.height).div_ceil(block)
        * bytes
        * u64::from(desc.depth_or_array_size.max(1))
        * u64::from(desc.sample_count.max(1));
    // (All levels are a third more than the first.)
    let all = if desc.mip_levels == 1 {
        first
    } else {
        first + first / 3
    };
    all <= most
}

/// Whether texture `this` gets its host copy when a view of it is written
/// into a view heap ([`made_with_view`]). `VICTORY_UNORDERED_NOW_KB` is the
/// most its texels take (upstream 1024 by default); unset or 0: none does,
/// as before.
#[cfg(windows)]
pub(crate) fn made_with_its_view(this: This) -> bool {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        let kb = std::env::var("VICTORY_UNORDERED_NOW_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        if kb > 0 {
            tracing::info!(
                kb,
                "VICTORY_UNORDERED_NOW_KB: textures written through unordered access alone, of at most this many KiB, \
                 get their host copies when their views are written into a view heap"
            );
        }
        kb.saturating_mul(1 << 10)
    });
    !this.is_null() && most > 0 && made_with_view(&resource(this).desc, most)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    // (Asked for a draw's shader view: [`host_copy_shown`]. Taken here, so
    // that nothing this makes on the way counts as that.)
    let shown = SHOWN.replace(false);
    // (A copy's source or destination: [`host_resource_whole`], likewise.)
    let whole = WHOLE.replace(false);
    if r.desc.dimension == BUFFER {
        return None;
    }
    // Made small on a draw's need ([`on_need`]): put on the list to grow
    // once the copy's lock is let go, as [`make_small`] does.
    let mut on_need_made = false;
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    // `VICTORY_MUST_SMALL=1`, a copy's source or destination: never made
    // small on a draw's need from now on, and a copy of its small levels
    // (`small`: on a draw's need or the queue's, [`make_small`]) is made
    // whole now, below (replaced as [`want_level`] does; its slots are
    // made again from the new one once its upload has run, `grown`).
    let mut made_whole = false;
    // Grown into free pieces and made small again (below): on the list to
    // grow once the copy's lock is let go.
    let mut small_again = false;
    if whole && make {
        r.host.whole.store(true, Relaxed);
        if r.host.small.load(Relaxed) != 0 && made.as_ref().is_some_and(|(host, _)| host.base > 0) {
            r.host.small.store(0, Relaxed);
            grow_hold::grown(r);
            crate::texture::unstage(this);
            r.host.grown.store(true, Relaxed);
            if let Some(old) = made.take() {
                live::gone(this as usize);
                REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
            }
            made_whole = true;
        }
    }
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        // (By path, and `VICTORY_SMALL_HARD_STOP`'s kind of each copy:
        // `crate::pool::paths`.)
        use crate::pool::paths::Caller;
        let caller = if shown {
            Caller::Shown
        } else if whole {
            Caller::Whole
        } else {
            Caller::Other
        };
        let wrote = crate::texture::host_wrote(this as usize);
        let small_whole = footprint(&r.desc).is_some_and(|f| f.size <= small_copy_most());
        let for_copy = whole;
        let make_at = |level: u32| {
            let kind = crate::pool::paths::kind_of(fills(&r.desc), wrote, for_copy, level, small_whole);
            crate::pool::paths::making(caller, kind, this as usize, || {
                host_texture(&r.desc.from_level(level), r.host.state, clear)
            })
        };
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true) } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        let held = shape_fits && r.host.placed.load(Relaxed) && held_only() && !is_aliased(this);
        if held {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            if first != u32::MAX {
                base = base_level(&r.desc, first);
            }
            // Made small for want of room ([`make_small`]): from that level
            // on (a level the host can have as level 0, as `base` is). 0
            // unless `VICTORY_SMALL_WHEN_FULL=1`.
            base = base.max(r.host.small.load(Relaxed));
        }
        // `VICTORY_MUST_SMALL=1` ([`on_need`]): a draw needs it now and its
        // whole copy would take new memory of the card past the line
        // ([`must_small_past`], asked by `crate::pool`): a copy of its small
        // levels instead, made as any other (past the line too, if no block
        // has a piece for it: far fewer bytes). If the host refuses that,
        // the whole copy, as before.
        let small = if texture.is_none() && held { on_need(this, r, shown, base) } else { 0 };
        // Grown past the room into free pieces of the blocks ([`grow_small`],
        // `VICTORY_SMALL_IN_FREE=1`; not for a copy's source or destination,
        // which is whole): its copy goes into a free piece only, the look
        // that let it grow a probe. Without one, small again from the level
        // its small copy began at, in a free piece too; without one for that
        // either, made as any other by a pass that can wait (a block within
        // the room, or it waits), and none now for a draw's need (asked for
        // again, never refused): never a block past the line for it, as one
        // that cannot wait is given.
        let free_grown = r.host.free_grown.swap(0, Relaxed);
        let texture = match texture {
            Some(texture) => Some(texture),
            None if free_grown > 0 && !whole => {
                let into_free = |level: u32| crate::pool::in_free(|| make_at(level));
                let (mut copy, mut no_piece) = into_free(base);
                if copy.is_none() && no_piece && base < free_grown {
                    r.host.small.store(free_grown, Relaxed);
                    base = free_grown;
                    small_again = true;
                    SMALL_IN_FREE[IN_FREE_SMALL_AGAIN].fetch_add(1, Relaxed);
                    (copy, no_piece) = into_free(base);
                }
                if copy.is_none() && no_piece {
                    if !crate::pool::can_wait() {
                        r.host.free_grown.store(free_grown, Relaxed);
                        drop(made);
                        if small_again {
                            small_listed(this);
                        }
                        return None;
                    }
                    copy = make_at(base);
                }
                // (Grown whole: it waits no more, [`grow_hold`].)
                if copy.is_some() && !small_again {
                    grow_hold::grown(r);
                }
                copy
            }
            None if small > 0 => {
                let whole = base;
                let (copy, past) = crate::pool::small_if_new(|| make_at(whole));
                if copy.is_none() && past {
                    r.host.small.store(small, Relaxed);
                    // (`VICTORY_SMALL_RESERVE_MB`: into the reserve before a
                    // block past the line, `crate::pool::reserve_for`.)
                    let (copy, held) = crate::pool::paths::holding(|| crate::pool::reserve_for(|| make_at(small)));
                    match copy {
                        Some(copy) => {
                            base = small;
                            on_need_made = true;
                            Some(copy)
                        }
                        // (`VICTORY_SMALL_HARD_STOP`: held at the budget, it
                        // waits and is asked for again; never made whole
                        // past the line for want of a place for its small
                        // copy, which took a block without room before. The
                        // pool's own answer: the budget asked again a tenth
                        // of a second later could say "under" and make it
                        // whole with a block.)
                        None if held => {
                            r.host.small.store(0, Relaxed);
                            None
                        }
                        None => {
                            r.host.small.store(0, Relaxed);
                            crate::pool::paths::fell_back();
                            make_at(whole)
                        }
                    }
                } else {
                    copy
                }
            }
            None => make_at(base),
        };
        let Some(texture) = texture else {
            // (Not one that only waits for a place in a block,
            // `crate::pool::waiting`: it is asked for again.)
            if !crate::pool::waits() {
                r.host.refused.store(true, Relaxed);
            } else if small_again {
                drop(made);
                small_listed(this);
            }
            return None;
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.base = base;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        live::made(this as usize);
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
        // Let go by slot eviction and back: counted, and protected a while.
        crate::slot_evict::came_back(this as usize, &r.host.slot_evicted, &r.host.slot_returned);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    let copy = made.clone();
    drop(made);
    if made_whole {
        // (Its slots, which show the small one, again from the new one
        // once what runs now has: the copy that fills it may leave no
        // upload to say so.)
        MADE_WHOLE.set(true);
        SMALL_MADE_WHOLE.fetch_add(1, Relaxed);
        crate::descriptor::host::levels_changed_after(r.data() as u64);
    }
    if on_need_made {
        grow_hold::waits_from(r);
        SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
        SMALL_COUNTS[0].fetch_add(1, Relaxed);
        SMALL_ON_NEED.fetch_add(1, Relaxed);
    }
    if small_again {
        small_listed(this);
    }
    copy
}

/// Texture `this`, made small again ([`hosted`]), on the list to grow, as
/// [`make_small`] puts it there (no copy's lock held).
#[cfg(windows)]
fn small_listed(this: This) {
    grow_hold::waits_from(resource(this));
    SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(this as usize);
    SMALL_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// `VICTORY_SMALL_IN_FREE=1`: the small copy the queue made title texture
/// `this` small for (`crate::pool::in_free`, `draw.rs`) was not made, for
/// want of a free piece. If it has no copy, its mark is taken off again and
/// it leaves the list ([`make_small`] put it on): left there, [`grow_small`]
/// counted it grown and weighed its whole layout against the bytes a pass
/// grows by, though no copy was made, and the queue made it small again
/// (counted again) at the next pass.
#[cfg(windows)]
pub(crate) fn small_not_made(this: This) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_some() || r.host.small.swap(0, Relaxed) == 0 {
        return;
    }
    grow_hold::grown(r);
    drop(made);
    let mut small = SMALL.lock().unwrap_or_else(|e| e.into_inner());
    // (Put on last, as a rule: looked for from the back.)
    if let Some(at) = small.iter().rposition(|&at| at == this as usize) {
        small.remove(at);
    }
    drop(small);
    let _ = SMALL_COUNTS[0].fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1));
}

/// Whether title texture `this` has a host copy now (nothing made, no use
/// counted).
#[cfg(windows)]
pub(crate) fn has_host_copy(this: This) -> bool {
    !this.is_null() && resource(this).host.made.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    // `VICTORY_TEXTURE_KEEP_FREE_MB` ([`keep_free_bytes`]): what is in use
    // less the free part of the texture blocks (new textures take that first,
    // and it is the card's already) stays under the budget less the reserve,
    // whatever the floor or `VICTORY_TEXTURE_BUDGET_MB` would allow. (The
    // line below is at most that too: [`room_line`].)
    if let Some([budget, used, ..]) = memory
        && keep_free_bytes() > 0
        && !keep_room_for(budget, used.saturating_sub(crate::pool::texture_room()), keep_free_bytes())
    {
        return false;
    }
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = texture_budget_limit() {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => weighed(budget, used) < room_line(budget),
        None => filled < WITHOUT_BUDGET,
    }
}

/// `VICTORY_TEXTURE_BUDGET_MB`: the limit [`room`] sets on the bytes of the
/// host copies of textures the title fills instead of weighing the card's
/// use, read once; `None` unset (or not a number).
#[cfg(windows)]
fn texture_budget_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    })
}

/// What [`room`] and the sweep ([`let_go_idle`]) weigh against the line, in
/// bytes of a budget of `budget` with `used` in use: the card's use less
/// the free part of the texture blocks (new textures take that first), with
/// what is kept for buffer copies and render targets.
///
/// And while the card has no room for a new block of textures
/// ([`block_room`], `crate::pool::gate`) not less than [`blocks_full`]: the
/// free part of the blocks is then all the room there is, whatever the
/// card's use says. (The use less the free part can lie far under the line
/// then: the reserve for render targets was given up, or the blocks were
/// made under a larger budget. The queue would hand out textures that find
/// no place, and the sweep would let none go.) `VICTORY_POOL_GATE=0`: the
/// first sum alone, as before.
#[cfg(windows)]
fn weighed(budget: u64, used: u64) -> u64 {
    weighed_for(budget, used, false)
}

/// [`weighed`], for the sweep when `sweep`: while no block can be made and
/// a texture waited for a place lately, only the free ranges that could
/// hold it count as free (`crate::pool::usable_room`). Free bytes split
/// into holes too short for what waits are no room: idle textures go
/// until ranges join (a 22 MB texture waited behind 400 MB free in holes
/// of a few MB, and the sweep, which weighed the bytes, let nothing go).
/// One sweep in two rests weighs so (`crate::pool::usable_room`). The
/// queue's room test keeps the bytes: small textures still fit.
#[cfg(windows)]
fn weighed_for(budget: u64, used: u64, sweep: bool) -> u64 {
    let free = crate::pool::texture_room();
    let by_use = used.saturating_sub(free)
        + crate::shadow::card_room_kept()
        + targets_room_kept()
        + ray_weighed(budget, used);
    if crate::pool::gate() && !block_room(Some([budget, used, 0, 0])) {
        let usable = if sweep { crate::pool::usable_room().map_or(free, |usable| usable.min(free)) } else { free };
        by_use.max(blocks_full(room_line(budget), usable))
    } else {
        by_use
    }
}

/// What is weighed against `line` while no block of textures can be made,
/// with `free` bytes free in the blocks there are: under the line while
/// more than a block's worth is free (the queue has room), and so that the
/// sweep, which lets idle textures go from 2 % of the budget under the line
/// until 5 % under it, keeps 2 to 5 % of the budget and a block's worth
/// free in the blocks.
#[cfg(any(windows, test))]
fn blocks_full(line: u64, free: u64) -> u64 {
    (line + POOL_BLOCK).saturating_sub(free)
}

/// A block of textures (`crate::pool`).
#[cfg(any(windows, test))]
const POOL_BLOCK: u64 = 64 << 20;

/// Whether the card has room for one more block of textures
/// (`crate::pool::gate`): its whole use (not less the free part of the
/// blocks: a block made is the card's memory in use whatever lies in it),
/// with the block, with what is kept for card copies of title buffers not
/// made yet and with what is still to come of render targets
/// ([`targets_to_come`]), stays within the queue's line ([`room_line`]).
/// Always while the textures the title fills hold less than their floor
/// ([`texture_floor_bytes`]), as [`room`]; and without the system's numbers.
///
/// The line and not the budget: the line is the budget less what is left
/// for what the host makes with no room test, and the queue and the sweep
/// steer to it. What is to come is counted because a block never comes back
/// as a whole: made into room that render targets take minutes later, it
/// puts the card over.
#[cfg(windows)]
pub(crate) fn block_room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some([budget, used, ..]) = memory else {
        return true;
    };
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    // (Under `VICTORY_TEXTURE_KEEP_FREE_MB` never past the budget less the
    // reserve, the floor or not: [`keep_free_bytes`].)
    let room = keep_fits_for(budget, used, POOL_BLOCK, keep_free_bytes())
        && (filled < texture_floor_bytes(Some(budget))
            || block_fits(
                used,
                crate::shadow::card_room_kept() + targets_to_come() + ray_weighed(budget, used),
                room_line(budget),
            ));
    crate::pool::note_full(!room);
    room
}

/// [`block_room`]'s sum: `used` bytes in use and `kept` to come, with one
/// more block, within `line`.
#[cfg(any(windows, test))]
fn block_fits(used: u64, kept: u64, line: u64) -> bool {
    used + kept + POOL_BLOCK <= line
}

/// Whether `len` more bytes of title memory by address go into the card's
/// own memory (`crate::shadow::by_address`): while the card's use with
/// them, and with what is still to come of render targets
/// ([`targets_to_come`]), stays under 97 hundredths of `budget`.
///
/// The rule was the 97 hundredths alone. With the texture blocks held under
/// the queue's line (`crate::pool::gate`) the card has room again, and title
/// memory by address would take it up to that mark at once; the render
/// targets then grow for minutes with no room test and put the card over its
/// budget again. Such memory is not given back either.
///
/// What is to come never settles here (this tree's [`targets_to_come`] has
/// no settle rule, and the upscaler's own targets are not counted in
/// [`targets_now`]): on a 14.7 GB card it can hold the mark 1-2 GB lower
/// for a whole run, and such memory then lies in the PC's. Hence its own
/// switch: `VICTORY_BY_ADDRESS_TARGETS=0` weighs none of it. With
/// `VICTORY_POOL_GATE=0` none is weighed either: the rule as before.
#[cfg(windows)]
pub(crate) fn by_address_room(budget: u64, used: u64, len: u64) -> bool {
    // (`VICTORY_RAYS_FIRST=1`: within the rays' room and under 97 % of the
    // budget, before the reserve.)
    if rays_first::sure(budget, used, len) {
        return true;
    }
    // (`VICTORY_CARD_KEEP_FREE_ALL=1`: never past the budget less
    // `VICTORY_TEXTURE_KEEP_FREE_MB`, the room kept for rays too.)
    if !card_keep_fits(budget, used, len) {
        return false;
    }
    // (`VICTORY_RAY_ROOM_MB`: within what was kept for it, and under
    // `VICTORY_RAY_ROOM_AHEAD_MB` within the budget too.)
    if crate::guide::ray_room_sure(budget, used, len) {
        return true;
    }
    let to_come = if crate::pool::gate() && by_address_targets() { targets_to_come() } else { 0 };
    by_address_fits(budget, used, len, to_come)
}

/// Whether [`by_address_room`] keeps room for the render targets still to
/// come (`VICTORY_BY_ADDRESS_TARGETS=0`: not).
#[cfg(windows)]
fn by_address_targets() -> bool {
    crate::toggled!("VICTORY_BY_ADDRESS_TARGETS")
}

#[cfg(any(windows, test))]
fn by_address_fits(budget: u64, used: u64, len: u64, to_come: u64) -> bool {
    used + len + to_come < budget / 100 * 97
}

/// The bytes of render targets and other host copies the host itself
/// writes that are still to come: [`targets_most`] less what such copies
/// hold now. It is weighed for what never comes back (a block of textures,
/// title memory by address).
#[cfg(windows)]
pub(crate) fn targets_to_come() -> u64 {
    targets_most().saturating_sub(targets_now())
}

/// `VICTORY_CARD_ROOM_FOR_TARGETS_MB` in bytes (3,072 MB; 0: none).
#[cfg(windows)]
fn targets_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    })
}

/// Every host texture's bytes less those of the copies the title fills.
#[cfg(windows)]
fn targets_now() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed))
}

/// Whether `bytes` more stay within 95 % of the budget the system gives
/// this process for the card's memory, by what is in use now alone
/// (another project): used for urgent skin/decoration bake source uploads so
/// characters do not bake black/purple when `room` reserves space for future
/// targets.
#[cfg(windows)]
pub(crate) fn within_budget(memory: Option<[u64; 4]>, bytes: u64) -> bool {
    match memory {
        // (Under the budget less `VICTORY_TEXTURE_KEEP_FREE_MB` too.)
        Some([budget, used, ..]) => {
            used.saturating_add(bytes) < under_keep(budget / 100 * 95, budget, keep_free_bytes())
        }
        None => room(memory),
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    targets_most().saturating_sub(targets_now())
}

/// What [`room`] weighs now, in MB, for the log: the card's budget, its
/// use, the free part of the texture blocks, what is kept for card copies
/// of title buffers and for render targets, and the line; then what it
/// comes to ([`weighed`]: more than those terms' sum while no block of
/// textures can be made), what is still to come of render targets
/// ([`targets_to_come`]), and whether the card has room for a new block
/// ([`block_room`]; 1 or 0); then what is weighed of the room kept for rays
/// (`crate::guide::ray_room_weighed`) and all of it not taken yet
/// (`crate::guide::ray_room_kept`: more than the first only under
/// `VICTORY_RAY_ROOM_AHEAD_MB`). `None` without the system's numbers, or
/// under `VICTORY_TEXTURE_BUDGET_MB` (which weighs the textures' own bytes
/// instead).
#[cfg(windows)]
pub(crate) fn room_terms(memory: Option<[u64; 4]>) -> Option<[u64; 11]> {
    if std::env::var_os("VICTORY_TEXTURE_BUDGET_MB").is_some() {
        return None;
    }
    let [budget, used, ..] = memory?;
    let mut terms = [
        budget,
        used,
        crate::pool::texture_room(),
        crate::shadow::card_room_kept(),
        targets_room_kept(),
        room_line(budget),
        weighed(budget, used),
        targets_to_come(),
        0,
        ray_weighed(budget, used),
        crate::guide::ray_room_kept(),
    ]
    .map(|bytes| bytes >> 20);
    terms[8] = u64::from(block_room(memory));
    Some(terms)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
#[cfg(windows)]
fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// The line [`room`] weighs the card's use against, in bytes of a budget
/// of `budget`: [`room_percent`]'s share of it (90 % unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another). The sweep
/// ([`let_go_idle`], `crate::host::vram_keep_below`) and the gate on new
/// texture blocks ([`block_room`]) steer to it too. (Upstream's newer line,
/// the budget less 768 MiB or 5 %, is not taken: it would let the card fill
/// about 0.7 GB further on a 14.7 GB budget.)
///
/// Under `VICTORY_TEXTURE_KEEP_FREE_MB` ([`keep_free_bytes`]) not above the
/// budget less that reserve ([`keep_line`]): the queue, the sweep and the
/// gate on new blocks steer below it then. (At 94 % that is only a reserve
/// past 6 % of the budget, about 890 MB of 14.8 GB: below that the line is
/// lower already.)
#[cfg(windows)]
pub(crate) fn room_line(budget: u64) -> u64 {
    under_keep(budget / 100 * room_percent(), budget, keep_free_bytes())
}

// The reserve below is after another project (author 'a'),
// GPL-3.0-or-later: "host: keep 512 MB of the card's budget free of texture
// copies". Upstream weighs every host texture against the budget less the
// reserve and the card's other bytes, which comes to the card's whole use;
// here the free part of the texture blocks is the card's already and costs
// no new memory, so it counts as room, as everywhere in this tree.

/// The bytes of the card's budget that new texture copies leave free
/// (`VICTORY_TEXTURE_KEEP_FREE_MB`; 0 or unset: none, as before; at most
/// 8,192 MB, and of a budget at most a quarter: [`keep_line`]). Upstream's
/// default is 512 MB; off here, to be tried by a drive. A card that ran to
/// its budget had the driver refuse a command list (0x8007000E) upstream,
/// and frame generation turns itself off short of the budget ("out of
/// VRAM", 2026-11-30 drive): the card needs real headroom.
///
/// It holds the texture queue ([`room`], and [`within_budget`] for the
/// sources of a bake), new blocks of textures ([`block_room`]) and, through
/// [`room_line`], the idle sweep's target ([`let_go_idle`]). Not small
/// copies ([`small_room`]): they go into free pieces of blocks there are,
/// the card's already, or into a block [`block_room`] holds. Blocks made for
/// textures that cannot wait (`crate::pool`'s `Grow::Must`, and their
/// committed fallback), textures with memory of their own, render targets
/// and what DLSS and frame generation make are not held: they have no room
/// test here. `VICTORY_CARD_KEEP_FREE_ALL=1` holds card copies of title
/// buffers and title memory by address too ([`card_keep_line`],
/// [`card_keep_fits`]).
///
/// What it changes: under [`room_percent`]'s line only a reserve larger
/// than the rest of the budget moves the queue, the sweep or the gate
/// (94 %: past about 890 MB of 14.8 GB); a smaller one holds the queue and
/// new blocks only while the title's textures are under their floor
/// ([`texture_floor_bytes`]), and with `VICTORY_CARD_KEEP_FREE_ALL=1` title
/// memory by address. The drive of 2026-11-30 (94 %, 14,801 MB) went past
/// its budget by `Grow::Must` blocks (about 1.5 GB), memory by address
/// through the rays' room (0.8 GB) and memory nothing here counts (0.5 GB):
/// 768 MB alone would have changed none of it, and with
/// `VICTORY_CARD_KEEP_FREE_ALL=1` only the memory by address.
#[cfg(windows)]
pub(crate) fn keep_free_bytes() -> u64 {
    static KEEP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| keep_free_of(std::env::var("VICTORY_TEXTURE_KEEP_FREE_MB").ok().as_deref()))
}

/// [`keep_free_bytes`] from the switch's text.
#[cfg(any(windows, test))]
fn keep_free_of(mb: Option<&str>) -> u64 {
    mb.and_then(|v| v.trim().parse::<u64>().ok()).map_or(0, |mb| mb.min(8192) << 20)
}

/// `VICTORY_CARD_KEEP_FREE_ALL=1` (off by default): [`keep_free_bytes`]
/// holds card copies of title buffers (`crate::shadow`'s `card_room_for`)
/// and title memory by address ([`by_address_room`], the arenas and the ray
/// guide's pool with it) as well. Nothing without the reserve.
#[cfg(windows)]
fn keep_free_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_KEEP_FREE_ALL").is_some_and(|v| v == "1"))
}

/// `line`, for a card copy of a title buffer made up to it: under
/// `VICTORY_CARD_KEEP_FREE_ALL=1` not above the budget less
/// [`keep_free_bytes`].
#[cfg(windows)]
pub(crate) fn card_keep_line(budget: u64, line: u64) -> u64 {
    if keep_free_all() { under_keep(line, budget, keep_free_bytes()) } else { line }
}

/// Whether `len` new bytes of the card's memory with `used` in use leave
/// [`keep_free_bytes`] of `budget` free; always without
/// `VICTORY_CARD_KEEP_FREE_ALL=1`.
#[cfg(windows)]
pub(crate) fn card_keep_fits(budget: u64, used: u64, len: u64) -> bool {
    !keep_free_all() || keep_fits_for(budget, used, len, keep_free_bytes())
}

/// What the texture queue and the gate on new blocks weigh of the room kept
/// for rays (`crate::guide::ray_room_weighed`), with `used` of `budget` in
/// use: under `VICTORY_CARD_KEEP_FREE_ALL=1` and the reserve no more than
/// is left under [`keep_line`]. Rays cannot take the rest
/// ([`card_keep_fits`] holds arenas and the guide's pool there too), and
/// weighed it would hold textures back for room nothing may use. Under
/// `VICTORY_RAYS_FIRST=1` all of it: rays take their room before the reserve.
#[cfg(windows)]
fn ray_weighed(budget: u64, used: u64) -> u64 {
    let ray = crate::guide::ray_room_weighed();
    if keep_free_all() && keep_free_bytes() > 0 && !rays_first::on() {
        ray.min(keep_line(budget, keep_free_bytes()).saturating_sub(used))
    } else {
        ray
    }
}

/// `budget` less `keep`, and less a quarter of it at most (the floor's
/// share, [`texture_floor_bytes`]): a reserve near the budget would leave
/// the queue no room ever and the sweep letting every idle texture go,
/// every sweep, for a line it cannot reach.
#[cfg(any(windows, test))]
fn keep_line(budget: u64, keep: u64) -> u64 {
    budget - keep.min(budget / 4)
}

/// `line`, not above [`keep_line`] (0: `line` as it is).
#[cfg(any(windows, test))]
fn under_keep(line: u64, budget: u64, keep: u64) -> u64 {
    if keep == 0 { line } else { line.min(keep_line(budget, keep)) }
}

/// Whether a use of `weighed` bytes (the card's, less the free part of the
/// texture blocks) is under [`keep_line`] (always with 0).
#[cfg(any(windows, test))]
fn keep_room_for(budget: u64, weighed: u64, keep: u64) -> bool {
    keep == 0 || weighed < keep_line(budget, keep)
}

/// Whether `len` new bytes of the card's memory with `used` in use stay
/// within [`keep_line`] (always with 0).
#[cfg(any(windows, test))]
fn keep_fits_for(budget: u64, used: u64, len: u64, keep: u64) -> bool {
    keep == 0 || used.saturating_add(len) <= keep_line(budget, keep)
}

/// `VICTORY_CARD_BREAKDOWN=1`: a line of what the layer's own host copies
/// hold of the card, beside the texture lines (after upstream 3fed39f8's
/// breakdown of its memory line): host textures and their bytes, of which
/// the copies the title fills and the rest (render targets and other copies
/// the host writes), the free part of the texture blocks, the card's other
/// bytes (in use less both: blocks count whole in what is in use, host
/// textures only their own bytes), and the reserve with its line. The card
/// is asked only with the switch on. Last, what the system counts in use of
/// the PC's memory shared with the card (DXGI's NON_LOCAL group): what did
/// not fit on the card, read over the bus.
#[cfg(windows)]
pub(crate) fn card_breakdown() {
    use std::sync::atomic::Ordering::Relaxed;
    // (`VICTORY_MORE_COUNTERS=1`: its lines, at the same pace.)
    crate::shadow::more_line();
    // (`VICTORY_NOTE_TABLE`: its line, at the same pace.)
    crate::note_table::line();
    static ON:std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BREAKDOWN").is_some_and(|v| v != "0")) {
        return;
    }
    let Some([budget, used, _, shared]) = crate::host::host().and_then(|h| h.video_memory()) else {
        return;
    };
    let host = HOST_TEXTURES[1].load(Relaxed);
    let free = crate::pool::texture_room();
    let line = keep_line(budget, keep_free_bytes());
    tracing::info!(
        "card breakdown: {} host textures ({} MB: {} MB copies the title fills, {} MB render targets and other copies the \
         host writes), {} MB free in texture blocks, {} MB of the card's {} MB in use neither host textures nor free in \
         their blocks; keeping {} MB of a budget of {} MB free (VICTORY_TEXTURE_KEEP_FREE_MB{}): new card memory up to {} MB; \
         {} MB of the PC's memory shared with the card in use (NON_LOCAL){}",
        HOST_TEXTURES[0].load(Relaxed),
        host >> 20,
        KINDS[1].load(Relaxed) >> 20,
        targets_now() >> 20,
        free >> 20,
        used.saturating_sub(host).saturating_sub(free) >> 20,
        used >> 20,
        (budget - line) >> 20,
        budget >> 20,
        if keep_free_all() { ", VICTORY_CARD_KEEP_FREE_ALL=1" } else { "" },
        line >> 20,
        shared >> 20,
        counted_line(host + free, used)
    );
}

/// `VICTORY_MORE_COUNTERS=1`, for the card breakdown line: what the layer
/// counts of its own on the card (`textures`: host textures and the free
/// part of their blocks, then `crate::shadow::more_card_counted` and Ray
/// Reconstruction's estimate) against what the system counts in use of the
/// card (DXGI's LOCAL CurrentUsage, `used`), and what is left of it: the
/// title's own heaps and resources, the swap chain, the drivers, and what
/// we do not count. Empty without the switch.
#[cfg(windows)]
fn counted_line(textures: u64, used: u64) -> String {
    if !crate::shadow::more_counters_on() {
        return String::new();
    }
    let [buffers, windows, mapped, by_address, bottom] = crate::shadow::more_card_counted();
    let rr = crate::streamline::rr_vram().unwrap_or(0);
    let ours = textures + buffers + windows + mapped + by_address + bottom + rr;
    format!(
        "; ours counted {} MB (host textures and their blocks {} MB, card copies of title buffers and their \
         hash twins {} MB, windows on the card {} MB, small buffers mapped on the card {} MB, title memory by address on the card \
         {} MB, the pool of host bottom levels {} MB, Ray Reconstruction's estimate {} MB) against {} MB in use as the system \
         counts it (LOCAL CurrentUsage): {} MB not ours or not counted (VICTORY_MORE_COUNTERS=1)",
        ours >> 20,
        textures >> 20,
        buffers >> 20,
        windows >> 20,
        mapped >> 20,
        by_address >> 20,
        bottom >> 20,
        rr >> 20,
        used >> 20,
        (used as i64 - ours as i64) >> 20
    )
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                Some((host, _)) => copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                }),
                None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB{}; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)",
            crate::host::median::said()
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = SWEEP_IDLE_FRAMES;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let (idle_ms, most, past_line) = match memory {
        Some([budget, used, ..]) if keep => {
            let (weighed, line) = (weighed_for(budget, used, true), room_line(budget));
            let (idle_ms, most) = crate::host::vram_keep_below(budget, weighed, line);
            (idle_ms, most, Some(weighed >= line))
        }
        // `VICTORY_SWEEP_URGENT=1` weighs the line without the keep rule too;
        // without a figure for the card's memory there is none (`None`).
        Some([budget, used, ..]) if urgent::on() => {
            (crate::host::vram_idle_ms(memory), u64::MAX, Some(weighed_for(budget, used, true) >= room_line(budget)))
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX, None),
    };
    // `VICTORY_SWEEP_URGENT=1`: asked for by a block made without room, with
    // the card at or past its keep line.
    let urgent = urgent::take(past_line);
    // Time budget per sweep on `victory-submit` (`VICTORY_SWEEP_MS`, default 2 ms;
    // `0`: unlimited). Without a cap, a single sweep over 50k+ textures under VRAM
    // pressure stalled `victory-submit` for up to 12.5 seconds (pass 28).
    static BUDGET_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let budget_ms = *BUDGET_MS.get_or_init(|| {
        std::env::var("VICTORY_SWEEP_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(2)
    });
    let budget_ms = if urgent { urgent::budget_ms() } else { budget_ms };
    let budget = (budget_ms > 0).then(|| std::time::Duration::from_millis(budget_ms));
    const PART: usize = 16384;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if whole { usize::MAX } else { PART };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    let began = std::time::Instant::now();
    // `VICTORY_SUPERSEDE=1`: the marked placed textures first (without it,
    // nothing); their bytes count toward the sweep's limit.
    let marked = supersede::sweep(idle_ms, budget, began);
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (marked.went, marked.bytes, marked.first);
    let mut to_retire = marked.to_retire;
    let mut why = [0u64; WHY];
    why[Why::LetGo as usize] += went;
    // `VICTORY_SWEEP_LIVE=1`: only textures with a host copy, oldest first.
    if live::on() {
        let left = if most == u64::MAX { most } else { most.saturating_sub(bytes) };
        let swept = live::sweep(idle_ms, left, budget, began);
        for (sum, n) in why.iter_mut().zip(swept.why) {
            *sum += n;
        }
        went += swept.why[Why::LetGo as usize];
        bytes += swept.bytes;
        first = first.or(swept.first);
        to_retire.extend(swept.to_retire);
    } else {
        let all = textures();
        // Scan a bounded window starting from `from` (wrapping cleanly to 0) so
        // we never hold the global `TEXTURES` lock across all 50k+ entries in
        // one synchronous sweep tick.
        let mut slice: Vec<usize> = Vec::with_capacity(part.min(all.len()));
        let mut next_from = 0usize;
        for &at in all.range(from..).take(part) {
            slice.push(at);
            next_from = at.saturating_add(1);
        }
        let mut hit_end = slice.len() < part;
        why[Why::Looked as usize] += slice.len() as u64;
        // With a limit, evict the longest idle in this window first.
        let candidates: Vec<usize> = if most != u64::MAX {
            let mut by_age: Vec<(u64, usize)> = Vec::new();
            for &at in &slice {
                // SAFETY: as below.
                let r = unsafe { &*(at as *const Resource) };
                let used = r.host.used.load(Relaxed);
                if used == 0 {
                    why[Why::NeverUsed as usize] += 1;
                } else if !fills(&r.desc) {
                    why[Why::HostFills as usize] += 1;
                } else if !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                    why[Why::NotIdle as usize] += 1;
                } else {
                    by_age.push((used & 0xffff_ffff, at));
                }
            }
            by_age.sort_unstable();
            by_age.into_iter().map(|(_, at)| at).collect()
        } else {
            slice
        };
        let mut resume_at = None;
        let looked = candidates.len();
        for (i, at) in candidates.into_iter().enumerate() {
            if bytes >= most {
                why[Why::Enough as usize] += (looked - i) as u64;
                break;
            }
            if i & 31 == 31 && budget.is_some_and(|b| began.elapsed() >= b) {
                if most == u64::MAX {
                    resume_at = Some(at);
                    hit_end = false;
                }
                why[Why::OutOfTime as usize] += (looked - i) as u64;
                break;
            }
            // SAFETY: a texture leaves the table before it is freed, under the
            // lock held here (`Drop for Resource`).
            let r = unsafe { &*(at as *const Resource) };
            match let_go_one(at, r, idle_ms) {
                Ok(host) => {
                    why[Why::LetGo as usize] += 1;
                    went += 1;
                    bytes += host.bytes;
                    if first.is_none() {
                        first = Some(at);
                    }
                    to_retire.push(host);
                }
                Err(reason) => why[reason as usize] += 1,
            }
        }
        if part == PART {
            FROM.store(if hit_end { 0 } else { resume_at.unwrap_or(next_from) }, Relaxed);
        }
    }
    for host in to_retire {
        crate::host::retire(host);
    }
    for (count, n) in SWEEP_WHY.iter().zip(why) {
        count.fetch_add(n, Relaxed);
    }
    SWEEP_BYTES.fetch_add(bytes, Relaxed);
    SWEEP_RULE[0].store(idle_ms, Relaxed);
    SWEEP_RULE[1].store(most, Relaxed);
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if urgent {
        urgent::ran(bytes);
    }
    if live::on() {
        live::line_due();
    } else if urgent::on() {
        urgent::line_due();
    }
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
    // Idle copies slots still show, under pressure (`VICTORY_SLOT_EVICT=1`;
    // without it, nothing). After the table is let go: it takes it itself.
    crate::slot_evict::pass(memory, idle_ms, IDLE_FRAMES);
}

// Slot eviction's parts that need a title texture's host side
// (`crate::slot_evict`): upstream another project (another project; from
// another project) with (Eduardo Oliveira)
// (another project) and (another project) and (another project). GPL-3.0-or-later.

/// What slot eviction weighs against its lines, for a budget of `budget`
/// with `used` in use: the bytes its percentages are of, what is counted
/// against them, the texture queue's line and whether its lines may be that
/// byte line (upstream 2fb0d44d). Counted as the queue counts it ([`room`]:
/// [`weighed`], with what is kept for card copies of title buffers, for
/// render targets and for rays), so that eviction starts where the queue
/// says "no room" (upstream 055615fb, #3829: left out, the queue waited for
/// good while eviction never started); the byte line not while the
/// textures hold less than their floor (the queue has room then whatever
/// the use). Under `VICTORY_TEXTURE_BUDGET_MB` the queue weighs the
/// textures' own bytes against that limit instead, and so does eviction:
/// percentages of the limit, up to it (upstream weighed the card's use
/// against percentages of its budget there, which a full limit on a card
/// with room never reaches: the queue waited for good). And
/// `VICTORY_SLOT_EVICT_KEPT=0`: the card's use less the free part of the
/// texture blocks alone, by percentages of the budget.
#[cfg(windows)]
pub(crate) fn evict_counted(budget: u64, used: u64) -> (u64, u64, u64, bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::toggled!("VICTORY_SLOT_EVICT_KEPT") {
        return (budget, used.saturating_sub(crate::pool::texture_room()), room_line(budget), false);
    }
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = texture_budget_limit() {
        return (limit, filled, limit, true);
    }
    let align = filled >= texture_floor_bytes(Some(budget));
    (budget, weighed(budget, used), room_line(budget), align)
}

/// Slot eviction's look at the title textures from `from` on, at most `most`
/// of them under one hold of the table's lock: the idle host copies of
/// textures the title fills that no list holds go into `look`. Where the
/// next part begins (`None`: that was the last).
#[cfg(windows)]
pub(crate) fn evict_look_part(
    from: usize,
    most: usize,
    job: &crate::slot_evict::Job,
    look: &mut crate::slot_evict::Look,
) -> Option<usize> {
    use std::sync::atomic::Ordering::Relaxed;
    let all = textures();
    let (part, next) = crate::slot_evict::table_part(&all, from, most);
    for at in part {
        // SAFETY: in the table, whose lock is held: a texture leaves it
        // before it is freed.
        let r = unsafe { &*(at as *const Resource) };
        let stamp = r.host.used.load(Relaxed);
        if stamp == 0 || !fills(&r.desc) || !crate::host::long_ago(stamp, job.idle_ms, job.frames) {
            continue;
        }
        if crate::texture::host_wrote(at) {
            continue;
        }
        let back = r.host.slot_returned.load(Relaxed);
        if back != 0 && !crate::host::long_ago(back, job.protect_ms, 0) {
            look.protected += 1;
            continue;
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, _)) if std::sync::Arc::strong_count(host) == 1 => {
                look.copies.push((at, stamp & 0xffff_ffff, host.bytes));
                look.raws.insert(windows::core::Interface::as_raw(&host.texture) as usize, at);
                if r.host.slot_by_index.load(Relaxed) {
                    look.once.insert(at);
                }
            }
            Some(_) => look.listed += 1,
            None => {}
        }
    }
    next
}

/// Whether title texture `at`, chosen a while ago, is still one slot
/// eviction may take: still in the table, unused for `idle_ms` and `frames`,
/// with the same host copy (`raw`) held by no list.
#[cfg(windows)]
pub(crate) fn evict_still(at: usize, raw: usize, idle_ms: u64, frames: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let all = textures();
    if !all.contains(&at) {
        return false;
    }
    // SAFETY: in the table, which is held.
    let r = unsafe { &*(at as *const Resource) };
    let stamp = r.host.used.load(Relaxed);
    stamp != 0
        && crate::host::long_ago(stamp, idle_ms, frames)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(host, _)| {
            std::sync::Arc::strong_count(host) == 1
                && windows::core::Interface::as_raw(&host.texture) as usize == raw
        })
}

/// Slot eviction takes the host copy of title texture `at` (its slots put
/// back to waiting already): if it is still in the table, still unused for
/// `idle_ms` and `frames`, the same copy (`raw`) and held by no list, it is
/// let go as the sweep lets one go ([`let_go_one`]) and retired behind the
/// running submissions: `Some(Some((its bytes, whether it was a small
/// copy)))`. `Some(None)`: used meanwhile, it stays. `None`: gone from the
/// table. A copy made small for want of room ([`make_small`]) keeps that
/// mark and its place in [`SMALL`], as upstream (64d4931b, 40e39dbf): a
/// draw that reads its slot through a table makes the copy again without
/// asking for room (`hosted`), small then, and [`grow_small`] lets it have
/// its levels once there is room (or just clears the mark if no copy is
/// there by then). Cleared, it came back whole on a full card, many MB for
/// the 256 KiB let go, and the next pass let it go again. `by_index`: slots
/// shaders pick by index showed it, marked so (`slot_by_index`).
#[cfg(windows)]
pub(crate) fn evict_take(
    at: usize,
    raw: usize,
    idle_ms: u64,
    frames: u64,
    by_index: bool,
) -> Option<Option<(u64, bool)>> {
    use std::sync::atomic::Ordering::Relaxed;
    let all = textures();
    if !all.contains(&at) {
        return None;
    }
    // SAFETY: in the table, which is held.
    let r = unsafe { &*(at as *const Resource) };
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let idle = made.as_ref().is_some_and(|(host, _)| {
        crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, frames)
            && std::sync::Arc::strong_count(host) == 1
            && windows::core::Interface::as_raw(&host.texture) as usize == raw
    });
    if !idle {
        return Some(None);
    }
    // Under the lock: the next use must not find the staging state of the
    // copy let go (it says "uploaded").
    crate::texture::unstage(at as This);
    r.host.wanted.store(u32::MAX, Relaxed);
    // Not used since: the looks pass it by until a use makes its copy again.
    r.host.used.store(0, Relaxed);
    r.host.slot_evicted.store(crate::host::moment().max(1), Relaxed);
    if by_index {
        r.host.slot_by_index.store(true, Relaxed);
    }
    let small = r.host.small.load(Relaxed) != 0;
    let gone = made.take()?;
    // Out of the sweep's list of textures with a copy, as the sweep's own.
    live::gone(at);
    drop(made);
    r.host.gone.store(true, Relaxed);
    drop(all);
    let bytes = gone.0.bytes;
    KINDS[2].fetch_add(1, Relaxed);
    KINDS[3].fetch_add(bytes, Relaxed);
    crate::host::retire(gone);
    Some(Some((bytes, small)))
}

/// Frames a host copy must not have been asked for, besides a time, before
/// the sweep ([`let_go_idle`]) or the cold reclaim ([`cold_reclaim`]) lets
/// it go.
#[cfg(windows)]
const SWEEP_IDLE_FRAMES: u64 = 4;

/// The sweep's rules for one texture of the table, whose lock the caller
/// holds: lets go of its host copy and gives it back (for
/// [`crate::host::retire`]), or says why it stays. A copy goes when it is of
/// a texture the title fills, the host never copied into it, nothing asked
/// for it for `idle_ms` and [`SWEEP_IDLE_FRAMES`] frames, no list holds it
/// and no descriptor slot views it ([`let_go_idle`] has the why of each).
#[cfg(windows)]
fn let_go_one(at: usize, r: &Resource, idle_ms: u64) -> Result<std::sync::Arc<HostTexture>, Why> {
    use std::sync::atomic::Ordering::Relaxed;
    // (Without its lock first: most were used lately or have none.)
    let used = r.host.used.load(Relaxed);
    if used == 0 {
        return Err(Why::NeverUsed);
    }
    if !fills(&r.desc) {
        return Err(Why::HostFills);
    }
    if !crate::host::long_ago(used, idle_ms, SWEEP_IDLE_FRAMES) {
        return Err(Why::NotIdle);
    }
    if crate::texture::host_wrote(at) {
        return Err(Why::HostWrote);
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    match made.as_ref() {
        None => {
            live::gone(at);
            return Err(Why::NoCopy);
        }
        Some(_)
            if !crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, SWEEP_IDLE_FRAMES) =>
        {
            return Err(Why::NotIdle);
        }
        Some((host, _)) if std::sync::Arc::strong_count(host) != 1 => return Err(Why::ListHeld),
        Some((host, _)) if crate::host::references(&host.texture) != 1 => {
            return Err(Why::SlotHeld);
        }
        Some(_) => {}
    }
    // Under the lock: the next use must not find the staging state of the
    // texture let go (it says "uploaded").
    crate::texture::unstage(at as This);
    r.host.wanted.store(u32::MAX, Relaxed);
    let Some((host, _)) = made.take() else {
        return Err(Why::NoCopy);
    };
    live::gone(at);
    drop(made);
    r.host.gone.store(true, Relaxed);
    KINDS[2].fetch_add(1, Relaxed);
    KINDS[3].fetch_add(host.bytes, Relaxed);
    Ok(host)
}

/// `VICTORY_COLD_RECLAIM=1` (off by default): [`cold_reclaim`] runs.
#[cfg(windows)]
fn cold_reclaim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_COLD_RECLAIM").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_COLD_RECLAIM=1: host copies of placed textures over title memory that is not mapped any more are let go \
                 on a thread of their own"
            );
        }
        on
    })
}

/// Since the start ([`cold_reclaim`]): walks; textures noted (with a host
/// copy); of them cold (their memory's first page not mapped); let go, and
/// their bytes; kept, shown by a slot; held by a list; not idle; gone,
/// mapped again or another texture by the time they were let go; for
/// another reason; and the longest hold of the table's lock, microseconds.
#[cfg(windows)]
pub(crate) static COLD_RECLAIMED: [std::sync::atomic::AtomicU64; 11] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Textures noted under one hold of the table's lock ([`cold_reclaim`]),
/// and let go under one: the title's threads add and remove placed textures
/// under it while they stream, thousands a second.
const COLD_NOTE_PART: usize = 4096;
const COLD_LET_GO_PART: usize = 64;

/// How long a cold texture must not have been asked for before it goes.
const COLD_IDLE_MS: u64 = 2000;

/// Of `noted` (a texture and its memory), those whose memory's first page
/// `mapped` says is not mapped.
fn cold_of(noted: Vec<(usize, usize)>, mapped: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    noted
        .into_iter()
        .filter(|&(_, memory)| !mapped(memory))
        .collect()
}

/// Lets go of the host copies of placed textures the title fills whose
/// title memory's first page is not mapped any more ([`cold_line`]'s test),
/// by the sweep's rules ([`let_go_one`], idle [`COLD_IDLE_MS`]), on a thread
/// of its own. The sweep, on the submitting thread with 2 ms a second
/// (`VICTORY_SWEEP_MS`), looked at 54-65 thousand textures a line and let go
/// of 1.6-5.3 thousand, leaving 19-24 thousand when its time was up, while
/// 10,770 such copies (1.67 GB) lay in the texture blocks and the card stood
/// at its line (13,096 MB against 13,151; drive of 2026-11-28 23:15). The
/// table's lock is held while noting and while letting go, in parts
/// ([`COLD_NOTE_PART`], [`COLD_LET_GO_PART`]) with the lock let go between
/// them, never while the page map is read; a texture gone from the table,
/// over other memory, or mapped again by then stays as it is. Only textures
/// with a host copy are noted: the first walks held the lock 170-320 ms
/// each, nine in ten of the cold ones without a copy any more, and the
/// frames came 100 ms apart one time in ten (drive of 2026-11-28 23:27).
#[cfg(windows)]
pub(crate) fn cold_reclaim() {
    use std::sync::atomic::Ordering::Relaxed;
    if !cold_reclaim_on() {
        return;
    }
    static RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if RUNNING.swap(true, Relaxed) {
        return;
    }
    let walk = || {
        let began = std::time::Instant::now();
        let mut longest = std::time::Duration::ZERO;
        let mut noted: Vec<(usize, usize)> = Vec::new();
        let mut from = 0usize;
        loop {
            let held = std::time::Instant::now();
            let all = textures();
            let mut last = None;
            for &at in all.range(from..).take(COLD_NOTE_PART) {
                last = Some(at);
                // SAFETY: as in `let_go_idle`.
                let r = unsafe { &*(at as *const Resource) };
                if !(r.host.placed.load(Relaxed)
                    && r.host.used.load(Relaxed) != 0
                    && fills(&r.desc))
                {
                    continue;
                }
                // Only with a host copy now (busy: perhaps).
                if r.host.made.try_lock().map_or(true, |made| made.is_some()) {
                    noted.push((at, r.data() as usize));
                }
            }
            drop(all);
            longest = longest.max(held.elapsed());
            let Some(at) = last else {
                break;
            };
            from = at + 1;
            std::thread::yield_now();
        }
        let mut c = [0u64; 11];
        c[0] = 1;
        c[1] = noted.len() as u64;
        let cold = cold_of(noted, |memory| {
            crate::texture::committed(memory as *const u8, 1)
        });
        c[2] = cold.len() as u64;
        for part in cold.chunks(COLD_LET_GO_PART) {
            let mut to_retire = Vec::new();
            {
                let held = std::time::Instant::now();
                let all = textures();
                for &(at, memory) in part {
                    if !all.contains(&at) {
                        c[8] += 1;
                        continue;
                    }
                    // SAFETY: in the table, whose lock is held.
                    let r = unsafe { &*(at as *const Resource) };
                    if r.data() as usize != memory
                        || crate::texture::committed(memory as *const u8, 1)
                    {
                        c[8] += 1;
                        continue;
                    }
                    match let_go_one(at, r, COLD_IDLE_MS) {
                        Ok(host) => {
                            c[3] += 1;
                            c[4] += host.bytes;
                            to_retire.push(host);
                        }
                        Err(Why::SlotHeld) => c[5] += 1,
                        Err(Why::ListHeld) => c[6] += 1,
                        Err(Why::NotIdle) => c[7] += 1,
                        Err(_) => c[9] += 1,
                    }
                }
                drop(all);
                longest = longest.max(held.elapsed());
            }
            for host in to_retire {
                crate::host::retire(host);
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        c[10] = longest.as_micros() as u64;
        for (total, n) in COLD_RECLAIMED.iter().zip(c).take(10) {
            total.fetch_add(n, Relaxed);
        }
        COLD_RECLAIMED[10].fetch_max(c[10], Relaxed);
        let walks = COLD_RECLAIMED[0].load(Relaxed);
        if walks % 6 == 1 {
            let t = COLD_RECLAIMED.each_ref().map(|n| n.load(Relaxed));
            tracing::info!(
                "cold reclaim since the start (VICTORY_COLD_RECLAIM=1): {} walks, {} textures noted, {} found cold, {} let go ({} MB); \
                 kept: {} shown by a slot, {} held by a list, {} not idle, {} gone, mapped again or other memory by then, {} for \
                 another reason; the longest hold of the table's lock {:.1} ms; this walk {} cold, {} let go ({} MB) in {} ms",
                t[0],
                t[1],
                t[2],
                t[3],
                t[4] >> 20,
                t[5],
                t[6],
                t[7],
                t[8],
                t[9],
                t[10] as f64 / 1000.0,
                c[2],
                c[3],
                c[4] >> 20,
                began.elapsed().as_millis()
            );
        }
        RUNNING.store(false, Relaxed);
    };
    if std::thread::Builder::new()
        .name("cold reclaim".into())
        .spawn(walk)
        .is_err()
    {
        RUNNING.store(false, Relaxed);
    }
}

/// Why the sweep ([`let_go_idle`]) let a texture go or kept it, counted
/// per texture looked at ([`SWEEP_WHY`]). In the order the sweep asks: the
/// first reason that holds is the one counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Why {
    /// Textures of the table looked at (the sweep's part of it this time).
    Looked,
    /// Let go.
    LetGo,
    /// Never used since made.
    NeverUsed,
    /// Not a texture the title fills: the host renders to or writes it.
    HostFills,
    /// Used within the idle time (ten minutes while the card is under its
    /// line, `crate::host::vram_keep_below`).
    NotIdle,
    /// The host copied into it (`crate::texture::host_wrote`).
    HostWrote,
    /// No host copy: never made, or let go already.
    NoCopy,
    /// A list not yet reset holds its host copy.
    ListHeld,
    /// A descriptor slot views its host texture.
    SlotHeld,
    /// Left once the sweep had let go as many bytes as it was to (the card
    /// back down to its aim).
    Enough,
    /// Left when the sweep's time was up (`VICTORY_SWEEP_MS`).
    OutOfTime,
}

/// The number of [`Why`]s.
pub(crate) const WHY: usize = Why::OutOfTime as usize + 1;

/// Since the start: counts of [`Why`], by its number.
#[cfg(windows)]
pub(crate) static SWEEP_WHY: [std::sync::atomic::AtomicU64; WHY] = [const { std::sync::atomic::AtomicU64::new(0) }; WHY];

/// Since the start: bytes of host copies the sweep let go.
#[cfg(windows)]
pub(crate) static SWEEP_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The last sweep's rule: how long a texture had to be idle (ms), and the
/// most bytes it was to let go (`u64::MAX`: no limit).
#[cfg(windows)]
pub(crate) static SWEEP_RULE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The sweep's line: its counts of [`Why`] since the line before (`now`
/// the counts since the start, `before` at the line before), the bytes let
/// go in that while, and its last rule.
pub(crate) fn sweep_line(now: &[u64; WHY], before: &[u64; WHY], bytes: u64, idle_ms: u64, most: u64) -> String {
    let d = |w: Why| now[w as usize].saturating_sub(before[w as usize]);
    let limit = if most == u64::MAX { "no limit".to_string() } else { format!("at most {} MB", most >> 20) };
    format!(
        "texture sweep since the last line: {} textures looked at, {} let go ({} MB); kept: {} held by a list, {} held by a \
         descriptor slot, {} not idle, {} never used, {} the host renders to or writes, {} the host copied into, {} without a \
         host copy; left: {} once enough was let go (over the limit), {} when the time was up (VICTORY_SWEEP_MS); the last \
         rule: idle {:.1} s, {limit} let go",
        d(Why::Looked),
        d(Why::LetGo),
        bytes >> 20,
        d(Why::ListHeld),
        d(Why::SlotHeld),
        d(Why::NotIdle),
        d(Why::NeverUsed),
        d(Why::HostFills),
        d(Why::HostWrote),
        d(Why::NoCopy),
        d(Why::Enough),
        d(Why::OutOfTime),
        idle_ms as f64 / 1000.0,
    )
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
    }
    count
}

/// How many of `n` things to ask about when at most `most` are: every
/// `step`th, each answer standing for `step` (at least 1).
pub(crate) fn sample_step(n: usize, most: usize) -> usize {
    n.div_ceil(most.max(1)).max(1)
}

/// The cold-texture line (every 30 s, in every build; the memory line's
/// estimate, `census`, is in diagnostics builds only): of the host copies
/// of placed textures the title fills, those whose title memory is not
/// mapped any more (its first page: a texture's smallest levels lie there,
/// mapped first and unmapped last) and their bytes, and of them those a
/// descriptor slot still shows or a list holds, which the sweep
/// ([`let_go_idle`]) cannot let go. Run 'd1' estimated 2.86 GB of them, in
/// the texture blocks, while thousands of slots waited for room.
///
/// The textures are noted under the table's lock (no question to the
/// kernel there); the kernel is asked on a thread of its own, about 8,192
/// of them at most (every `step`th, each standing for `step`).
#[cfg(windows)]
pub(crate) fn cold_line() {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // Memory, bytes, shown by a slot, held by a list.
    let mut noted: Vec<(usize, u64, bool, bool)> = Vec::new();
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !r.host.placed.load(Relaxed) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let Some((host, _)) = made.as_ref() else {
                continue;
            };
            if !host.filled {
                continue;
            }
            noted.push((
                r.data() as usize,
                host.bytes,
                crate::host::references(&host.texture) > 1,
                std::sync::Arc::strong_count(host) > 1,
            ));
        }
    }
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        let began = std::time::Instant::now();
        let step = sample_step(noted.len(), 8192);
        let all_mb = noted.iter().map(|n| n.1).sum::<u64>() >> 20;
        // Cold: count, bytes; of them shown by a slot; held by a list.
        let mut c = [0u64; 6];
        for &(memory, bytes, slot, list) in noted.iter().step_by(step) {
            if crate::texture::committed(memory as *const u8, 1) {
                continue;
            }
            let (n, b) = (step as u64, bytes * step as u64);
            c[0] += n;
            c[1] += b;
            if slot {
                c[2] += n;
                c[3] += b;
            }
            if list {
                c[4] += n;
                c[5] += b;
            }
        }
        tracing::info!(
            "cold textures (estimate, every 30 s): of {} host copies of placed textures the title fills ({all_mb} MB), {} ({} MB) \
             lie over title memory that is not mapped any more (their first page; every {step} asked); of those {} ({} MB) are \
             still shown by a descriptor slot and {} ({} MB) held by a list; noting took {noted_us} us, the walk {} ms",
            noted.len(),
            c[0],
            c[1] >> 20,
            c[2],
            c[3] >> 20,
            c[4],
            c[5] >> 20,
            began.elapsed().as_millis()
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("cold textures".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            uploads: Default::default(),
            flags,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            uploads: Default::default(),
            flags,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    // (Of the whole resource: [`host_copy_shown`].)
    let host = host_copy_shown(this)?;
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a resource of ours (its function table is ours).
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_texture_as(desc, state, clear, false)
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    if fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Some(t);
    }
    // No block has a place for it and the card has no room for a new one
    // (`crate::pool::gate`), and it can wait: not made with memory of its
    // own either, which would be the card's memory all the same. (Nor, for
    // a copy a draw needs that may be made small, past the line
    // `crate::pool::small_if_new` keeps.)
    // (Nor one made into a free piece only, `crate::pool::in_free`.)
    // (Nor one `VICTORY_SMALL_HARD_STOP` holds: `crate::pool::paths`.)
    if crate::pool::waits()
        || crate::pool::own_past(footprint(desc).map_or(0, |f| f.size))
        || crate::pool::own_refused()
        || crate::pool::paths::own_held()
    {
        return None;
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else if let Some(t) = castable_texture(
        &d,
        crate::host::legal_for(d.flags, crate::host::texture_state(state)),
        clear_value.as_ref(),
    ) {
        texture = Some(t);
        Ok(())
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = &made {
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        texture = None;
    }
    if let Some(t) = &texture {
        // (By path: `crate::pool::paths`.)
        // SAFETY: plain queries of a texture of ours.
        let bytes = if reserved { 0 } else { unsafe { host.device.GetResourceAllocationInfo(0, &[t.GetDesc()]) }.SizeInBytes };
        crate::pool::paths::own_made(bytes, reserved);
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    texture
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// Whether resource `this` lies in memory the title mapped itself (made at
/// an address): the only resource memory that can be unmapped while the
/// resource lives. A committed resource's memory and a heap's are ours,
/// allocated and zeroed whole when they were made.
pub(crate) fn at_title_address(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            small: std::sync::atomic::AtomicU32::new(0),
            whole: std::sync::atomic::AtomicBool::new(false),
            free_grown: std::sync::atomic::AtomicU32::new(0),
            small_since: std::sync::atomic::AtomicU64::new(0),
            grow_fails: std::sync::atomic::AtomicU32::new(0),
            slot_evicted: std::sync::atomic::AtomicU64::new(0),
            slot_returned: std::sync::atomic::AtomicU64::new(0),
            slot_by_index: std::sync::atomic::AtomicBool::new(false),
            mip_seen: std::sync::atomic::AtomicU64::new(0),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            let address = resource.data() as u64;
            let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
            // Title allocations stay last (preferred over synthetic ones).
            let owners = targets.entry(address).or_default();
            if matches!(resource.backing, Backing::Address(_)) {
                owners.insert(0, at);
            } else {
                owners.push(at);
            }
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            {
                // (Out of the live index under the table's lock too,
                // `VICTORY_SWEEP_LIVE=1`: its sweep holds it.)
                let mut all = textures();
                all.remove(&address);
                live::gone(address);
            }
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                let me = std::ptr::from_ref::<Resource>(self) as usize;
                if let Some(owners) = targets.get_mut(&at) {
                    owners.retain(|&owner| owner != me);
                    if owners.is_empty() {
                        targets.remove(&at);
                    }
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds only
/// (another project).
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]). Diagnostics builds only.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// Addresses in [`PLACED_TEXTURES`] whose resource description matches
/// `desc` with the filler words (1 and 13) ignored, and how many keys
/// matched: whether a view with no address of its own can be tied to one
/// texture, and how tightly (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures_like(desc: &[u32; 14]) -> (usize, Vec<u64>) {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let mut keys = 0;
    let mut addresses: Vec<u64> = Vec::new();
    for ((address, other), _) in map.iter() {
        let mut blank = *other;
        blank[1] = 0;
        blank[13] = 0;
        if blank == key {
            keys += 1;
            if !addresses.contains(address) && addresses.len() < 8 {
                addresses.push(*address);
            }
        }
    }
    (keys, addresses)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Diagnostics builds only.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    // `VICTORY_SUPERSEDE=1`: the older placed textures at this address.
    if supersede::on() {
        supersede::mark(
            map.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(k, _)| k.1 != *desc).map(|(_, &r)| r),
        );
    }
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

/// The title resource the GPU writes at `address`, held while a descriptor
/// made from it lives. A synthetic stand-in is made only when the title has
/// created none: one must never displace a title object (writes would go
/// to a copy nothing else sees).
#[cfg(windows)]
pub(crate) fn writable_texture_at(address: u64, words: &[u32; 14]) -> Option<ResourceRef> {
    // SAFETY: 56 bytes in the title resource description's layout.
    let desc = unsafe { words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if address == 0 || !(2..=4).contains(&desc.dimension) || desc.flags & 4 == 0 {
        return None;
    }
    let find = || {
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        let target = *targets.get(&address)?.last()? as This;
        if !object::try_add_ref(target) {
            return Some(None);
        }
        let owner = ResourceRef(target as usize);
        drop(targets);
        let existing = resource(owner.as_ptr()).desc;
        let same_shape = ResourceDesc {
            alignment: desc.alignment,
            flags: desc.flags,
            ..existing
        } == desc;
        Some((same_shape && existing.flags & desc.flags == desc.flags).then_some(owner))
    };
    if let Some(owner) = find() {
        return owner;
    }
    let texture = texture_at(address, words)?;
    // Another title object may have arrived while making the synthetic one.
    find().unwrap_or_else(|| Some(ResourceRef::new(texture)))
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}

/// Holds a title resource while a descriptor made from it lives.
#[cfg(windows)]
pub(crate) struct ResourceRef(usize);

#[cfg(windows)]
impl ResourceRef {
    pub(crate) fn new(this: This) -> Self {
        object::add_ref(this);
        Self(this as usize)
    }

    /// A reference to `this` if it still has one of its own: `None` while
    /// it is being released ([`object::try_add_ref`]).
    pub(crate) fn alive(this: This) -> Option<Self> {
        object::try_add_ref(this).then_some(Self(this as usize))
    }

    pub(crate) fn as_ptr(&self) -> This {
        self.0 as This
    }
}

#[cfg(windows)]
impl Drop for ResourceRef {
    fn drop(&mut self) {
        resource_release(self.as_ptr());
    }
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

/// A `width` x `height` texture of one level the title fills (no flags):
/// its host copy waits for its first use, so no host GPU is needed. Let go
/// with [`test_release`].
#[cfg(test)]
pub(crate) fn test_texture(width: u64, height: u32, format: u32) -> This {
    let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 0, visible_nodes: 0 };
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(std::ptr::null(), &heap, 0, &desc, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut out);
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
pub(crate) fn test_release(this: This) {
    resource_release(this);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Of the noted textures, only those whose memory's first page is not
    /// mapped are cold; their order is kept.
    #[test]
    fn cold_textures_are_those_over_memory_not_mapped() {
        let noted = vec![(1, 0x1000), (2, 0x2000), (3, 0x3000), (4, 0x4000)];
        let mapped = |memory: usize| memory == 0x2000 || memory == 0x4000;
        assert_eq!(cold_of(noted, mapped), vec![(1, 0x1000), (3, 0x3000)]);
        assert!(cold_of(Vec::new(), |_| false).is_empty());
    }
    use crate::object::slot;

    #[test]
    fn the_sweep_line_counts_its_reasons_since_the_line_before() {
        let mut before = [0u64; WHY];
        let mut now = [0u64; WHY];
        before[Why::Looked as usize] = 100;
        now[Why::Looked as usize] = 16_484;
        now[Why::LetGo as usize] = 3;
        now[Why::ListHeld as usize] = 7;
        now[Why::SlotHeld as usize] = 900;
        now[Why::NotIdle as usize] = 15_000;
        now[Why::Enough as usize] = 11;
        let line = sweep_line(&now, &before, 5 << 20, 600_000, u64::MAX);
        assert!(line.contains("16384 textures looked at, 3 let go (5 MB)"), "{line}");
        assert!(line.contains("7 held by a list, 900 held by a descriptor slot, 15000 not idle"), "{line}");
        assert!(line.contains("11 once enough was let go"), "{line}");
        assert!(line.contains("idle 600.0 s, no limit"), "{line}");
        let line = sweep_line(&now, &now, 0, 1_500, 300 << 20);
        assert!(line.contains("0 textures looked at"), "{line}");
        assert!(line.contains("at most 300 MB let go"), "{line}");
    }

    #[test]
    fn a_sample_asks_about_no_more_than_it_may() {
        assert_eq!(sample_step(0, 8192), 1);
        assert_eq!(sample_step(8192, 8192), 1);
        assert_eq!(sample_step(8193, 8192), 2);
        assert_eq!(sample_step(50_000, 8192), 7);
        assert_eq!(sample_step(10, 0), 10);
        for n in [1usize, 100, 8193, 50_000, 1_000_000] {
            assert!(n.div_ceil(sample_step(n, 8192)) <= 8192);
        }
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    /// The terrain's page table (unordered access alone, 175 KiB with its
    /// levels) is made with its view; a target, a depth texture, a texture
    /// the title fills, a buffer and a big unordered-access texture wait
    /// for their first use, and a limit of 0 leaves all to wait.
    #[test]
    fn small_unordered_textures_are_made_with_their_views() {
        const MIB: u64 = 1 << 20;
        let with = |d: ResourceDesc, flags: u32| ResourceDesc { flags, ..d };
        let page_table = with(texture(256, 256, 57, 6), 0x4);
        assert!(made_with_view(&page_table, MIB));
        assert!(!made_with_view(&page_table, 0));
        // 256 x 256 x 2 bytes and a third: over 170 KiB, under 175.
        assert!(!made_with_view(&page_table, 170 << 10));
        assert!(made_with_view(&page_table, 175 << 10));
        // Named by the lists that bind them: target, depth, target with unordered access.
        for flags in [0x1, 0x2, 0x5] {
            assert!(
                !made_with_view(&with(texture(256, 256, 57, 6), flags), MIB),
                "flags {flags:#x}"
            );
        }
        // Filled by the title: the texture pass makes it.
        assert!(!made_with_view(&texture(256, 256, 57, 6), MIB));
        assert!(!made_with_view(&with(buffer(4096), 0x4), MIB));
        // A full-screen half-float texture (28.8 MiB at 2560x1440) waits.
        assert!(!made_with_view(&with(texture(2560, 1440, 10, 1), 0x4), MIB));
        // Block-compressed: by blocks (1024x1024 BC1 is 512 KiB).
        assert!(made_with_view(
            &with(texture(1024, 1024, 71, 1), 0x4),
            512 << 10
        ));
        assert!(!made_with_view(
            &with(texture(1024, 1024, 71, 1), 0x4),
            (512 << 10) - 1
        ));
    }

    /// The source a placed view aliases is held while the caller copies it:
    /// the title may let go of its own reference between the lookup and the
    /// copy, and the copy still needs it (upstream 74d6f240).
    #[cfg(windows)]
    #[test]
    fn an_alias_source_is_held_after_the_title_releases_it() {
        use std::sync::atomic::Ordering::Relaxed;

        let Some(_host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut source = null;
        let mut view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &source_desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut source,
            ),
            S_OK
        );
        assert_eq!(
            create_at_address(
                null,
                resource(source).data() as u64,
                &texture(4, 4, 67, 1),
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut view,
            ),
            S_OK
        );
        resource(view).host.placed.store(true, Relaxed);
        assert!(is_aliased(view), "the lookup alone finds it too");
        let held = alias_of(view).expect("an alias source");
        assert_eq!(held.as_ptr(), source);
        // The title lets go: the pin, not the title's reference, keeps the
        // source (and the copy about to be made from it) alive.
        resource_release(source);
        assert!(
            host_resource(held.as_ptr()).is_some(),
            "a held source is still copyable"
        );
        assert!(
            textures().contains(&(source as usize)),
            "the held source is not freed"
        );
        drop(held);
        assert!(
            !textures().contains(&(source as usize)),
            "the last reference frees it"
        );
        resource_release(view);
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    /// A texture made for want of room keeps the small levels only: a
    /// 2048x2048 BC7 chain (a byte a texel) within 256 KiB starts at a
    /// 256x256 level or smaller, never at level 0, and is one the host can
    /// have as level 0; a texture of one level is not cut. Upstream
    /// (another project).
    #[test]
    fn a_small_copy_keeps_only_the_small_levels() {
        const BC7: u32 = 98;
        let desc = texture(2048, 2048, BC7, 12);
        let base = small_base(&desc, 256 << 10);
        assert!((3..12).contains(&base), "base {base}");
        assert_eq!(base, base_level(&desc, base), "a level the host can begin at");
        let layout = &texture_layout(&desc).expect("a console layout").planes[0].layout;
        assert!(layout.bytes_from(read_from(layout, base)) <= 256 << 10);
        assert!(small_base(&desc, 64 << 10) >= base, "less room, smaller copy");
        assert_eq!(small_base(&texture(2048, 2048, BC7, 1), 256 << 10), 0);
        // Sides in whole blocks only at levels 0 and 1 (1080 / 4 = 270, 1000
        // / 4 = 250): not cut, rather than a copy from level 1 past the most.
        assert_eq!(small_base(&texture(1920, 1080, BC7, 11), 256 << 10), 0);
        assert_eq!(small_base(&texture(4096, 1000, BC7, 13), 256 << 10), 0);
        for desc in [texture(1920, 1080, BC7, 11), texture(4096, 1000, BC7, 13), texture(1024, 512, BC7, 11), desc] {
            let base = small_base(&desc, 256 << 10);
            let layout = &texture_layout(&desc).expect("a console layout").planes[0].layout;
            assert!(
                base == 0 || layout.bytes_from(read_from(layout, base)) <= 256 << 10,
                "{}x{} from level {base}",
                desc.width,
                desc.height
            );
        }
    }

    /// `VICTORY_MUST_SMALL`: a copy a draw needs now is made of its small
    /// levels only for a texture the title fills, read through a shader view,
    /// that cannot wait, that the host never wrote, and that has small levels
    /// fewer than its views show; anything else is made whole, as before.
    #[test]
    fn a_draw_s_need_makes_small_only_what_a_draw_reads() {
        const BC7: u32 = 98;
        let desc = texture(2048, 2048, BC7, 12);
        let small = small_base(&desc, 256 << 10);
        assert!(small > 0, "a 2048x2048 chain has small levels");
        let level = |desc: &ResourceDesc, shown: bool, waits: bool, written: bool, base: u32| {
            on_need_level(fills(desc), shown, waits, written, || small_base(desc, 256 << 10), base)
        };
        assert_eq!(level(&desc, true, false, false, 0), small);
        assert_eq!(level(&desc, true, false, false, small - 1), small);
        // Its views show the small levels alone already: whole.
        assert_eq!(level(&desc, true, false, false, small), 0);
        assert_eq!(level(&desc, true, false, false, 11), 0);
        // Not a draw's shader view (a copy's source or destination, an
        // unordered view, a barrier), one the queue makes (it can wait), one
        // the host wrote: whole.
        assert_eq!(level(&desc, false, false, false, 0), 0);
        assert_eq!(level(&desc, true, true, false, 0), 0);
        assert_eq!(level(&desc, true, false, true, 0), 0);
        // Render targets, depth and unordered access textures: whole.
        for flags in [1, 2, 4, 6] {
            assert_eq!(level(&ResourceDesc { flags, ..desc }, true, false, false, 0), 0, "flags {flags:#x}");
        }
        // No smaller level: one level, or none the host can begin at.
        assert_eq!(level(&texture(2048, 2048, BC7, 1), true, false, false, 0), 0);
        assert_eq!(level(&texture(1920, 1080, BC7, 11), true, false, false, 0), 0);
        // The small levels are not looked for when the rest says whole.
        assert_eq!(on_need_level(true, false, false, false, || unreachable!(), 0), 0);
        assert_eq!(on_need_level(false, true, false, false, || unreachable!(), 0), 0);
    }

    /// `VICTORY_MUST_SMALL`: the new memory a whole copy takes (a block, or
    /// its own) is held past the budget less the reserve when there is one,
    /// and past the texture room line without one, to the byte (the drive of
    /// 2026-11-30: 14,801 MB; 512 MB kept: 14,289 MB).
    #[test]
    fn a_draw_s_need_is_held_past_the_keep_line_or_the_room_line() {
        const MB: u64 = 1 << 20;
        let budget = 14_801 * MB;
        let line = budget / 100 * 94;
        let keep = 512 * MB;
        let block = 64 * MB;
        assert!(!past_need_line(budget, 14_225 * MB, block, keep, line));
        assert!(past_need_line(budget, 14_225 * MB + 1, block, keep, line));
        // Past the room line, under the budget less the reserve: whole.
        assert!(!past_need_line(budget, 14_000 * MB, block, keep, line));
        // Without a reserve, the room line.
        assert!(past_need_line(budget, 14_000 * MB, block, 0, line));
        assert!(!past_need_line(budget, line - block, block, 0, line));
        assert!(past_need_line(budget, line - block + 1, block, 0, line));
        // Memory of its own: its bytes.
        assert!(!past_need_line(budget, 14_189 * MB, 100 * MB, keep, line));
        assert!(past_need_line(budget, 14_190 * MB, 100 * MB, keep, line));
        // A reserve past a quarter of the budget keeps a quarter.
        assert!(!past_need_line(4096 * MB, 3008 * MB, block, 8192 * MB, 4000 * MB));
        assert!(past_need_line(4096 * MB, 3009 * MB, block, 8192 * MB, 4000 * MB));
        assert!(past_need_line(budget, u64::MAX, 1, keep, line));
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    /// Only a resource made at an address the title mapped can lose its
    /// memory while it lives (`crate::texture::staged` asks only of those).
    #[test]
    fn only_resources_at_a_title_address_may_lose_their_memory() {
        let null = std::ptr::null();
        let committed = test_buffer(256);
        assert!(!at_title_address(committed));
        let heap = heap(KIB_64);
        let mut placed = null;
        assert_eq!(create_placed(null, heap, 0, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
        assert!(!at_title_address(placed));
        let title = vec![0u8; KIB_64 as usize];
        let mut at = null;
        assert_eq!(
            create_at_address(null, title.as_ptr() as u64, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut at),
            S_OK
        );
        assert!(at_title_address(at));
        assert!(!at_title_address(null));
        for r in [committed, placed, at, heap] {
            slot::<Release>(r, 0x10)(r);
        }
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
    }

    /// An earlier title-memory upload must not suppress a later alias copy
    /// from a GPU-written probe atlas into the same sampled texture.
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn alias_after_title_upload_copies_the_gpu_atlas() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;

        let Some(host) = crate::host::host() else {
            return;
        };
        let null = std::ptr::null();
        let mut source = null;
        let mut view = null;
        let source_desc = ResourceDesc {
            flags: 4,
            ..texture(4, 4, 42, 1)
        };
        assert_eq!(
            create_committed(
                null, &PROPERTIES, 0, &source_desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut source,
            ),
            S_OK
        );
        assert_eq!(
            create_at_address(
                null, resource(source).data() as u64, &texture(4, 4, 67, 1), 0,
                null.cast(), &RESOURCE_IIDS[0], &mut view,
            ),
            S_OK
        );
        resource(view).host.placed.store(true, Relaxed);
        assert_eq!(alias_of(view).map(|held| held.as_ptr()), Some(source));
        assert!(is_aliased(view));
        let written = host_resource(source).unwrap();
        let sampled = host_resource(view).unwrap();
        let (upload, data) = host.upload_buffer(1024).unwrap();
        let seed = host.new_list().unwrap();
        let packed_light = 0x8c02_0100_u32;
        // SAFETY: four rows of four texels in the upload's 1024 mapped bytes.
        unsafe {
            for row in 0..4 {
                for x in 0..4 {
                    data.add(row * 256 + x * 4).cast::<u32>().write_unaligned(packed_light);
                }
            }
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(written),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: written.GetDesc().Format,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            crate::list::ensure_state(&seed, source, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
            seed.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        seed.close();
        host.execute(&[&seed]);

        let list = host.new_list().unwrap();
        crate::texture::upload(&list, view, sampled);
        assert!(crate::texture::alias(&list, view, source));
        crate::list::ensure_state(&list, view, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        let (readback, rows) = crate::capture::read_back(&host.device, &list.list, sampled).unwrap();
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the completed copy contains at least one 32-bit texel.
        let actual = unsafe {
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let texel = mapped.cast::<u8>().add(rows.Offset as usize).cast::<u32>().read_unaligned();
            readback.Unmap(0, None);
            texel
        };
        resource_release(view);
        resource_release(source);
        assert_eq!(actual, packed_light, "the sampled texture kept the CPU upload instead of the GPU atlas");
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            host.output_views(|views| {
                let colour = views.rtv(Some(&target), None);
                let depth_view = views.dsv(
                    host_depth,
                    Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                        Format: DXGI_FORMAT(45),
                        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                        ..Default::default()
                    }),
                );
                l.ClearRenderTargetView(colour, &[0.0; 4], None);
                l.SetGraphicsRootSignature(&signature);
                l.SetPipelineState(&pipeline);
                l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            });
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    /// A block of textures is made only while the card's whole use, with
    /// the block and what is still to come, stays within the line; and
    /// while none can be made the free part of the blocks is what the queue
    /// and the sweep go by.
    #[test]
    fn a_block_of_textures_wants_room_for_itself_and_for_what_is_to_come() {
        const MB: u64 = 1 << 20;
        // 8,909 MB in use, a line of 9,286, nothing kept: a block fits.
        assert!(block_fits(8909 * MB, 0, 9286 * MB));
        // With 1,141 MB of render targets still to come it does not.
        assert!(!block_fits(8909 * MB, 1141 * MB, 9286 * MB));
        // To the byte.
        assert!(block_fits(1000 * MB, 100 * MB, 1164 * MB));
        assert!(!block_fits(1000 * MB, 100 * MB, 1164 * MB - 1));
        // No block can be made: room while more than a block's worth is
        // free in the blocks there are, whatever the card's use says.
        let line = 9520 * MB;
        assert!(blocks_full(line, 65 * MB) < line);
        assert!(blocks_full(line, 64 * MB) >= line);
        assert!(blocks_full(line, 0) >= line);
        // And the sweep (2 % under the line: none go; from there idle ones
        // go until 5 % under it) keeps 2 to 5 % of the budget and a block
        // free in them.
        let budget = 10288 * MB;
        let step = budget / 100;
        let none_go = |free: u64| crate::host::vram_keep_below(budget, blocks_full(line, free), line).1 == u64::MAX;
        assert!(none_go(64 * MB + 2 * step + MB));
        assert!(!none_go(64 * MB + 2 * step));
        assert_eq!(crate::host::vram_keep_below(budget, blocks_full(line, 64 * MB + 2 * step), line).1, 3 * step);
        assert_eq!(crate::host::vram_keep_below(budget, blocks_full(line, 0), line).1, 64 * MB + 5 * step);
    }

    /// The same numbers on this user's card: a 14.7 GB budget, the line at
    /// 90 % of it.
    #[test]
    fn the_block_gate_on_a_card_of_fifteen_gigabytes() {
        const MB: u64 = 1 << 20;
        let budget = 14_700 * MB;
        let line = budget / 100 * 90;
        // 13,300 MB in use is past the line with or without a block.
        assert!(!block_fits(13_300 * MB, 0, line));
        // 12,000 MB with 1,000 MB of targets to come: 13,064 fits 13,230.
        assert!(block_fits(12_000 * MB, 1_000 * MB, line));
        assert!(!block_fits(12_000 * MB, 1_200 * MB, line));
        // Waiting textures go on while more than 64 MB is free in blocks.
        assert!(blocks_full(line, 200 * MB) < line);
        assert!(blocks_full(line, 64 * MB) >= line);
    }

    /// Title memory by address goes to the card only while the render
    /// targets still to come have room beside it.
    #[test]
    fn title_memory_by_address_leaves_room_for_the_targets_to_come() {
        const MB: u64 = 1 << 20;
        let budget = 10290 * MB;
        // Under 97 hundredths of the budget (9,981 MB) with nothing to come.
        assert!(by_address_fits(budget, 9900 * MB, 64 * MB, 0));
        assert!(!by_address_fits(budget, 9920 * MB, 64 * MB, 0));
        // With 1,141 MB of targets to come: up to 8,775 MB.
        assert!(by_address_fits(budget, 8700 * MB, 64 * MB, 1141 * MB));
        assert!(!by_address_fits(budget, 8800 * MB, 64 * MB, 1141 * MB));
    }

    /// `VICTORY_SMALL_IN_FREE`: under the 97 % as before; past it made small
    /// only with the switch, in a pass that may leave the slot to wait, and
    /// a free piece found; the look asked only past the 97 % with both.
    #[test]
    fn past_the_97_percent_a_small_copy_goes_only_into_a_free_piece() {
        let asked = std::cell::Cell::new(0);
        let look = |fits: bool| {
            let asked = &asked;
            move || {
                asked.set(asked.get() + 1);
                fits
            }
        };
        // Under the 97 %: as before, whatever the switch or the look.
        assert_eq!(small_way(true, false, true, look(false)), SmallWay::Room);
        assert_eq!(small_way(true, true, true, look(false)), SmallWay::Room);
        assert_eq!(small_way(true, true, false, look(true)), SmallWay::Room);
        assert_eq!(asked.get(), 0);
        // Past it, the switch off: refused, as before, with no look.
        assert_eq!(small_way(false, false, true, look(true)), SmallWay::Refused);
        // Nor in a pass that cannot leave its slot to wait (a bake, its
        // sources): there the copy would be made with a block if it must.
        assert_eq!(small_way(false, true, false, look(true)), SmallWay::Refused);
        assert_eq!(asked.get(), 0);
        // On: into a free piece if one has a place, else refused.
        assert_eq!(small_way(false, true, true, look(true)), SmallWay::InFree);
        assert_eq!(small_way(false, true, true, look(false)), SmallWay::Refused);
        assert_eq!(asked.get(), 2);
    }

    /// `VICTORY_SMALL_IN_FREE_FLOOR_MB`: 128 MB unset or unreadable, at most
    /// 8,192, 0 none. Growth past the room takes what lies above the floor
    /// (512 MiB without the switch, as before), at most a pass's part; a
    /// whole copy only while the floor stays free with what grew before it.
    #[test]
    fn growth_into_free_pieces_leaves_the_floor_free() {
        const MB: u64 = 1 << 20;
        assert_eq!(in_free_floor_of(None), 128 * MB);
        assert_eq!(in_free_floor_of(Some("many")), 128 * MB);
        assert_eq!(in_free_floor_of(Some(" 256 ")), 256 * MB);
        assert_eq!(in_free_floor_of(Some("0")), 0);
        assert_eq!(in_free_floor_of(Some("100000")), 8192 * MB);
        // The drive of 2026-11-30: 213 MB free in the blocks. Without the
        // switch (512 MiB kept) nothing grew; with the floor, 85 MB may.
        assert_eq!(grow_most(213 * MB, 512 * MB, 64 * MB), None);
        assert_eq!(grow_most(213 * MB, 128 * MB, 64 * MB), Some(64 * MB));
        assert_eq!(grow_most(160 * MB, 128 * MB, 64 * MB), Some(32 * MB));
        assert_eq!(grow_most(128 * MB, 128 * MB, 64 * MB), None);
        assert_eq!(grow_most(100 * MB, 128 * MB, 64 * MB), None);
        assert_eq!(grow_most(600 * MB, 512 * MB, 64 * MB), Some(64 * MB));
        // Copies of 22 MB (a 4096² BC7 with its levels) into 213 MB with a
        // floor of 128: three fit, the fourth would cut into the floor.
        let free = 213 * MB;
        let floor = 128 * MB;
        assert!(grow_keeps_floor(free, 0, 22 * MB, floor));
        assert!(grow_keeps_floor(free, 44 * MB, 22 * MB, floor));
        assert!(grow_keeps_floor(free, 63 * MB, 22 * MB, floor));
        assert!(!grow_keeps_floor(free, 66 * MB, 22 * MB, floor));
        // To the byte; and nothing past free bytes, however counted.
        assert!(grow_keeps_floor(100, 10, 40, 50));
        assert!(!grow_keeps_floor(100, 10, 41, 50));
        assert!(!grow_keeps_floor(100, 0, 0, 101));
        assert!(!grow_keeps_floor(u64::MAX, u64::MAX, 1, 0));
        // A 22 MB copy that failed: no look for one as long or longer, a
        // few hundred KiB still looked at; none after 64 failed looks.
        assert!(grow_looks(0, 22 * MB, u64::MAX));
        assert!(!grow_looks(1, 22 * MB, 22 * MB));
        assert!(!grow_looks(1, 44 * MB, 22 * MB));
        assert!(grow_looks(1, 300 << 10, 22 * MB));
        assert!(grow_looks(63, 300 << 10, 22 * MB));
        assert!(!grow_looks(64, 300 << 10, 22 * MB));
        assert!(grow_looks(0, 0, u64::MAX));
    }

    /// `VICTORY_TEXTURE_KEEP_FREE_MB`: off unset, at 0 or unreadable; in MB,
    /// at most 8,192.
    #[test]
    fn the_reserve_is_off_unless_asked_for() {
        const MB: u64 = 1 << 20;
        assert_eq!(keep_free_of(None), 0);
        assert_eq!(keep_free_of(Some("0")), 0);
        assert_eq!(keep_free_of(Some("many")), 0);
        assert_eq!(keep_free_of(Some(" 512 ")), 512 * MB);
        assert_eq!(keep_free_of(Some("100000")), 8192 * MB);
    }

    /// The reserve lowers a line only where the budget less it lies under
    /// the line, and changes nothing at 0 (the drive of 2026-11-30: 94 % of
    /// 14,801 MB is 13,912, under 14,801 less 512).
    #[test]
    fn the_reserve_lowers_a_line_only_past_it() {
        const MB: u64 = 1 << 20;
        let budget = 14_801 * MB;
        let line = budget / 100 * 94;
        assert_eq!(under_keep(line, budget, 0), line);
        assert_eq!(under_keep(line, budget, 512 * MB), line);
        // 768 MB: 14,033, still over 94 %'s 13,912; the line as it was.
        assert_eq!(under_keep(line, budget, 768 * MB), line);
        assert_eq!(under_keep(line, budget, 2048 * MB), 12_753 * MB);
        // Card copies' 97 %: 14,356 MB, past 14,801 less 512.
        assert_eq!(under_keep(budget / 100 * 97, budget, 512 * MB), 14_289 * MB);
        // A reserve past a quarter of the budget keeps a quarter.
        assert_eq!(under_keep(line, 4096 * MB, 8192 * MB), 3072 * MB);
        assert_eq!(keep_line(7092 * MB, 8192 * MB), 5319 * MB);
    }

    /// The queue's test weighs the card's use less the free part of the
    /// blocks against the budget less the reserve; new memory (a block, a
    /// buffer) its whole use with the new bytes, to the byte.
    #[test]
    fn the_reserve_holds_new_textures_and_new_memory() {
        const MB: u64 = 1 << 20;
        let budget = 14_801 * MB;
        let keep = 512 * MB;
        assert!(keep_room_for(budget, 14_288 * MB, keep));
        assert!(!keep_room_for(budget, 14_289 * MB, keep));
        assert!(keep_room_for(budget, u64::MAX, 0));
        assert!(keep_fits_for(budget, 14_225 * MB, POOL_BLOCK, keep));
        assert!(!keep_fits_for(budget, 14_225 * MB + 1, POOL_BLOCK, keep));
        assert!(keep_fits_for(budget, u64::MAX, POOL_BLOCK, 0));
        assert!(!keep_fits_for(budget, u64::MAX, 1, keep));
        assert!(keep_fits_for(256 * MB, 192 * MB, 0, keep));
        assert!(!keep_fits_for(256 * MB, 192 * MB, 1, keep));
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }

    // Slot eviction's tests with a card (`crate::slot_evict`): upstream another project
    // and (another project), GPL-3.0-or-later.

    /// A job that takes any copy at once.
    #[cfg(windows)]
    fn evict_job() -> crate::slot_evict::Job {
        crate::slot_evict::Job {
            need: 1,
            idle_ms: 0,
            frames: 0,
            frame: 0,
            cutoff: 0,
            protect_ms: 0,
            over: false,
        }
    }

    /// A slot another thread is making keeps its texture: the copy stays
    /// (upstream 8c82f6e4).
    #[cfg(windows)]
    #[test]
    fn slot_eviction_keeps_a_texture_when_a_descriptor_is_busy() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut image = null;
        let desc = texture(4, 4, 28, 1);
        let iid = &RESOURCE_IIDS[0];
        let made = create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), iid, &mut image);
        assert_eq!(made, S_OK);
        let raw = {
            let (host, _) = hosted(image, true).expect("test host texture");
            host.texture.as_raw() as usize
        };
        let r = resource(image);
        r.host.used.store(crate::host::moment().max(1), Relaxed);
        let result = crate::descriptor::with_texture_eviction_heap(|heap, host| {
            let _busy = host.lock_made_for_test(0);
            let heap_id = host.id();
            let slot =
                crate::descriptor::EvictionSlot { heap, heap_id, index: 0, key: 0, by_index: false };
            let victim = crate::slot_evict::Victim { at: image as usize, raw, slots: vec![slot] };
            crate::slot_evict::apply(vec![victim], &evict_job(), false)
        });
        let still_made = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            .is_some_and(|(host, _)| host.texture.as_raw() as usize == raw);
        assert_eq!(resource_release(image), 0);
        if let Some(result) = result {
            assert_eq!(result, (0, 0), "a busy descriptor must keep the host texture");
        }
        assert!(still_made);
    }

    /// A slot the title wrote with another texture's view since the plan
    /// keeps that view, and the planned texture its copy: the slot's key no
    /// longer matches (upstream 846517fd).
    #[cfg(windows)]
    #[test]
    fn a_rewritten_texture_descriptor_survives_a_stale_eviction() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let make = || {
            let desc = texture(8, 8, 28, 2);
            let mut title = null;
            let iid = &RESOURCE_IIDS[0];
            let made =
                create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), iid, &mut title);
            assert_eq!(made, S_OK);
            let raw = hosted(title, true).expect("a host texture").0.texture.as_raw() as usize;
            (title, raw)
        };
        let ((original, raw), (replacement, replacement_raw)) = (make(), make());
        let result = crate::descriptor::with_texture_eviction_heap(|heap, host| {
            let handle = crate::descriptor::heap(heap as This).start;
            crate::descriptor::create_srv(null, original, null.cast(), handle);
            host.mirror(0, handle, true);
            let found = host.slots_showing(&std::collections::HashSet::from([raw]), 0, 0);
            if found.len() != 1 {
                eprintln!("the slot was not made at once here: nothing to test");
                return None;
            }
            let (index, _, key, ..) = found[0];
            let heap_id = host.id();
            let slot = crate::descriptor::EvictionSlot { heap, heap_id, index, key, by_index: false };
            let at = original as usize;
            let victim = crate::slot_evict::Victim { at, raw, slots: vec![slot] };
            crate::descriptor::create_srv(null, replacement, null.cast(), handle);
            host.mirror(0, handle, true);
            resource(original).host.used.store(crate::host::moment().max(1), Relaxed);
            let result = crate::slot_evict::apply(vec![victim], &evict_job(), false);
            let set = std::collections::HashSet::from([replacement_raw]);
            let shows = host.slots_showing(&set, 0, 0);
            Some((result, shows.len(), host.texture_slot_made_from(0, handle)))
        });
        let kept = resource(original).host.made.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        assert_eq!(resource_release(replacement), 0);
        assert_eq!(resource_release(original), 0);
        if let Some(Some((result, shows, made_from))) = result {
            assert_eq!(result, (0, 0), "nothing let go");
            assert_eq!(shows, 1, "the slot shows the replacement");
            assert!(made_from, "and is made from the title's new record");
            assert!(kept, "the planned texture keeps its copy");
        }
    }

    /// An idle texture that only a slot a draw read through a table shows is
    /// let go with it: the slot shows it no more, a small copy keeps its mark
    /// and its place in [`SMALL`] (made again small, grown once there is
    /// room), and the next use makes the copy again, counted as made again
    /// after an eviction.
    #[cfg(windows)]
    #[test]
    fn an_idle_texture_a_table_showed_is_let_go_with_its_slot() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::core::Interface;
        if crate::host::host().is_none() {
            return;
        }
        let null = std::ptr::null();
        let mut image = null;
        let iid = &RESOURCE_IIDS[0];
        let desc = texture(8, 8, 28, 2);
        let made = create_committed(null, &PROPERTIES, 0, &desc, 0, null.cast(), iid, &mut image);
        assert_eq!(made, S_OK);
        let raw = hosted(image, true).expect("a host texture").0.texture.as_raw() as usize;
        let r = resource(image);
        r.host.small.store(1, Relaxed);
        SMALL.lock().unwrap_or_else(|e| e.into_inner()).push(image as usize);
        let back = crate::slot_evict::COUNTS[3].load(Relaxed);
        let result = crate::descriptor::with_texture_eviction_heap(|heap, host| {
            let handle = crate::descriptor::heap(heap as This).start;
            crate::descriptor::create_srv(null, image, null.cast(), handle);
            host.mirror(0, handle, true);
            host.texture_slot_tabled(0, true);
            let frame = crate::frame::current();
            let raws = std::collections::HashMap::from([(raw, image as usize)]);
            let (mut slots, _) = crate::descriptor::evictable_slots(&raws, frame, frame);
            let slots = slots.remove(&(image as usize))?;
            let victim = crate::slot_evict::Victim { at: image as usize, raw, slots };
            r.host.used.store(crate::host::moment().max(1), Relaxed);
            let result = crate::slot_evict::apply(vec![victim], &evict_job(), false);
            let shows = host.slots_showing(&std::collections::HashSet::from([raw]), 0, 0).len();
            Some((result, shows))
        });
        let gone = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let listed = SMALL.lock().unwrap_or_else(|e| e.into_inner()).contains(&(image as usize));
        let small = (r.host.small.load(Relaxed), listed);
        let again = hosted(image, true).is_some();
        let counted = crate::slot_evict::COUNTS[3].load(Relaxed) > back;
        let protected = r.host.slot_returned.load(Relaxed) != 0;
        SMALL.lock().unwrap_or_else(|e| e.into_inner()).retain(|&s| s != image as usize);
        assert_eq!(resource_release(image), 0);
        let Some(Some(((n, bytes), shows))) = result else {
            eprintln!("the slot was not made at once here: nothing to test");
            return;
        };
        assert_eq!(n, 1, "let go");
        assert!(bytes > 0);
        assert_eq!(shows, 0, "the slot shows it no more");
        assert!(gone, "its host copy is gone");
        assert_eq!(small, (1, true), "still marked small, still to grow");
        assert!(again && counted && protected, "made again, counted and protected a while");
    }

    /// A texture the host writes as R32_UINT, made castable, is read through
    /// a view of R9G9B9E5 as those packed texels: what the placed view over it
    /// shows (`cast_source`), with no copy, under the legacy barriers the
    /// host uses for every texture.
    #[cfg(windows)]
    #[test]
    fn a_castable_texture_is_read_as_r9g9b9e5() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        if !cast_on() {
            eprintln!("no relaxed format casting on this device: nothing to test");
            return;
        }
        const W: u32 = 16;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::from(W),
            height: W,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: CAST_WRITTEN,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 4,
        };
        let texture = castable_texture(&desc, 0, None).expect("a castable texture");
        // A null view (the title makes them) is no placed view over anything.
        assert!(cast_source(std::ptr::null()).is_none());
        shown_uncast(std::ptr::null());
        // (Made not resident, as every host texture: `host_texture_as` makes it so.)
        crate::host::resident(&host.device, &texture).and_then(|()| crate::host::mapped(&host.device)).unwrap();
        assert!(castable(&texture));
        // Packed texels: 9-bit mantissas, a shared exponent.
        let packed: Vec<u32> =
            (0..W * W).map(|i| (i * 7 % 512) | (i * 13 % 512) << 9 | (i * 29 % 512) << 18 | (12 + i % 8) << 27).collect();
        let decode = |p: u32| {
            let scale = 2f32.powi((p >> 27) as i32 - 15 - 9);
            [p & 511, p >> 9 & 511, p >> 18 & 511].map(|m| m as f32 * scale)
        };
        const PITCH: u32 = 256;
        let (upload, data) = host.upload_buffer(u64::from(PITCH * W)).unwrap();
        for (i, &p) in packed.iter().enumerate() {
            let (x, y) = (i as u32 % W, i as u32 / W);
            // SAFETY: inside the mapping.
            unsafe { data.cast::<u32>().add((y * PITCH / 4 + x) as usize).write(p) };
        }
        let (out, out_data) = host.shared_buffer(u64::from(W * W * 16)).unwrap();
        const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<float4> t : register(t0);
RWByteAddressBuffer o : register(u0);
[RootSignature(RS)]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store4((id.y * 16 + id.x) * 16, asuint(t.Load(int3(id.xy, 0))));
}
"#;
        let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        // SAFETY: the source and names live through the call.
        unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                windows::core::s!("cast"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        }
        .unwrap();
        let code = code.unwrap();
        // SAFETY: the blob's bytes; live objects; an open list throughout.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                    ..Default::default()
                })
                .unwrap();
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            host.device.CreateShaderResourceView(
                &texture,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT(CAST_READ as i32),
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                }),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let list = host.new_list().unwrap();
            let l = &list.list;
            l.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT(CAST_WRITTEN as i32),
                            Width: W,
                            Height: W,
                            Depth: 1,
                            RowPitch: PITCH,
                        },
                    },
                },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            // As a draw's view reads it, after shaders wrote it as R32_UINT.
            l.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            l.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
            l.SetDescriptorHeaps(&[Some(heap.clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pso);
            l.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            l.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
            l.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
            list.close();
            host.execute(&[&list]);
        }
        assert_eq!(host.log_messages(), None);
        // SAFETY: the mapping, which the dispatch wrote and has run.
        let got = unsafe { std::slice::from_raw_parts(out_data.cast::<[f32; 4]>(), (W * W) as usize) };
        for (i, &p) in packed.iter().enumerate() {
            assert_eq!(got[i][..3], decode(p), "texel {i} of packed {p:#x}");
        }
    }

    /// A texture the host writes as R32_UINT, made castable, is read through
    /// a view of R9G9B9E5 as those packed texels: what the placed view over it
    /// shows (`cast_source`), with no copy, under the legacy barriers the
    /// host uses for every texture.
    #[cfg(windows)]
    #[test]
    fn a_castable_texture_is_still_read_as_r32_uint() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        if !cast_on() {
            eprintln!("no relaxed format casting on this device: nothing to test");
            return;
        }
        const W: u32 = 16;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::from(W),
            height: W,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: CAST_WRITTEN,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 4,
        };
        let texture = castable_texture(&desc, 0, None).expect("a castable texture");
        // (Made not resident, as every host texture: `host_texture_as` makes it so.)
        crate::host::resident(&host.device, &texture).and_then(|()| crate::host::mapped(&host.device)).unwrap();
        assert!(castable(&texture));
        // Packed texels: 9-bit mantissas, a shared exponent.
        let packed: Vec<u32> =
            (0..W * W).map(|i| (i * 7 % 512) | (i * 13 % 512) << 9 | (i * 29 % 512) << 18 | (12 + i % 8) << 27).collect();
        let decode = |p: u32| {
            let scale = 2f32.powi((p >> 27) as i32 - 15 - 9);
            [p & 511, p >> 9 & 511, p >> 18 & 511].map(|m| m as f32 * scale)
        };
        const PITCH: u32 = 256;
        let (upload, data) = host.upload_buffer(u64::from(PITCH * W)).unwrap();
        for (i, &p) in packed.iter().enumerate() {
            let (x, y) = (i as u32 % W, i as u32 / W);
            // SAFETY: inside the mapping.
            unsafe { data.cast::<u32>().add((y * PITCH / 4 + x) as usize).write(p) };
        }
        let (out, out_data) = host.shared_buffer(u64::from(W * W * 16)).unwrap();
        const SOURCE: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<uint4> t : register(t0);
RWByteAddressBuffer o : register(u0);
[RootSignature(RS)]
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store4((id.y * 16 + id.x) * 16, t.Load(int3(id.xy, 0)));
}
"#;
        let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        // SAFETY: the source and names live through the call.
        unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                windows::core::s!("cast"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        }
        .unwrap();
        let code = code.unwrap();
        // SAFETY: the blob's bytes; live objects; an open list throughout.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                    ..Default::default()
                })
                .unwrap();
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            host.device.CreateShaderResourceView(
                &texture,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT(CAST_WRITTEN as i32),
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                }),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let list = host.new_list().unwrap();
            let l = &list.list;
            l.ResourceBarrier(&[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT(CAST_WRITTEN as i32),
                            Width: W,
                            Height: W,
                            Depth: 1,
                            RowPitch: PITCH,
                        },
                    },
                },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            // As a draw's view reads it, after shaders wrote it as R32_UINT.
            l.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            l.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
            l.SetDescriptorHeaps(&[Some(heap.clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pso);
            l.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            l.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
            l.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
            list.close();
            host.execute(&[&list]);
        }
        assert_eq!(host.log_messages(), None);
        // SAFETY: the mapping, which the dispatch wrote and has run.
        let got = unsafe { std::slice::from_raw_parts(out_data.cast::<[f32; 4]>(), (W * W) as usize) };
        for (i, &p) in packed.iter().enumerate() {
            assert_eq!(got[i][0].to_bits(), p, "texel {i}");
        }
    }
}
