//! `VICTORY_MIP_CENSUS=1` (with `VICTORY_SWEEP_LIVE=1`; off by default, log
//! only): how much of the host copies' bytes lie in levels no view asked for
//! lately. The probe sample put 54 % and 60 % of host bytes in levels the
//! view of the moment does not show (an estimate of 1-2.5 GB, low
//! confidence); this counts where they are before anything is made to
//! allocate fewer levels.
//!
//! What is asked: every texture notes the lowest first level a view of it
//! asked in the window under way ([`Hosted::mip_seen`](super::Hosted)):
//! where a placed texture's shader view is made
//! (`crate::descriptor::host::placed_texture`, the view's own first level
//! for every view dimension), and where a shader view of a texture object
//! is made or read by a draw. The
//! window turns every five seconds; a texture's "need" is the lowest of the
//! window under way and the one before (5-10 s). The window is an epoch
//! packed with the two levels in one word and turned when the texture is
//! next noted or read, so turning it walks nothing.
//!
//! What is held: every ten seconds a thread of ours walks the live index
//! (`super::live`) [`CHUNK`] at a time with the clock sweep's lock
//! discipline (the table's lock around each chunk, the index's only to copy
//! it, each copy's lock only tried) and puts each copy in one bucket:
//! shrinkable placed copies (`super::base_level` of the need lies past the
//! copy's first level), placed copies already at their need, placed kinds
//! `base_level` keeps whole (by why), texture objects (title-filled or the
//! host's), copies whose views show level 0, and copies no view asked for
//! in the window. The bytes above the need are what the host would give a
//! copy from its own first level less one from the need's
//! (`GetResourceAllocationInfo`, remembered by description and levels).
//! One line every ten seconds; nothing else changes.

use super::{BUFFER, Resource, ResourceDesc, base_level, fills, read_from, texture_layout};
use crate::object::This;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::AtomicU32;
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;

/// `VICTORY_MIP_CENSUS=1`, with `VICTORY_SWEEP_LIVE=1` only (the walk is of
/// the live index). On, its thread is started.
#[inline]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("VICTORY_MIP_CENSUS");
        let on = asked && super::live::on();
        if on {
            tracing::info!(
                "VICTORY_MIP_CENSUS=1: textures note the first level their views ask; every {} s the live copies are \
                 counted by the levels above that need (log only)",
                WALK_EVERY * TURN_MS / 1000
            );
            start();
        } else if asked {
            tracing::warn!("VICTORY_MIP_CENSUS=1 is off without VICTORY_SWEEP_LIVE=1");
        }
        on
    })
}

/// A window's length (ms): a texture's need is of the window under way and
/// the one before.
const TURN_MS: u64 = 5000;

/// The walk comes every this many windows.
const WALK_EVERY: u64 = 2;

/// Entries of the live index taken at a time, under the table's lock (as
/// the clock sweep's).
const CHUNK: usize = 256;

/// The window under way (from 1: 0 in a texture's word is "never noted").
static EPOCH: AtomicU32 = AtomicU32::new(1);

/// No level noted in a window.
const NONE: u64 = 0xffff;

fn pack(epoch: u32, last: u64, now: u64) -> u64 {
    u64::from(epoch) << 32 | (last & NONE) << 16 | (now & NONE)
}

fn unpack(seen: u64) -> (u32, u64, u64) {
    ((seen >> 32) as u32, (seen >> 16) & NONE, seen & NONE)
}

/// The word `seen` once level `first` is noted in window `epoch`, or `None`
/// if it says that already (nothing to write).
fn noted(seen: u64, epoch: u32, first: u32) -> Option<u64> {
    let first = u64::from(first).min(NONE - 1);
    let (was, last, now) = unpack(seen);
    if was == epoch {
        return (first < now).then(|| pack(epoch, last, first));
    }
    // The window turned once since: what it saw is the one before now.
    if was != 0 && was.wrapping_add(1) == epoch {
        return Some(pack(epoch, now, first));
    }
    Some(pack(epoch, NONE, first))
}

/// The lowest first level asked in window `epoch` and the one before, by
/// `seen`; `None` if no view asked in them.
fn recent(seen: u64, epoch: u32) -> Option<u32> {
    let (was, last, now) = unpack(seen);
    let low = if was == 0 {
        NONE
    } else if was == epoch {
        last.min(now)
    } else if was.wrapping_add(1) == epoch {
        now
    } else {
        NONE
    };
    (low != NONE).then_some(low as u32)
}

/// Notes that a view of texture `this` asks from level `first` on.
#[inline]
pub(crate) fn note(this: This, first: u32) {
    if !on() || this.is_null() {
        return;
    }
    let r = super::resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    let seen = &r.host.mip_seen;
    let epoch = EPOCH.load(Relaxed);
    let mut was = seen.load(Relaxed);
    while let Some(now) = noted(was, epoch, first) {
        match seen.compare_exchange_weak(was, now, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(other) => was = other,
        }
    }
}

/// The first level a shader view (`words`: format, dimension, mapping, a
/// pad, then the first level for every texture dimension; `None`: the whole
/// texture) shows.
fn first_of_view(words: Option<&[u32; 10]>) -> u32 {
    match words {
        // 1D, 1D array, 2D, 2D array, 3D, cube, cube array (not buffers,
        // multisampled or ray structures).
        Some(w) if matches!(w[1], 2..=5 | 8..=10) => w[4].min(15),
        _ => 0,
    }
}

/// Notes a shader view of texture `this` described by `words`.
#[inline]
pub(crate) fn view(this: This, words: Option<&[u32; 10]>) {
    if on() {
        note(this, first_of_view(words));
    }
}

/// Starts the thread that turns the windows and walks.
fn start() {
    let run = || {
        let mut turns = 0u64;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(TURN_MS));
            turns += 1;
            // At the end of a window: its need and the one before's.
            if turns.is_multiple_of(WALK_EVERY) {
                let epoch = EPOCH.load(Relaxed);
                let census = walk(epoch);
                tracing::info!("{}", census.line());
            }
            EPOCH.fetch_add(1, Relaxed);
        }
    };
    if std::thread::Builder::new().name("victory-mip-census".into()).spawn(run).is_err() {
        tracing::warn!("VICTORY_MIP_CENSUS=1: its thread could not be started");
    }
}

/// What the walk read of one copy, under the locks.
#[derive(Clone, Copy)]
struct Seen {
    placed: bool,
    desc: ResourceDesc,
    /// The title's level the copy's level 0 is.
    base: u32,
    bytes: u64,
    tiled: bool,
    /// The copy's own description (read only where a need above 0 can save).
    host: Option<D3D12_RESOURCE_DESC>,
    need: Option<u32>,
    /// `Hosted::wanted` was 0 when the copy was made.
    wanted_0: bool,
}

/// Why `super::base_level` keeps a copy whole for a need above 0 (its
/// tests, in its order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Whole {
    HostWrites,
    Not2D,
    Array,
    OneLevel,
    Multisampled,
    Planes,
    Xor,
    /// Read from level 0: the need inside the mip tail, or larger levels
    /// between the smaller ones (`super::read_from`).
    Tail,
    /// No level up to the need with sides in whole blocks.
    Blocks,
}

const WHOLE: usize = 9;

const WHOLE_NAMES: [&str; WHOLE] = [
    "the host's",
    "not 2D",
    "array",
    "one level",
    "multisampled",
    "planes",
    "xor",
    "tail or larger between",
    "blocks",
];

/// Why `base_level(desc, first)` is 0 for `first` above 0.
fn whole_why(desc: &ResourceDesc, first: u32) -> Whole {
    const TEXTURE_2D: u32 = 3;
    if !fills(desc) {
        return Whole::HostWrites;
    }
    if desc.dimension != TEXTURE_2D {
        return Whole::Not2D;
    }
    if desc.depth_or_array_size != 1 {
        return Whole::Array;
    }
    if desc.mip_levels <= 1 {
        return Whole::OneLevel;
    }
    if desc.sample_count > 1 {
        return Whole::Multisampled;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return Whole::Planes;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return Whole::Xor;
    }
    if read_from(layout, first) == 0 {
        return Whole::Tail;
    }
    Whole::Blocks
}

/// Which bucket a copy is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bucket {
    /// No view asked in the window: the sweep's.
    Unviewed,
    /// Views show level 0: nothing above the need.
    Level0,
    /// Made without memory of its own: its tiles are counted elsewhere.
    Tiled,
    /// Placed, `base_level` of the need past the copy's first level.
    Shrinkable,
    /// Placed, already from its need's level (or past it).
    AtNeed,
    /// Placed, kept whole by `base_level`.
    Whole(Whole),
    /// A texture object (not placed) the title fills, and one the host
    /// renders to or writes.
    Object,
    ObjectHost,
}

/// A copy's bucket and the title's level its bytes above the need are
/// counted from (`None`: none counted).
fn bucket(s: &Seen) -> (Bucket, Option<u32>) {
    let need = match s.need {
        None => return (Bucket::Unviewed, None),
        Some(0) => return (Bucket::Level0, None),
        Some(need) => need,
    };
    if s.tiled {
        return (Bucket::Tiled, None);
    }
    // (What the view asks, at most the last level.)
    let at_most = need.min(u32::from(s.desc.mip_levels).saturating_sub(1));
    let above = |to: u32| (to > s.base).then_some(to);
    if !s.placed {
        let b = if fills(&s.desc) { Bucket::Object } else { Bucket::ObjectHost };
        return (b, above(at_most));
    }
    match base_level(&s.desc, need) {
        0 => (Bucket::Whole(whole_why(&s.desc, need)), above(at_most)),
        to if to > s.base => (Bucket::Shrinkable, Some(to)),
        _ => (Bucket::AtNeed, None),
    }
}

/// Copies and their bytes, and the bytes above the need.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Count {
    n: u64,
    bytes: u64,
    above: u64,
}

impl Count {
    fn add(&mut self, bytes: u64, above: u64) {
        self.n += 1;
        self.bytes += bytes;
        self.above += above;
    }
}

/// One walk's counts.
#[derive(Debug, Default)]
struct Census {
    all: Count,
    unviewed: Count,
    level0: Count,
    tiled: Count,
    shrinkable: Count,
    at_need: Count,
    whole: [Count; WHOLE],
    object: Count,
    object_host: Count,
    /// `wanted` was 0 when the copy was made, the need now above 0.
    wanted_0: Count,
    /// Copy locks busy, entries without a copy.
    busy: u64,
    none: u64,
    chunks: u64,
    hold_max_us: u64,
    walk_us: u64,
}

impl Census {
    /// Counts `s` with `above` (the bytes above the need, by the copy's
    /// description and the levels left out).
    fn add(&mut self, s: &Seen, bytes_above: impl FnOnce(&D3D12_RESOURCE_DESC, u32) -> u64) {
        let (b, from) = bucket(s);
        let above = match (from, &s.host) {
            (Some(to), Some(host)) => bytes_above(host, to - s.base),
            _ => 0,
        };
        self.all.add(s.bytes, above);
        let count = match b {
            Bucket::Unviewed => &mut self.unviewed,
            Bucket::Level0 => &mut self.level0,
            Bucket::Tiled => &mut self.tiled,
            Bucket::Shrinkable => &mut self.shrinkable,
            Bucket::AtNeed => &mut self.at_need,
            Bucket::Whole(why) => &mut self.whole[why as usize],
            Bucket::Object => &mut self.object,
            Bucket::ObjectHost => &mut self.object_host,
        };
        count.add(s.bytes, above);
        if s.wanted_0 && s.need.is_some_and(|n| n > 0) {
            self.wanted_0.add(s.bytes, above);
        }
    }

    fn line(&self) -> String {
        let mb = |b: u64| b >> 20;
        let c = |c: &Count| format!("{} ({} MB, {} MB above the need)", c.n, mb(c.bytes), mb(c.above));
        let whole_all = self.whole.iter().fold(Count::default(), |a, w| Count {
            n: a.n + w.n,
            bytes: a.bytes + w.bytes,
            above: a.above + w.above,
        });
        let whole: Vec<String> = WHOLE_NAMES
            .iter()
            .zip(&self.whole)
            .filter(|(_, w)| w.n > 0)
            .map(|(name, w)| format!("{name} {}", c(w)))
            .collect();
        format!(
            "mip census (VICTORY_MIP_CENSUS=1, every {} s; need = the lowest first level views asked in the last \
             {}-{} s): {} copies, {} MB above the need of them all; A shrinkable placed {}; placed at their need {}; \
             B placed kept whole by base_level {} [{}]; C texture objects the title fills {}, the host renders to or \
             writes {}; views at level 0 {}; D not viewed in the window {}; tiled {}; wanted 0 when made but the need \
             now above 0 {}; {} busy, {} without a copy; {} chunks of {CHUNK}, the table's lock held at most {} us \
             for one, the walk {:.1} ms",
            WALK_EVERY * TURN_MS / 1000,
            TURN_MS / 1000,
            WALK_EVERY * TURN_MS / 1000,
            self.all.n,
            mb(self.all.above),
            c(&self.shrinkable),
            c(&self.at_need),
            c(&whole_all),
            whole.join(", "),
            c(&self.object),
            c(&self.object_host),
            c(&self.level0),
            c(&self.unviewed),
            c(&self.tiled),
            c(&self.wanted_0),
            self.busy,
            self.none,
            self.chunks,
            self.hold_max_us,
            self.walk_us as f64 / 1000.0,
        )
    }
}

/// Block-compressed DXGI formats (4x4 blocks).
fn in_blocks(format: i32) -> bool {
    matches!(format, 70..=84 | 94..=99)
}

/// `desc` (a host copy's) without its first `k` levels: `k` lowered until
/// the new level 0 is a texture the host can have (a level left, sides of
/// block-compressed formats in whole blocks); `None` if none is left out.
fn without_levels(desc: &D3D12_RESOURCE_DESC, k: u32) -> Option<D3D12_RESOURCE_DESC> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let mut k = k.min(u32::from(desc.MipLevels).saturating_sub(1));
    let fits = |k: u32| {
        let (w, h) = (desc.Width >> k, u64::from(desc.Height) >> k);
        !in_blocks(desc.Format.0) || (w != 0 && h != 0 && w.is_multiple_of(4) && h.is_multiple_of(4))
    };
    while k > 0 && !fits(k) {
        k -= 1;
    }
    if k == 0 {
        return None;
    }
    let mut d = *desc;
    d.Width = (d.Width >> k).max(1);
    d.Height = (d.Height >> k).max(1);
    if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        d.DepthOrArraySize = (d.DepthOrArraySize >> k).max(1);
    }
    d.MipLevels -= k as u16;
    Some(d)
}

/// A host copy's description as a key (its fields that size it).
type Key = (i32, u64, u64, u32, u16, u16, i32, u32, i32, i32, u32);

fn key(d: &D3D12_RESOURCE_DESC, k: u32) -> Key {
    (
        d.Dimension.0,
        d.Alignment,
        d.Width,
        d.Height,
        d.DepthOrArraySize,
        d.MipLevels,
        d.Format.0,
        d.SampleDesc.Count,
        d.Layout.0,
        d.Flags.0,
        k,
    )
}

/// The bytes the host gives `desc` less those it gives it without its first
/// `k` levels (0 if it cannot say).
fn above_bytes(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device, desc: &D3D12_RESOURCE_DESC, k: u32) -> u64 {
    let Some(less) = without_levels(desc, k) else {
        return 0;
    };
    let bytes = |d: &D3D12_RESOURCE_DESC| {
        // SAFETY: a plain query on a live device.
        let size = unsafe { device.GetResourceAllocationInfo(0, &[*d]) }.SizeInBytes;
        (size != u64::MAX).then_some(size)
    };
    match (bytes(desc), bytes(&less)) {
        (Some(all), Some(less)) => all.saturating_sub(less),
        _ => 0,
    }
}

/// Reads one copy of the live index (its table entry `at`, alive under the
/// table's lock) with its need in window `epoch`: `Err(true)` if its lock
/// is busy, `Err(false)` if it has no copy.
fn read(at: usize, epoch: u32) -> Result<Seen, bool> {
    // SAFETY: in the index under the table's lock (the caller's).
    let r = unsafe { &*(at as *const Resource) };
    let made = match r.host.made.try_lock() {
        Ok(made) => made,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return Err(true),
    };
    let Some((host, _)) = made.as_ref() else {
        return Err(false);
    };
    let need = recent(r.host.mip_seen.load(Relaxed), epoch);
    let tiled = host.tiled.is_some();
    // SAFETY: a live texture (its copy lock held).
    let desc = (need.is_some_and(|n| n > 0) && !tiled).then(|| unsafe { host.texture.GetDesc() });
    Ok(Seen {
        placed: r.host.placed.load(Relaxed),
        desc: r.desc,
        base: host.base,
        bytes: host.bytes,
        tiled,
        host: desc,
        need,
        wanted_0: r.host.wanted.load(Relaxed) == 0,
    })
}

/// One walk of the live index for window `epoch`.
fn walk(epoch: u32) -> Census {
    let began = std::time::Instant::now();
    let mut census = Census::default();
    let mut seen = Vec::new();
    let mut from = 0usize;
    loop {
        // The table's lock around the chunk: a texture in the index while it
        // is held is alive (`Drop for Resource` takes it out under it). The
        // index's lock only to copy the chunk; each copy's lock only tried.
        let all = super::textures();
        let held = std::time::Instant::now();
        let (chunk, next, end) = super::live::window_now(from, CHUNK);
        for &at in &chunk {
            match read(at, epoch) {
                Ok(s) => seen.push(s),
                Err(true) => census.busy += 1,
                Err(false) => census.none += 1,
            }
        }
        drop(all);
        census.hold_max_us = census.hold_max_us.max(held.elapsed().as_micros() as u64);
        census.chunks += 1;
        from = next;
        if end {
            break;
        }
        std::thread::yield_now();
    }
    // The bytes with no lock held.
    let mut known: std::collections::HashMap<Key, u64> = std::collections::HashMap::new();
    let device = crate::host::host().map(|h| h.device.clone());
    for s in &seen {
        census.add(s, |desc, k| {
            let Some(device) = &device else { return 0 };
            *known.entry(key(desc, k)).or_insert_with(|| above_bytes(device, desc, k))
        });
    }
    census.walk_us = began.elapsed().as_micros() as u64;
    census
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_keeps_the_lowest_and_turns_into_the_one_before() {
        // Never noted: no need.
        assert_eq!(recent(0, 1), None);
        let s = noted(0, 1, 3).unwrap();
        assert_eq!(recent(s, 1), Some(3));
        // Lower in the same window: kept; higher: nothing to write.
        let s = noted(s, 1, 2).unwrap();
        assert_eq!(noted(s, 1, 5), None);
        assert_eq!(recent(s, 1), Some(2));
        // The next window: the one before still counts.
        assert_eq!(recent(s, 2), Some(2));
        let s = noted(s, 2, 4).unwrap();
        assert_eq!(recent(s, 2), Some(2));
        // Two windows on: only what was asked since.
        assert_eq!(recent(s, 3), Some(4));
        assert_eq!(recent(s, 4), None);
        // Noted again after a gap: the old windows are gone.
        let s = noted(s, 9, 6).unwrap();
        assert_eq!(recent(s, 9), Some(6));
        assert_eq!(unpack(s), (9, NONE, 6));
        // Level 0 is a need like the others.
        let s = noted(s, 9, 0).unwrap();
        assert_eq!(recent(s, 10), Some(0));
    }

    #[test]
    fn the_first_level_of_a_view_is_read_for_texture_dimensions_only() {
        let words = |dimension: u32, first: u32| [98, dimension, 5768, 0, first, 3, 0, 0, 0, 0];
        assert_eq!(first_of_view(None), 0);
        for dimension in [2, 3, 4, 5, 8, 9, 10] {
            assert_eq!(first_of_view(Some(&words(dimension, 2))), 2, "{dimension}");
        }
        for dimension in [1, 6, 7, 11] {
            assert_eq!(first_of_view(Some(&words(dimension, 2))), 0, "{dimension}");
        }
        assert_eq!(first_of_view(Some(&words(4, 40))), 15);
    }

    fn texture(width: u64, height: u32, mips: u16) -> ResourceDesc {
        const BC7: u32 = 98;
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels: mips,
            format: BC7,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    fn seen(desc: ResourceDesc, placed: bool, base: u32, need: Option<u32>) -> Seen {
        Seen {
            placed,
            desc,
            base,
            bytes: 1 << 20,
            tiled: false,
            host: Some(D3D12_RESOURCE_DESC::default()),
            need,
            wanted_0: base == 0,
        }
    }

    #[test]
    fn each_copy_goes_in_one_bucket() {
        let desc = texture(2048, 2048, 12);
        assert_eq!(bucket(&seen(desc, true, 0, None)), (Bucket::Unviewed, None));
        assert_eq!(bucket(&seen(desc, true, 0, Some(0))), (Bucket::Level0, None));
        // A whole placed copy whose views ask from level 2 on.
        assert_eq!(bucket(&seen(desc, true, 0, Some(2))), (Bucket::Shrinkable, Some(2)));
        // A copy from level 2 already, or past it.
        assert_eq!(bucket(&seen(desc, true, 2, Some(2))), (Bucket::AtNeed, None));
        assert_eq!(bucket(&seen(desc, true, 3, Some(2))), (Bucket::AtNeed, None));
        // Sides in whole blocks at levels 0 and 1 only (1080 / 4 = 270): as
        // far as base_level goes.
        assert_eq!(bucket(&seen(texture(1920, 1080, 11), true, 0, Some(3))), (Bucket::Shrinkable, Some(1)));
        // An array: kept whole by base_level, its bytes above counted.
        let array = ResourceDesc { depth_or_array_size: 6, ..desc };
        assert_eq!(bucket(&seen(array, true, 0, Some(2))), (Bucket::Whole(Whole::Array), Some(2)));
        // A target: the host's.
        let target = ResourceDesc { flags: 1, ..desc };
        assert_eq!(bucket(&seen(target, true, 0, Some(1))), (Bucket::Whole(Whole::HostWrites), Some(1)));
        // Texture objects, by who fills them; the need at most the last level.
        assert_eq!(bucket(&seen(desc, false, 0, Some(20))), (Bucket::Object, Some(11)));
        assert_eq!(bucket(&seen(target, false, 0, Some(1))), (Bucket::ObjectHost, Some(1)));
        // Tiled copies are not weighed.
        let tiled = Seen { tiled: true, ..seen(desc, true, 0, Some(2)) };
        assert_eq!(bucket(&tiled), (Bucket::Tiled, None));
    }

    #[test]
    fn whole_says_why_base_level_keeps_a_copy_whole() {
        let desc = texture(2048, 2048, 12);
        assert_eq!(whole_why(&ResourceDesc { dimension: 4, ..desc }, 2), Whole::Not2D);
        assert_eq!(whole_why(&ResourceDesc { mip_levels: 1, ..desc }, 2), Whole::OneLevel);
        assert_eq!(whole_why(&ResourceDesc { sample_count: 4, ..desc }, 2), Whole::Multisampled);
        // Sides in whole blocks at level 0 alone (4100 / 4 = 1025, 2050 / 4
        // not whole): kept whole for want of blocks.
        let odd = texture(4100, 4100, 13);
        assert_eq!(base_level(&odd, 2), 0);
        assert_eq!(whole_why(&odd, 2), Whole::Blocks);
        assert_eq!(WHOLE_NAMES.len(), Whole::Blocks as usize + 1);
    }

    #[test]
    fn the_census_counts_each_bucket_and_the_bytes_above() {
        let desc = texture(2048, 2048, 12);
        let mut census = Census::default();
        let above = |_: &D3D12_RESOURCE_DESC, k: u32| u64::from(k) << 20;
        census.add(&seen(desc, true, 0, Some(2)), above);
        census.add(&seen(desc, true, 0, None), above);
        census.add(&seen(ResourceDesc { depth_or_array_size: 6, ..desc }, true, 0, Some(3)), above);
        census.add(&seen(desc, false, 1, Some(4)), above);
        assert_eq!(census.all, Count { n: 4, bytes: 4 << 20, above: (2 + 3 + 3) << 20 });
        assert_eq!(census.shrinkable, Count { n: 1, bytes: 1 << 20, above: 2 << 20 });
        assert_eq!(census.unviewed, Count { n: 1, bytes: 1 << 20, above: 0 });
        assert_eq!(census.whole[Whole::Array as usize].above, 3 << 20);
        assert_eq!(census.object.above, 3 << 20);
        // Made whole for a view of level 0 once, asked from above now.
        assert_eq!(census.wanted_0.n, 2);
        let line = census.line();
        assert!(
            line.starts_with(
                "mip census (VICTORY_MIP_CENSUS=1, every 10 s; need = the lowest first level views asked in the last \
                 5-10 s): 4 copies, 8 MB above the need of them all; "
            ),
            "{line}"
        );
        assert!(line.contains("A shrinkable placed 1 (1 MB, 2 MB above the need)"), "{line}");
        assert!(
            line.contains(
                "B placed kept whole by base_level 1 (1 MB, 3 MB above the need) [array 1 (1 MB, 3 MB above the need)]"
            ),
            "{line}"
        );
        assert!(line.contains("C texture objects the title fills 1 (1 MB, 3 MB above the need)"), "{line}");
        assert!(line.contains("D not viewed in the window 1 (1 MB, 0 MB above the need)"), "{line}");
    }

    #[test]
    fn levels_are_left_out_only_to_a_level_the_host_can_have() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            DepthOrArraySize: 1,
            MipLevels: 11,
            Format: DXGI_FORMAT(98),
            ..Default::default()
        };
        // 1080 >> 2 = 270, not whole blocks: one level left out at most.
        let less = without_levels(&d, 3).unwrap();
        assert_eq!((less.Width, less.Height, less.MipLevels), (960, 540, 10));
        assert!(without_levels(&d, 0).is_none());
        // Not block-compressed: as many as asked, at most all but one.
        let plain = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT(28), MipLevels: 4, ..d };
        assert_eq!(without_levels(&plain, 9).unwrap().MipLevels, 1);
        // A 3D texture halves its depth too.
        let volume =
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, DepthOrArraySize: 64, ..plain };
        assert_eq!(without_levels(&volume, 2).unwrap().DepthOrArraySize, 16);
    }
}
