//! The card's time by pass (`VICTORY_PASS_TIMING=1`, off by default, in
//! every build): what the frame is made of on the card, measured while the
//! title runs at its usual rate.
//!
//! The timing run there was (`VICTORY_GPU_TIMING`, diagnostics builds) sends
//! every list on its own and, with the commands noted, stamps each of some
//! 12,000 commands a frame: the title runs at 5 frames a second or under 1,
//! and a small command's time is mostly its stamp's. Here a timestamp is
//! recorded only where what a list does changes: the first draw into other
//! targets, the first dispatch of another program, the start of one of our
//! own lists (refreshes of copies, compares), the upscaling, and the end of
//! every list. That is some hundreds to a few thousands a frame, all into
//! one heap, resolved once a frame by the present's list and read some
//! frames later.
//!
//! The stamps of a frame are put in the order of their times (lists run in
//! the order they were sent, on one queue), and the time from a stamp to
//! the next is its label's. So "between lists" is what the card does, or
//! waits, from a list's end to the first stamp of the next that ran:
//! waiting for us, the present, frame generation. A command that is neither
//! a draw nor a dispatch (a copy, a clear) is in the label before it.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Stamps a frame can have, and frames whose stamps are kept before their
/// slots are used again. A frame's stamps are resolved [`AFTER`] presents
/// after the one that ended its recording (the title records lists ahead
/// of the card: resolved at their own present, most slots still held the
/// times of eight frames before), and read as many presents after that.
const SLOTS: u32 = 8192;
const RING: usize = 8;
const AFTER: usize = 3;

/// `VICTORY_PASS_TIMING=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PASS_TIMING").is_some_and(|v| v == "1"))
}

struct Timing {
    heap: ID3D12QueryHeap,
    back: Vec<ID3D12Resource>,
    frequency: u64,
    /// The frame being recorded: its place in the ring and its stamps'
    /// labels in the order of their slots.
    now: usize,
    labels: Vec<u32>,
    /// Frames recorded and not resolved yet, and frames resolved and not
    /// read yet: place in the ring and labels.
    recorded: VecDeque<(usize, Vec<u32>)>,
    flown: VecDeque<(usize, Vec<u32>)>,
    /// Stamps read and not summed yet (later ones of other frames may lie
    /// between them), in no order; and the last stamp summed.
    pending: Vec<(u64, u32)>,
    carry: Option<(u64, u32)>,
    /// The label of each open list's last stamp, by the list's address.
    last: HashMap<usize, u32, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    names: Vec<String>,
    ids: HashMap<String, u32>,
    /// Since the last line, by label: ticks and stamps.
    sums: HashMap<u32, (u64, u64)>,
    /// Since the last line, the times between lists: by the label that ran
    /// next, and by length ([`GAPS`]): ticks and times.
    gaps_before: HashMap<u32, (u64, u64)>,
    gaps_by_length: [(u64, u64); 5],
    frames: u64,
    ticks: u64,
    stamps: u64,
    /// Stamps there was no slot for, and stamps read with no time or one
    /// far from the frame's (their list had not run when the frame was
    /// resolved).
    lost: [u64; 2],
    since: std::time::Instant,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Timing {}

/// The label every list ends with.
const BETWEEN: u32 = 0;

/// The lengths the times between lists are counted by, in microseconds: up
/// to each of these, and longer than the last.
const GAPS: [u64; 4] = [50, 200, 1000, 4000];

static TIMING: Mutex<Option<Timing>> = Mutex::new(None);
static FAILED: AtomicBool = AtomicBool::new(false);

fn make() -> Option<Timing> {
    let host = crate::host::host()?;
    let device = &host.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let desc = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        Count: SLOTS * RING as u32,
        NodeMask: 0,
    };
    let readback = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let buffer = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(SLOTS) * 8,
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
    let mut back = Vec::with_capacity(RING);
    // SAFETY: plain object creations.
    unsafe {
        device.CreateQueryHeap(&desc, &mut heap).ok()?;
        for _ in 0..RING {
            let mut made: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &readback,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut made,
                )
                .ok()?;
            back.push(made?);
        }
    }
    let between =
        "(between lists: the card waits for us, the present, frame generation)".to_owned();
    Some(Timing {
        heap: heap?,
        back,
        frequency: crate::host::timestamp_frequency().max(1),
        now: 0,
        labels: Vec::with_capacity(SLOTS as usize),
        recorded: VecDeque::new(),
        flown: VecDeque::new(),
        pending: Vec::new(),
        carry: None,
        last: HashMap::default(),
        ids: HashMap::from([(between.clone(), BETWEEN)]),
        names: vec![between],
        sums: HashMap::new(),
        gaps_before: HashMap::new(),
        gaps_by_length: [(0, 0); 5],
        frames: 0,
        ticks: 0,
        stamps: 0,
        lost: [0; 2],
        since: std::time::Instant::now(),
    })
}

fn with<R>(f: impl FnOnce(&mut Timing) -> R) -> Option<R> {
    if !on() || FAILED.load(Relaxed) {
        return None;
    }
    let mut timing = TIMING.lock().unwrap_or_else(|e| e.into_inner());
    if timing.is_none() {
        *timing = make();
        if timing.is_none() {
            FAILED.store(true, Relaxed);
            tracing::warn!(
                "VICTORY_PASS_TIMING: no timestamp heap; the card's time by pass is not measured"
            );
            return None;
        }
        tracing::info!(
            slots = SLOTS,
            "VICTORY_PASS_TIMING=1: a timestamp where what a list does changes; the card's time by pass is said every ten seconds"
        );
    }
    timing.as_mut().map(f)
}

/// The label of `text`, made at its first use (0 while the timing is off).
pub(crate) fn label(text: &str) -> u32 {
    with(|t| match t.ids.get(text) {
        Some(&id) => id,
        None => {
            let id = t.names.len() as u32;
            t.names.push(text.to_owned());
            t.ids.insert(text.to_owned(), id);
            id
        }
    })
    .unwrap_or(0)
}

/// The label of a compute program by the name in its container: the
/// title's `CS_` name less its hash, else the stem of the builder's
/// program database, else the program's hash.
pub(crate) fn program(container: &[u8], hash: &str) -> u32 {
    if !on() {
        return 0;
    }
    let word = |from: usize| {
        let len = container[from..]
            .iter()
            .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
            .count();
        String::from_utf8_lossy(&container[from..from + len]).into_owned()
    };
    let named = container
        .windows(3)
        .position(|w| w == b"CS_")
        .map(word)
        .map(|name| {
            let name = name.strip_suffix("_Wrapped").unwrap_or(&name).to_owned();
            // (Less the eight digits of its hash.)
            match name.rsplit_once('_') {
                Some((front, tail))
                    if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_hexdigit()) =>
                {
                    front.to_owned()
                }
                _ => name,
            }
        });
    let built = || {
        let at = container.windows(4).position(|w| w == b".pdb")?;
        let from = container[..at]
            .iter()
            .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
            .map_or(0, |i| i + 1);
        (from < at).then(|| format!("builder {}", String::from_utf8_lossy(&container[from..at])))
    };
    label(
        &named
            .or_else(built)
            .unwrap_or_else(|| format!("compute {hash}")),
    )
}

/// A timestamp in `list` where its label changes: `label` is what the
/// commands that follow do.
pub(crate) fn mark(list: &ID3D12GraphicsCommandList, label: u32) {
    with(|t| {
        let key = list.as_raw() as usize;
        if t.last.get(&key) == Some(&label) {
            return;
        }
        t.last.insert(key, label);
        stamp(t, list, label);
    });
}

/// The end of `list`: a timestamp, and the list is forgotten.
pub(crate) fn closing(list: &ID3D12GraphicsCommandList) {
    with(|t| {
        // (A list nothing was marked in did nothing we name.)
        if t.last.remove(&(list.as_raw() as usize)).is_some() {
            stamp(t, list, BETWEEN);
        }
    });
}

fn stamp(t: &mut Timing, list: &ID3D12GraphicsCommandList, label: u32) {
    let n = t.labels.len() as u32;
    if n >= SLOTS {
        t.lost[0] += 1;
        return;
    }
    // SAFETY: an open list and a slot of our heap no other stamp has.
    unsafe {
        list.EndQuery(
            &t.heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            t.now as u32 * SLOTS + n,
        )
    };
    t.labels.push(label);
}

/// The frame's end, in the list of the present: the stamps of the frame
/// recorded [`AFTER`] presents ago are resolved (their lists have run by
/// now), and those resolved as long ago are read and summed.
pub(crate) fn frame(list: &ID3D12GraphicsCommandList) {
    with(|t| {
        let labels = std::mem::take(&mut t.labels);
        t.recorded.push_back((t.now, labels));
        t.now = (t.now + 1) % RING;
        if t.recorded.len() > AFTER
            && let Some((at, labels)) = t.recorded.pop_front()
        {
            if !labels.is_empty() {
                // SAFETY: an open list; our heap's slots of that frame into
                // the frame's own buffer.
                unsafe {
                    list.ResolveQueryData(
                        &t.heap,
                        D3D12_QUERY_TYPE_TIMESTAMP,
                        at as u32 * SLOTS,
                        labels.len() as u32,
                        &t.back[at],
                        0,
                    );
                }
            }
            t.flown.push_back((at, labels));
        }
        if t.flown.len() > AFTER
            && let Some((at, labels)) = t.flown.pop_front()
        {
            read(t, at, &labels);
        }
        if t.since.elapsed().as_secs_f64() >= 10.0 {
            say(t);
        }
    });
}

fn read(t: &mut Timing, at: usize, labels: &[u32]) {
    t.frames += 1;
    if labels.is_empty() {
        return;
    }
    let mut times = vec![0u64; labels.len()];
    let range = D3D12_RANGE {
        Begin: 0,
        End: labels.len() * 8,
    };
    let mut mapped = std::ptr::null_mut();
    // SAFETY: a read-back buffer no list writes now (the list that resolved
    // into it ran presents ago); as many words as were resolved into it.
    unsafe {
        if t.back[at].Map(0, Some(&range), Some(&mut mapped)).is_err() || mapped.is_null() {
            return;
        }
        std::ptr::copy_nonoverlapping(mapped.cast::<u64>(), times.as_mut_ptr(), labels.len());
        t.back[at].Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
    t.pending.extend(
        times
            .into_iter()
            .zip(labels.iter().copied())
            .filter(|&(time, _)| time != 0),
    );
    // Summed up to a quarter of a second before the latest stamp read: the
    // stamps of frames recorded side by side lie among one another.
    t.pending.sort_unstable();
    let Some(&(latest, _)) = t.pending.last() else {
        return;
    };
    let until = latest.saturating_sub(t.frequency / 4);
    let cut = t.pending.partition_point(|&(time, _)| time < until);
    for (time, label) in t.pending.drain(..cut) {
        if let Some((before, was)) = t.carry {
            // (A slot whose list never ran holds an old time.)
            if time < before {
                t.lost[1] += 1;
                continue;
            }
            let took = time - before;
            if took < t.frequency / 2 {
                let sum = t.sums.entry(was).or_default();
                sum.0 += took;
                sum.1 += 1;
                t.ticks += took;
                if was == BETWEEN {
                    let before = t.gaps_before.entry(label).or_default();
                    before.0 += took;
                    before.1 += 1;
                    let us = took * 1_000_000 / t.frequency;
                    let bin = &mut t.gaps_by_length[GAPS
                        .iter()
                        .position(|&most| us <= most)
                        .unwrap_or(GAPS.len())];
                    bin.0 += took;
                    bin.1 += 1;
                }
            }
        }
        t.carry = Some((time, label));
        t.stamps += 1;
    }
}

fn say(t: &mut Timing) {
    let frames = t.frames.max(1) as f64;
    let ms = |ticks: u64| ticks as f64 * 1e3 / t.frequency as f64 / frames;
    let mut rows: Vec<(u64, u64, u32)> = t
        .sums
        .iter()
        .map(|(&label, &(ticks, stamps))| (ticks, stamps, label))
        .collect();
    rows.sort_unstable_by(|a, b| b.cmp(a));
    let rest: u64 = rows.iter().skip(48).map(|r| r.0).sum();
    let text: Vec<String> = rows
        .iter()
        .take(48)
        .map(|&(ticks, stamps, label)| {
            format!(
                "{:.2} ms ({:.1}) {}",
                ms(ticks),
                stamps as f64 / frames,
                t.names[label as usize]
            )
        })
        .collect();
    tracing::info!(
        "the card's time by pass (VICTORY_PASS_TIMING=1), a frame over {} frames: {:.1} ms of stamped time, {:.0} stamps ({} labels; {} stamps without a slot, {} with a time before the one summed last); by label, ms a frame (stamps a frame): {}; the other labels together {:.2} ms",
        t.frames,
        ms(t.ticks),
        t.stamps as f64 / frames,
        rows.len(),
        t.lost[0],
        t.lost[1],
        text.join("; "),
        ms(rest)
    );
    let mut before: Vec<(u64, u64, u32)> = t
        .gaps_before
        .iter()
        .map(|(&label, &(ticks, times))| (ticks, times, label))
        .collect();
    before.sort_unstable_by(|a, b| b.cmp(a));
    let text: Vec<String> = before
        .iter()
        .take(24)
        .map(|&(ticks, times, label)| {
            format!(
                "{:.2} ms ({:.1}) {}",
                ms(ticks),
                times as f64 / frames,
                t.names[label as usize]
            )
        })
        .collect();
    let lengths: Vec<String> = t
        .gaps_by_length
        .iter()
        .enumerate()
        .map(|(i, &(ticks, times))| {
            let name = match GAPS.get(i) {
                Some(most) => format!("up to {most} us"),
                None => format!("over {} us", GAPS[GAPS.len() - 1]),
            };
            format!(
                "{name}: {:.2} ms in {:.1}",
                ms(ticks),
                times as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "the card's time between lists (VICTORY_PASS_TIMING=1), a frame: by length, {}; by what ran next, ms a frame (times a frame): {}",
        lengths.join(", "),
        text.join("; ")
    );
    t.gaps_before.clear();
    t.gaps_by_length = [(0, 0); 5];
    t.sums.clear();
    (t.frames, t.ticks, t.stamps, t.lost) = (0, 0, 0, [0; 2]);
    t.since = std::time::Instant::now();
}
