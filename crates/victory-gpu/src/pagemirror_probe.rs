//! Feasibility test only (nothing in the runtime uses it): a mirror of
//! console physical memory indexed by 64 KiB page, where the card's copy
//! engine moves dirty pages from a host heap opened over the page pool's
//! own memory into card memory, in place of the CPU copies.
//!
//! Run by hand (it is ignored in the normal suite):
//!
//! ```text
//! VICTORY_PAGEMIRROR_ADAPTER=warp|hw  VICTORY_PAGEMIRROR_DEBUG=0|1
//! cargo test -p victory-gpu --lib pagemirror -- --ignored --nocapture --test-threads=1
//! ```
//!
//! What it does, for a section made reserved (as `xmem` makes the page
//! pool, a whole-section view committed page by page) and for one made
//! committed:
//! 1. a pagefile-backed section of 128 MiB, a view of all of it, 96 MiB
//!    committed and filled;
//! 2. `EXISTING_HEAPS` asked; a heap opened over the committed view
//!    (`OpenExistingHeapFromAddress1`) or over the section
//!    (`OpenExistingHeapFromFileMapping`), and a buffer placed over it;
//! 3. two more views of some pages (`MapViewOfFile3`), written through one;
//! 4. on a copy queue, 1024 scattered 64 KiB pages copied from the placed
//!    buffer into a default buffer at the same page offsets, waited for,
//!    read back and compared; timed over several runs (wall time from
//!    submission to fence, and copy-queue timestamps where the card has
//!    them), beside one contiguous 64 MiB copy, 4096 scattered 4 KiB
//!    pieces, and the CPU copying the same pages into an upload buffer;
//! 5. `VirtualProtect` read-only on another view of opened pages while the
//!    heap stands, and a guarded write that must fault (a vectored handler
//!    of the test's own takes the fault, notes it and lifts the guard);
//! 6. the debug layer's messages, when `VICTORY_PAGEMIRROR_DEBUG=1`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;
use windows_sys::Win32::System::Memory as mem;

const K64: usize = 64 << 10;
const SECTION: usize = 128 << 20;
const COMMITTED: usize = 96 << 20;
const SCATTERED: usize = 1024;
const RUNS: usize = 10;
/// Section pages shown by the two extra views (inside the opened part).
const ALIAS_PAGE: usize = 200;
const ALIAS_PAGES: usize = 16;
/// Section pages beyond the opened part, committed through a view of
/// their own while the heap stands (the title mapping new pages).
const LATE_PAGE: usize = 1600;
const LATE_PAGES: usize = 4;

fn say(lines: &mut Vec<String>, line: String) {
    println!("{line}");
    lines.push(line);
}

fn hr<T>(r: &windows::core::Result<T>) -> String {
    match r {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

fn last_error() -> u32 {
    // SAFETY: reads the thread's last error.
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

fn working_set_mb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: a counters block of the size given.
    unsafe {
        K32GetProcessMemoryInfo(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            &mut c,
            c.cb,
        )
    };
    (c.WorkingSetSize >> 20) as u64
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// The byte at `at` of page `page` for `seed`.
fn pattern(page: usize, at: usize, seed: u8) -> u8 {
    (page as u8).wrapping_mul(31) ^ (at as u8).wrapping_mul(7) ^ ((at >> 8) as u8) ^ seed
}

fn fill_page(base: *mut u8, page: usize, seed: u8) {
    // SAFETY: the caller's page of a committed, writable view.
    let bytes = unsafe { std::slice::from_raw_parts_mut(base.add(page * K64), K64) };
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = pattern(page, i, seed);
    }
}

/// `n` distinct pages of `0..of`, sorted (a dirty bitmap's order), drawn
/// with a fixed seed; the alias pages always among them.
fn scattered(n: usize, of: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..of).collect();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in (1..all.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        all.swap(i, (x % (i as u64 + 1)) as usize);
    }
    let mut picked: Vec<usize> = (ALIAS_PAGE..ALIAS_PAGE + ALIAS_PAGES).collect();
    picked.extend(
        all.into_iter()
            .filter(|p| !(ALIAS_PAGE..ALIAS_PAGE + ALIAS_PAGES).contains(p))
            .take(n - ALIAS_PAGES),
    );
    picked.sort_unstable();
    picked
}

fn runs_of(pages: &[usize]) -> usize {
    pages.windows(2).filter(|w| w[1] != w[0] + 1).count() + usize::from(!pages.is_empty())
}

// The guarded-write probe: a vectored handler that takes access faults in
// `[PROBE_LO, PROBE_HI)` only, counts them and makes the range writable.

static PROBE_LO: AtomicUsize = AtomicUsize::new(0);
static PROBE_HI: AtomicUsize = AtomicUsize::new(0);
static FAULTS: AtomicUsize = AtomicUsize::new(0);
static LIFT_FAILED: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn on_fault(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a live record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION
        || record.NumberParameters < 2
    {
        return CONTINUE_SEARCH;
    }
    let at = record.ExceptionInformation[1];
    let (lo, hi) = (
        PROBE_LO.load(Ordering::Acquire),
        PROBE_HI.load(Ordering::Acquire),
    );
    if lo == 0 || at < lo || at >= hi {
        return CONTINUE_SEARCH;
    }
    FAULTS.fetch_add(1, Ordering::AcqRel);
    let mut old = 0;
    // SAFETY: the probe's own range of a view.
    if unsafe { mem::VirtualProtect(lo as *const c_void, hi - lo, mem::PAGE_READWRITE, &mut old) }
        == 0
    {
        LIFT_FAILED.fetch_add(1, Ordering::AcqRel);
        return CONTINUE_SEARCH;
    }
    CONTINUE_EXECUTION
}

/// Guards `[at, at + len)` read-only and writes one byte in it: what the
/// protection call said, the protection seen afterwards, whether the write
/// faulted (and the guard was lifted), and whether the byte landed.
fn guarded_write(at: *mut u8, len: usize, value: u8) -> (String, u32, bool, bool) {
    let mut old = 0;
    // SAFETY: a committed view of ours.
    let ok = unsafe { mem::VirtualProtect(at.cast(), len, mem::PAGE_READONLY, &mut old) } != 0;
    let said = if ok {
        "ok".to_owned()
    } else {
        format!("FAILED error {}", last_error())
    };
    let mut info = mem::MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query of our own address.
    unsafe {
        mem::VirtualQuery(
            at.cast(),
            &mut info,
            size_of::<mem::MEMORY_BASIC_INFORMATION>(),
        )
    };
    let before = FAULTS.load(Ordering::Acquire);
    PROBE_LO.store(at as usize, Ordering::Release);
    PROBE_HI.store(at as usize + len, Ordering::Release);
    // SAFETY: a view of ours; if guarded, the handler lifts the guard.
    unsafe { std::ptr::write_volatile(at.add(123), value) };
    PROBE_LO.store(0, Ordering::Release);
    let faulted = FAULTS.load(Ordering::Acquire) > before;
    // SAFETY: as above.
    let landed = unsafe { std::ptr::read_volatile(at.add(123)) } == value;
    // Writable again either way.
    // SAFETY: as above.
    unsafe { mem::VirtualProtect(at.cast(), len, mem::PAGE_READWRITE, &mut old) };
    (said, info.Protect, faulted, landed)
}

struct Gpu {
    device: ID3D12Device,
    info: Option<ID3D12InfoQueue>,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
    stamps: Option<(ID3D12QueryHeap, ID3D12Resource, f64)>,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

fn make_device(
    lines: &mut Vec<String>,
    hw: bool,
    debug: bool,
) -> windows::core::Result<(ID3D12Device, Option<ID3D12InfoQueue>)> {
    // SAFETY: plain DXGI and D3D12 creation calls.
    unsafe {
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) if layer.is_some() => {
                    layer.as_ref().unwrap().EnableDebugLayer();
                    say(lines, "debug layer: enabled".to_owned());
                }
                r => say(lines, format!("debug layer: unavailable ({})", hr(&r))),
            }
        }
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter1 = if hw {
            let mut chosen = None;
            for i in 0.. {
                let Ok(a) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    i,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                ) else {
                    break;
                };
                if a.GetDesc1()?.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    chosen = Some(a);
                    break;
                }
            }
            chosen.ok_or_else(windows::core::Error::empty)?
        } else {
            factory.EnumWarpAdapter()?
        };
        let desc = adapter.GetDesc1()?;
        let name = String::from_utf16_lossy(&desc.Description)
            .trim_end_matches('\0')
            .to_owned();
        say(
            lines,
            format!(
                "adapter: {name} (vendor {:#06x}, device {:#06x}, {} MB dedicated, software {})",
                desc.VendorId,
                desc.DeviceId,
                desc.DedicatedVideoMemory >> 20,
                desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
            ),
        );
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
        let device = device.ok_or_else(windows::core::Error::empty)?;
        let info = if debug {
            device.cast::<ID3D12InfoQueue>().ok()
        } else {
            None
        };
        if let Some(q) = &info {
            let _ = q.SetMuteDebugOutput(false);
            q.ClearStoredMessages();
        }
        Ok((device, info))
    }
}

impl Gpu {
    fn new(lines: &mut Vec<String>, hw: bool, debug: bool) -> windows::core::Result<Gpu> {
        let (device, info) = make_device(lines, hw, debug)?;
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })?;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            let mut gpu = Gpu {
                device,
                info,
                queue,
                allocator,
                list,
                fence,
                done: 0,
                event,
                stamps: None,
            };
            let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
            let o3_ok = gpu
                .device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut o3).cast(),
                    size_of_val(&o3) as u32,
                )
                .is_ok();
            if o3_ok && o3.CopyQueueTimestampQueriesSupported.as_bool() {
                let mut heap: Option<ID3D12QueryHeap> = None;
                gpu.device.CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
                        Count: 2,
                        NodeMask: 0,
                    },
                    &mut heap,
                )?;
                let back =
                    gpu.committed(D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_STATE_COPY_DEST)?;
                let freq = gpu.queue.GetTimestampFrequency()? as f64;
                gpu.stamps = heap.map(|h| (h, back, freq));
            }
            say(
                lines,
                format!("copy-queue timestamps: {}", gpu.stamps.is_some()),
            );
            Ok(gpu)
        }
    }

    fn committed(
        &self,
        kind: D3D12_HEAP_TYPE,
        size: u64,
        state: D3D12_RESOURCE_STATES,
    ) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE),
                state,
                None,
                &mut buffer,
            )?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// Records with `record`, runs it on the copy queue and waits (20 s at
    /// most): wall milliseconds from submission to the fence, and the
    /// copy-queue timestamps' milliseconds around the commands.
    fn run(
        &mut self,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> windows::core::Result<(f64, Option<f64>)> {
        let r = self.run_once(record);
        if r.is_err() {
            // A list that failed to close stays broken: a fresh pair.
            // SAFETY: plain creation; the old pair is idle (waited for or
            // never submitted).
            unsafe {
                if let Ok(a) = self
                    .device
                    .CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_COPY)
                {
                    if let Ok(l) = self
                        .device
                        .CreateCommandList::<_, _, ID3D12GraphicsCommandList>(
                            0,
                            D3D12_COMMAND_LIST_TYPE_COPY,
                            &a,
                            None,
                        )
                    {
                        let _ = l.Close();
                        self.allocator = a;
                        self.list = l;
                    }
                }
            }
        }
        r
    }

    fn run_once(
        &mut self,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> windows::core::Result<(f64, Option<f64>)> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            if let Some((heap, _, _)) = &self.stamps {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            record(&self.list);
            if let Some((heap, back, _)) = &self.stamps {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                self.list
                    .ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, back, 0);
            }
            self.list.Close()?;
            let started = Instant::now();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 20_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(
                    windows::Win32::Foundation::E_FAIL,
                ));
            }
            let wall = started.elapsed().as_secs_f64() * 1000.0;
            self.device.GetDeviceRemovedReason()?;
            let gpu = match &self.stamps {
                Some((_, back, freq)) => {
                    let mut data = std::ptr::null_mut();
                    back.Map(0, None, Some(&mut data))?;
                    let t = std::slice::from_raw_parts(data.cast::<u64>(), 2);
                    let ms = t[1].wrapping_sub(t[0]) as f64 / freq * 1000.0;
                    back.Unmap(0, None);
                    Some(ms)
                }
                None => None,
            };
            Ok((wall, gpu))
        }
    }

    /// The debug layer's stored messages: errors and corruption listed,
    /// warnings counted; then cleared.
    fn messages(&self, lines: &mut Vec<String>, when: &str) {
        let Some(q) = &self.info else { return };
        let mut errors = 0;
        let mut warnings = 0;
        // SAFETY: the info queue's own message storage, sized as it says.
        unsafe {
            let n = q.GetNumStoredMessages();
            for i in 0..n {
                let mut len = 0usize;
                if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if q.GetMessage(i, Some(m), &mut len).is_err() {
                    continue;
                }
                let m = &*m;
                let text = String::from_utf8_lossy(std::slice::from_raw_parts(
                    m.pDescription,
                    m.DescriptionByteLength.saturating_sub(1),
                ));
                if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    errors += 1;
                    if errors <= 10 {
                        say(
                            lines,
                            format!(
                                "  debug layer {when}: severity {} id {}: {text}",
                                m.Severity.0, m.ID.0
                            ),
                        );
                    }
                } else if m.Severity == D3D12_MESSAGE_SEVERITY_WARNING {
                    warnings += 1;
                    if warnings <= 5 {
                        say(
                            lines,
                            format!("  debug layer warning {when}: id {}: {text}", m.ID.0),
                        );
                    }
                }
            }
            q.ClearStoredMessages();
        }
        say(
            lines,
            format!("  debug layer {when}: {errors} errors/corruption, {warnings} warnings"),
        );
    }

    fn removed(&self, lines: &mut Vec<String>, when: &str) -> bool {
        // SAFETY: a plain query.
        let r = unsafe { self.device.GetDeviceRemovedReason() };
        if r.is_err() {
            say(lines, format!("  DEVICE REMOVED {when}: {}", hr(&r)));
            return true;
        }
        false
    }
}

fn stats(v: &[f64]) -> (f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    (s[0], s[s.len() / 2], s.iter().sum::<f64>() / s.len() as f64)
}

fn gbps(bytes: usize, ms: f64) -> f64 {
    bytes as f64 / 1e9 / (ms / 1000.0)
}

fn timed(
    lines: &mut Vec<String>,
    gpu: &mut Gpu,
    what: &str,
    bytes: usize,
    record: &dyn Fn(&ID3D12GraphicsCommandList),
) -> Option<f64> {
    let mut wall = Vec::new();
    let mut card = Vec::new();
    let mut rec = Vec::new();
    for i in 0..=RUNS {
        let mut recorded = 0.0;
        let r = gpu.run(|list| {
            let t = Instant::now();
            record(list);
            recorded = t.elapsed().as_secs_f64() * 1000.0;
        });
        match r {
            Ok((w, g)) if i > 0 => {
                wall.push(w);
                rec.push(recorded);
                card.extend(g);
            }
            Ok(_) => {}
            Err(e) => {
                say(
                    lines,
                    format!(
                        "  {what}: run {i} FAILED {:#010x} ({})",
                        e.code().0,
                        e.message().trim()
                    ),
                );
                return None;
            }
        }
    }
    let (wmin, wmed, wavg) = stats(&wall);
    let (rmin, rmed, _) = stats(&rec);
    let mut line = format!(
        "  {what}: {:.1} MB; wall submit->fence min {wmin:.3} / median {wmed:.3} / mean {wavg:.3} ms = {:.2} / {:.2} GB/s (min/median); recording {rmin:.3} / {rmed:.3} ms",
        bytes as f64 / 1e6,
        gbps(bytes, wmin),
        gbps(bytes, wmed)
    );
    if !card.is_empty() {
        let (cmin, cmed, _) = stats(&card);
        line += &format!(
            "; copy-queue timestamps min {cmin:.3} / median {cmed:.3} ms = {:.2} / {:.2} GB/s",
            gbps(bytes, cmin),
            gbps(bytes, cmed)
        );
    }
    say(lines, line);
    Some(wmed)
}

/// The CPU doing today's job for the same pages: copies them into a mapped
/// buffer of `kind` (best and median of the runs, single thread).
fn cpu_copy(
    lines: &mut Vec<String>,
    gpu: &Gpu,
    kind: D3D12_HEAP_TYPE,
    name: &str,
    base: *const u8,
    pages: &[usize],
) {
    let state = if kind == D3D12_HEAP_TYPE_UPLOAD {
        D3D12_RESOURCE_STATE_GENERIC_READ
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    let buf = match gpu.committed(kind, COMMITTED as u64, state) {
        Ok(b) => b,
        Err(e) => {
            say(
                lines,
                format!("  CPU memcpy into {name}: no buffer ({:#010x})", e.code().0),
            );
            return;
        }
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the mapping holds the buffer's bytes until unmapped; the
    // source pages are committed.
    unsafe {
        if buf.Map(0, None, Some(&mut data)).is_err() {
            say(lines, format!("  CPU memcpy into {name}: Map refused"));
            return;
        }
        let to = data.cast::<u8>();
        let mut times = Vec::new();
        for _ in 0..=RUNS {
            let t = Instant::now();
            for &p in pages {
                std::ptr::copy_nonoverlapping(base.add(p * K64), to.add(p * K64), K64);
            }
            times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        buf.Unmap(0, None);
        let (min, med, _) = stats(&times[1..]);
        let bytes = pages.len() * K64;
        say(
            lines,
            format!(
                "  CPU memcpy (1 thread) of the same pages into {name}: min {min:.3} / median {med:.3} ms = {:.2} / {:.2} GB/s",
                gbps(bytes, min),
                gbps(bytes, med)
            ),
        );
    }
}

/// Copies every page of `pages` from `from` into `to` at its own offset
/// (the physical-page-indexed mirror), times it, reads `to` back and
/// compares with `base`. Also the contiguous and 4 KiB references.
fn copy_and_check(
    lines: &mut Vec<String>,
    gpu: &mut Gpu,
    from: &ID3D12Resource,
    base: *mut u8,
    pages: &[usize],
    label: &str,
) -> bool {
    let to = match gpu.committed(
        D3D12_HEAP_TYPE_DEFAULT,
        COMMITTED as u64,
        D3D12_RESOURCE_STATE_COMMON,
    ) {
        Ok(b) => b,
        Err(e) => {
            say(
                lines,
                format!("  {label}: no default buffer ({:#010x})", e.code().0),
            );
            return false;
        }
    };
    let bytes = pages.len() * K64;
    say(
        lines,
        format!(
            "  {label}: {} pages ({} runs if adjacent pages were merged), one CopyBufferRegion each",
            pages.len(),
            runs_of(pages)
        ),
    );
    let scatter = |list: &ID3D12GraphicsCommandList| {
        for &p in pages {
            let o = (p * K64) as u64;
            // SAFETY: both buffers hold the page.
            unsafe { list.CopyBufferRegion(&to, o, from, o, K64 as u64) };
        }
    };
    timed(
        lines,
        gpu,
        &format!("{label} scattered 64 KiB x{}", pages.len()),
        bytes,
        &scatter,
    );
    if gpu.removed(lines, "after the scattered copies") {
        return false;
    }
    timed(
        lines,
        gpu,
        &format!("{label} contiguous 64 MiB x1"),
        64 << 20,
        &|list| {
            // SAFETY: both buffers hold the range.
            unsafe { list.CopyBufferRegion(&to, 0, from, 0, 64 << 20) }
        },
    );
    let small: Vec<u64> = pages
        .iter()
        .flat_map(|&p| (0..4).map(move |k| (p * K64 + k * 4 * 4096) as u64))
        .collect();
    timed(
        lines,
        gpu,
        &format!("{label} scattered 4 KiB x{}", small.len()),
        small.len() * 4096,
        &|list| {
            for &o in &small {
                // SAFETY: both buffers hold the piece.
                unsafe { list.CopyBufferRegion(&to, o, from, o, 4096) };
            }
        },
    );
    gpu.messages(lines, "after timing");
    // Fresh bytes in every picked page (the alias pages through view A,
    // done by the caller before), then one more copy, then compare.
    for &p in pages {
        if !(ALIAS_PAGE..ALIAS_PAGE + ALIAS_PAGES).contains(&p) {
            fill_page(base, p, 0xA5);
        }
    }
    if let Err(e) = gpu.run(scatter) {
        say(
            lines,
            format!("  {label}: final copy FAILED {:#010x}", e.code().0),
        );
        return false;
    }
    let back = match gpu.committed(
        D3D12_HEAP_TYPE_READBACK,
        COMMITTED as u64,
        D3D12_RESOURCE_STATE_COPY_DEST,
    ) {
        Ok(b) => b,
        Err(_) => return false,
    };
    // SAFETY: both buffers hold the range.
    if gpu
        .run(|list| unsafe { list.CopyBufferRegion(&back, 0, &to, 0, COMMITTED as u64) })
        .is_err()
    {
        say(lines, format!("  {label}: readback copy FAILED"));
        return false;
    }
    let mut data = std::ptr::null_mut();
    let mut bad_pages = 0;
    let mut first_bad = None;
    // SAFETY: the readback mapping holds the buffer's bytes; the source
    // pages are committed.
    unsafe {
        if back.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let got = std::slice::from_raw_parts(data.cast::<u8>(), COMMITTED);
        for &p in pages {
            let want = std::slice::from_raw_parts(base.add(p * K64), K64);
            if got[p * K64..(p + 1) * K64] != *want {
                bad_pages += 1;
                first_bad.get_or_insert(p);
            }
        }
        back.Unmap(0, None);
    }
    say(
        lines,
        format!(
            "  {label}: bytes compared after the final copy: {} of {} pages match{}",
            pages.len() - bad_pages,
            pages.len(),
            first_bad.map_or(String::new(), |p| format!(" (first mismatch page {p})"))
        ),
    );
    cpu_copy(
        lines,
        gpu,
        D3D12_HEAP_TYPE_UPLOAD,
        "an UPLOAD buffer",
        base,
        pages,
    );
    let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: a plain query.
    let ok = unsafe {
        gpu.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            (&raw mut o16).cast(),
            size_of_val(&o16) as u32,
        )
    }
    .is_ok();
    if ok && o16.GPUUploadHeapSupported.as_bool() {
        cpu_copy(
            lines,
            gpu,
            D3D12_HEAP_TYPE_GPU_UPLOAD,
            "a GPU_UPLOAD buffer (card memory over the BAR)",
            base,
            pages,
        );
    }
    gpu.messages(lines, "after the check");
    bad_pages == 0
}

/// A view of `n` section pages from `page`, anywhere (`MapViewOfFile3`).
fn view_of(section: *mut c_void, page: usize, n: usize) -> *mut u8 {
    // SAFETY: a view of a section of ours.
    unsafe {
        mem::MapViewOfFile3(
            section,
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            std::ptr::null(),
            (page * K64) as u64,
            n * K64,
            0,
            mem::PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    }
    .Value
    .cast()
}

fn state_of(at: *const u8) -> (u32, u32) {
    let mut info = mem::MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query of our own address.
    unsafe {
        mem::VirtualQuery(
            at.cast(),
            &mut info,
            size_of::<mem::MEMORY_BASIC_INFORMATION>(),
        )
    };
    (info.State, info.Protect)
}

/// Steps 3 and 5 on the opened memory: two more views of the alias pages,
/// written through one; the other guarded read-only while the heap stands;
/// the opened view itself protected; pages beyond the opened part
/// committed through a view of their own.
fn views_and_guards(
    lines: &mut Vec<String>,
    section: *mut c_void,
    base: *mut u8,
    reserved: bool,
) -> (*mut u8, *mut u8) {
    let a = view_of(section, ALIAS_PAGE, ALIAS_PAGES);
    let b = view_of(section, ALIAS_PAGE, ALIAS_PAGES);
    if a.is_null() || b.is_null() {
        say(
            lines,
            format!(
                "  extra views: MapViewOfFile3 FAILED error {}",
                last_error()
            ),
        );
        return (a, b);
    }
    let (state, protect) = state_of(a);
    say(
        lines,
        format!(
            "  extra views A {a:p}, B {b:p} of section pages {ALIAS_PAGE}..{}: view A state {state:#x} protect {protect:#x} as mapped",
            ALIAS_PAGE + ALIAS_PAGES
        ),
    );
    if reserved && state != mem::MEM_COMMIT {
        // SAFETY: a view of a reserved section of ours.
        let ok = !unsafe {
            mem::VirtualAlloc(
                a.cast(),
                ALIAS_PAGES * K64,
                mem::MEM_COMMIT,
                mem::PAGE_READWRITE,
            )
        }
        .is_null();
        let ok_b = !unsafe {
            mem::VirtualAlloc(
                b.cast(),
                ALIAS_PAGES * K64,
                mem::MEM_COMMIT,
                mem::PAGE_READWRITE,
            )
        }
        .is_null();
        say(
            lines,
            format!("  views A/B committed while the heap stands: {ok}/{ok_b}"),
        );
    }
    // Written through A: B and the whole-section view show it.
    for i in 0..ALIAS_PAGES {
        // SAFETY: page i of view A, page ALIAS_PAGE + i of the section.
        let bytes = unsafe { std::slice::from_raw_parts_mut(a.add(i * K64), K64) };
        for (j, x) in bytes.iter_mut().enumerate() {
            *x = pattern(ALIAS_PAGE + i, j, 0x5A);
        }
    }
    // SAFETY: committed views of the same pages.
    let (in_b, in_base) = unsafe {
        (
            std::slice::from_raw_parts(b, ALIAS_PAGES * K64)
                == std::slice::from_raw_parts(a, ALIAS_PAGES * K64),
            std::slice::from_raw_parts(base.add(ALIAS_PAGE * K64), ALIAS_PAGES * K64)
                == std::slice::from_raw_parts(a, ALIAS_PAGES * K64),
        )
    };
    say(
        lines,
        format!(
            "  written through A: B shows it {in_b}, the whole-section view shows it {in_base}"
        ),
    );
    // The guard on another view of opened pages (how `watch` guards).
    let (said, protect, faulted, landed) = guarded_write(a, 2 * K64, 0x77);
    say(
        lines,
        format!(
            "  VirtualProtect(READONLY) on view A (other view of opened pages) while the heap stands: {said}; protect then {protect:#x}; a write faulted {faulted} and landed after the guard was lifted {landed}"
        ),
    );
    // B is its own view: unguarded, it writes without a fault.
    let before = FAULTS.load(Ordering::Acquire);
    let mut old = 0;
    // SAFETY: committed views of ours; should B fault, the handler lifts
    // its guard.
    unsafe {
        mem::VirtualProtect(a.cast(), K64, mem::PAGE_READONLY, &mut old);
        PROBE_LO.store(b as usize, Ordering::Release);
        PROBE_HI.store(b as usize + K64, Ordering::Release);
        std::ptr::write_volatile(b.add(5), 0x66);
        PROBE_LO.store(0, Ordering::Release);
        mem::VirtualProtect(a.cast(), K64, mem::PAGE_READWRITE, &mut old);
    }
    say(
        lines,
        format!(
            "  A guarded, a write through B faulted: {}",
            FAULTS.load(Ordering::Acquire) > before
        ),
    );
    // The opened range itself (the whole-section view).
    let (said, protect, faulted, landed) = guarded_write(
        // SAFETY: inside the committed view.
        unsafe { base.add(300 * K64) },
        K64,
        0x78,
    );
    say(
        lines,
        format!(
            "  VirtualProtect(READONLY) on the opened view itself: {said}; protect then {protect:#x}; write faulted {faulted}, landed {landed}"
        ),
    );
    if LIFT_FAILED.load(Ordering::Acquire) > 0 {
        say(
            lines,
            "  the guard could not be lifted in the handler".to_owned(),
        );
    }
    // Restore the alias page bytes the probes changed.
    for i in 0..ALIAS_PAGES {
        // SAFETY: page i of view A.
        let bytes = unsafe { std::slice::from_raw_parts_mut(a.add(i * K64), K64) };
        for (j, x) in bytes.iter_mut().enumerate() {
            *x = pattern(ALIAS_PAGE + i, j, 0x5A);
        }
    }
    fill_page(base, 300, 0x01);
    // Pages beyond the opened part: a view of their own, committed and
    // written, guarded, while the heap stands.
    let late = view_of(section, LATE_PAGE, LATE_PAGES);
    if late.is_null() {
        say(lines, format!("  late view: FAILED error {}", last_error()));
    } else {
        // SAFETY: a view of a section of ours.
        let ok = reserved.then(|| {
            !unsafe {
                mem::VirtualAlloc(
                    late.cast(),
                    LATE_PAGES * K64,
                    mem::MEM_COMMIT,
                    mem::PAGE_READWRITE,
                )
            }
            .is_null()
        });
        fill_page(late, 0, 0x11);
        let (said, _, faulted, _) = guarded_write(late, K64, 0x79);
        say(
            lines,
            format!(
                "  pages {LATE_PAGE}.. beyond the opened part, own view: committed {ok:?}, written, guarded {said}, write faulted {faulted}"
            ),
        );
        // SAFETY: our view.
        unsafe {
            mem::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: late.cast(),
                },
            )
        };
    }
    (a, b)
}

fn unmap(at: *mut u8) {
    if !at.is_null() {
        // SAFETY: a view of ours.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: at.cast() }) };
    }
}

/// One case: the section made reserved (heap from the committed view's
/// address) or committed (heap from the section).
fn case(lines: &mut Vec<String>, gpu: &mut Gpu, reserved: bool) -> bool {
    let label = if reserved {
        "SEC_RESERVE"
    } else {
        "SEC_COMMIT"
    };
    say(
        lines,
        format!(
            "== {label} section of {} MiB, {} MiB committed ==",
            SECTION >> 20,
            COMMITTED >> 20
        ),
    );
    let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    let flags = mem::PAGE_READWRITE
        | if reserved {
            mem::SEC_RESERVE
        } else {
            mem::SEC_COMMIT
        };
    // SAFETY: a pagefile-backed section of our own.
    let section = unsafe {
        mem::CreateFileMappingW(
            invalid,
            std::ptr::null(),
            flags,
            0,
            SECTION as u32,
            std::ptr::null(),
        )
    };
    if section.is_null() {
        say(
            lines,
            format!("  CreateFileMapping FAILED error {}", last_error()),
        );
        return false;
    }
    // SAFETY: the whole of our section (as `xmem`'s window).
    let base: *mut u8 = unsafe { mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, SECTION) }
        .Value
        .cast();
    let mut ok = false;
    if base.is_null() {
        say(
            lines,
            format!("  whole-section view FAILED error {}", last_error()),
        );
    } else {
        if reserved {
            // SAFETY: the first 96 MiB of a view of our reserved section.
            let c = !unsafe {
                mem::VirtualAlloc(base.cast(), COMMITTED, mem::MEM_COMMIT, mem::PAGE_READWRITE)
            }
            .is_null();
            say(
                lines,
                format!("  view {base:p}; 96 MiB committed through it: {c}"),
            );
        }
        for p in 0..COMMITTED / K64 {
            fill_page(base, p, 0x3C);
        }
        let ws0 = working_set_mb();
        let t = Instant::now();
        let (heap, how) = if reserved {
            // SAFETY: a committed part of our view.
            let r: windows::core::Result<ID3D12Heap> =
                gpu.device.cast::<ID3D12Device13>().and_then(|d| unsafe {
                    d.OpenExistingHeapFromAddress1(base as *const c_void, COMMITTED)
                });
            (r, "OpenExistingHeapFromAddress1 over the committed view")
        } else {
            // SAFETY: our committed section's handle.
            let r: windows::core::Result<ID3D12Heap> = gpu
                .device
                .cast::<ID3D12Device3>()
                .and_then(|d| unsafe { d.OpenExistingHeapFromFileMapping(HANDLE(section)) });
            (r, "OpenExistingHeapFromFileMapping")
        };
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        say(
            lines,
            format!(
                "  {how}: {} in {ms:.2} ms, working set {ws0} -> {} MB",
                hr(&heap),
                working_set_mb()
            ),
        );
        if reserved {
            // SAFETY: our section's handle.
            let r: windows::core::Result<ID3D12Heap> = gpu
                .device
                .cast::<ID3D12Device3>()
                .and_then(|d| unsafe { d.OpenExistingHeapFromFileMapping(HANDLE(section)) });
            say(
                lines,
                format!(
                    "  (OpenExistingHeapFromFileMapping on this reserved section: {})",
                    hr(&r)
                ),
            );
        } else {
            // SAFETY: a committed part of our view.
            let r: windows::core::Result<ID3D12Heap> =
                gpu.device.cast::<ID3D12Device13>().and_then(|d| unsafe {
                    d.OpenExistingHeapFromAddress1(base as *const c_void, COMMITTED)
                });
            say(
                lines,
                format!(
                    "  (OpenExistingHeapFromAddress1 over this committed section's view: {})",
                    hr(&r)
                ),
            );
        }
        gpu.messages(lines, "after opening");
        if let Ok(heap) = &heap {
            // SAFETY: a plain query.
            let d = unsafe { heap.GetDesc() };
            say(
                lines,
                format!(
                    "  heap: {} MB, type {}, cpu page {}, pool {}, flags {:#x}, align {}",
                    d.SizeInBytes >> 20,
                    d.Properties.Type.0,
                    d.Properties.CPUPageProperty.0,
                    d.Properties.MemoryPoolPreference.0,
                    d.Flags.0,
                    d.Alignment
                ),
            );
            let mut placed: Option<ID3D12Resource> = None;
            // SAFETY: a buffer inside the live heap.
            let r = unsafe {
                gpu.device.CreatePlacedResource(
                    heap,
                    0,
                    &buffer_desc(COMMITTED as u64, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut placed,
                )
            };
            say(lines, format!("  buffer of 96 MiB placed at 0: {}", hr(&r)));
            if let Some(from) = placed {
                let (a, b) = views_and_guards(lines, section, base, reserved);
                gpu.messages(lines, "after the views");
                if !gpu.removed(lines, "after the views") {
                    let pages = scattered(SCATTERED, COMMITTED / K64);
                    // View A read-only through the copies: the card reads
                    // through the heap regardless.
                    let mut old = 0;
                    // SAFETY: our view.
                    let guarded = !a.is_null()
                        && unsafe {
                            mem::VirtualProtect(
                                a.cast(),
                                ALIAS_PAGES * K64,
                                mem::PAGE_READONLY,
                                &mut old,
                            )
                        } != 0;
                    say(
                        lines,
                        format!("  view A guarded read-only for the copies: {guarded}"),
                    );
                    ok = copy_and_check(lines, gpu, &from, base, &pages, label);
                    if !a.is_null() {
                        // SAFETY: our view.
                        unsafe {
                            mem::VirtualProtect(
                                a.cast(),
                                ALIAS_PAGES * K64,
                                mem::PAGE_READWRITE,
                                &mut old,
                            )
                        };
                    }
                }
                drop(from);
                unmap(a);
                unmap(b);
            }
        }
        drop(heap);
        // After the heap: the opened view itself protects again.
        let mut old = 0;
        // SAFETY: our committed view.
        let after = unsafe {
            mem::VirtualProtect(
                base.add(300 * K64).cast(),
                K64,
                mem::PAGE_READONLY,
                &mut old,
            )
        } != 0;
        let err = if after { 0 } else { last_error() };
        // SAFETY: as above.
        unsafe {
            mem::VirtualProtect(
                base.add(300 * K64).cast(),
                K64,
                mem::PAGE_READWRITE,
                &mut old,
            )
        };
        say(
            lines,
            format!("  heap released: VirtualProtect on the opened view now {after} (error {err})"),
        );
        unmap(base);
    }
    // SAFETY: our section.
    unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
    gpu.removed(lines, "at the end");
    ok
}

#[test]
#[ignore = "feasibility measurement; run by hand with --ignored"]
fn pagemirror_feasibility() {
    let hw = std::env::var("VICTORY_PAGEMIRROR_ADAPTER").is_ok_and(|v| v.trim() == "hw");
    let debug = std::env::var("VICTORY_PAGEMIRROR_DEBUG").is_ok_and(|v| v.trim() == "1");
    let mut lines = Vec::new();
    let mut gpu = match Gpu::new(&mut lines, hw, debug) {
        Ok(g) => g,
        Err(e) => {
            println!("no device: {:#010x} ({})", e.code().0, e.message().trim());
            return;
        }
    };
    let mut existing = D3D12_FEATURE_DATA_EXISTING_HEAPS::default();
    // SAFETY: a plain query.
    let asked = unsafe {
        gpu.device.CheckFeatureSupport(
            D3D12_FEATURE_EXISTING_HEAPS,
            (&raw mut existing).cast(),
            size_of_val(&existing) as u32,
        )
    };
    say(
        &mut lines,
        format!(
            "EXISTING_HEAPS: query {}, supported {}",
            hr(&asked),
            existing.Supported.as_bool()
        ),
    );
    if !existing.Supported.as_bool() {
        return;
    }
    // SAFETY: the handler only acts on the probe's own range.
    let handler = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(
            1,
            Some(on_fault),
        )
    };
    let reserved = case(&mut lines, &mut gpu, true);
    let committed = case(&mut lines, &mut gpu, false);
    // SAFETY: ours.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RemoveVectoredExceptionHandler(handler)
    };
    gpu.messages(&mut lines, "at the end");
    say(
        &mut lines,
        format!(
            "RESULT: SEC_RESERVE bytes correct {reserved}, SEC_COMMIT bytes correct {committed}"
        ),
    );
    assert!(
        reserved && committed,
        "a copy did not show the section's bytes"
    );
}
