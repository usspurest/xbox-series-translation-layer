//! What the title is told of its memory, and how much of it there is.
//!
//! The title asks in two places (its imports, 2026-11-27):
//! - `xmem!XMemGetWorkingSetStatistics`: its limit and its use;
//! - `GlobalMemoryStatusEx` (an API set the host would serve): on the console
//!   that is the title's memory too, not the machine's.
//!
//! Neither used to say the title's own figure. The first answered all our
//! process had committed (8.2-8.4 GB at the first ask on Series S against a
//! limit of 7,776 MiB: the title's own pages, and beside them every host copy,
//! staging block and driver allocation of ours); the second passed the
//! host's answer through (31 GB of RAM, a gigabyte or two of it free in
//! play). A title that budgets its streaming from either believes it is out
//! of memory. Distant textures stay black for want of their memory while
//! driving (thousands of slots "waiting for their memory"); whether this is
//! why is not known.
//!
//! The answer now is what the console counts: the physical pages the title
//! holds (a page counts from its allocation, as on the console, whether or
//! not the host has committed it yet), the memory its reservations (by
//! `XMemVirtualAlloc` and by the host's `VirtualAlloc`) have committed, what
//! `XMemAllocDefault` gave from our heap, and its loaded image.
//! `VICTORY_TITLE_USED=committed` counts only the physical pages the host has
//! committed (smaller: a page is committed when first mapped or written);
//! `=process` gives both old answers back (against the console's own limit);
//! `=low` or `=<n>%` tells it that share of its limit whatever it uses (a
//! lever: does the title stream more when it believes it has room?).
//!
//! What the title is told it has free is never more than the PC can still
//! commit, less `VICTORY_TITLE_MARGIN_MB` (512; `off`: no such bound): its
//! use is raised to match ([`answer`]). The PC had under a gigabyte of commit
//! left in play; a title or middleware that sized a pool from a free figure
//! the PC cannot back would commit past the PC's limit and fail there. Not
//! for `=process` (that answer is pessimistic anyway) nor for a forced one.
//! shortcut: the title's thread stacks and its C runtime's heap (that import
//! goes to the host) are not counted; the answer is low by that much, and
//! the bound above is what keeps that from promising memory there is not.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::SystemInformation::{
    GlobalMemoryStatusEx as host_status, MEMORYSTATUSEX,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use victory_gpu::console::Console;

const MIB: usize = 1 << 20;

/// Bytes of physical pages the title holds: allocated and not freed.
pub(super) static PAGES_HELD: AtomicUsize = AtomicUsize::new(0);
/// Of them, the bytes the host has committed (`Section::committed`).
pub(super) static PAGES_COMMITTED: AtomicUsize = AtomicUsize::new(0);
/// Bytes `XMemAllocDefault` gave from our heap and that are not freed.
pub(super) static HEAP_HELD: AtomicUsize = AtomicUsize::new(0);

/// The title's own reservations, by `XMemVirtualAlloc` and by the host's
/// `VirtualAlloc` (not the placeholders its physical pages are mapped
/// into): start and bytes.
static REGIONS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

pub(super) fn reserved(at: usize, size: usize) {
    REGIONS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, size);
}

pub(super) fn released(at: usize) {
    REGIONS.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
}

/// What is counted as the title's use (`VICTORY_TITLE_USED`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Counted {
    /// Its pages as allocated, its committed reservations, its heap, its
    /// image.
    Title,
    /// The same with its pages as the host committed them.
    Committed,
    /// All the process has committed, against the console's own limit; the
    /// host's own answer to `GlobalMemoryStatusEx` (both as before).
    Process,
    /// That share of its limit, in percent, whatever it uses (`=low`: 50).
    Forced(u8),
}

pub(super) fn parse_counted(text: Option<&str>) -> Counted {
    match text.map(str::trim) {
        Some("process") => Counted::Process,
        Some("committed") => Counted::Committed,
        Some("low") => Counted::Forced(50),
        Some(t) => match t.strip_suffix('%').and_then(|n| n.trim().parse::<u8>().ok()) {
            Some(n) if n <= 100 => Counted::Forced(n),
            _ => Counted::Title,
        },
        None => Counted::Title,
    }
}

pub(super) fn counted() -> Counted {
    static C: std::sync::OnceLock<Counted> = std::sync::OnceLock::new();
    *C.get_or_init(|| parse_counted(std::env::var("VICTORY_TITLE_USED").ok().as_deref()))
}

/// The commit kept back from what the title is told it has free
/// (`VICTORY_TITLE_MARGIN_MB`, 512; `off`: no bound by the PC's commit).
pub(super) fn parse_margin(text: Option<&str>) -> Option<usize> {
    match text.map(str::trim) {
        Some("off") => None,
        Some(t) => Some(t.parse::<usize>().map_or(512 * MIB, |mb| mb.saturating_mul(MIB))),
        None => Some(512 * MIB),
    }
}

pub(super) fn margin() -> Option<usize> {
    static M: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *M.get_or_init(|| parse_margin(std::env::var("VICTORY_TITLE_MARGIN_MB").ok().as_deref()))
}

/// The parts of what the title uses, in bytes, and what the PC can still
/// commit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Parts {
    pub pages: usize,
    pub pages_committed: usize,
    pub reserved_committed: usize,
    pub heap: usize,
    /// The title's main image as loaded (`SizeOfImage`).
    pub image: usize,
    pub process: usize,
    /// What the process can still commit (the host's `ullAvailPageFile`).
    pub room: usize,
}

impl Parts {
    /// The use counted, before any bound ([`answer`]).
    pub(super) fn used(&self, counted: Counted, limit: usize) -> usize {
        match counted {
            Counted::Title => self.pages + self.reserved_committed + self.heap + self.image,
            Counted::Committed => self.pages_committed + self.reserved_committed + self.heap + self.image,
            Counted::Process => self.process,
            Counted::Forced(percent) => (limit as u128 * u128::from(percent) / 100) as usize,
        }
    }
}

/// An answer: the use told, the use counted, and whether the PC's commit
/// raised the one to the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Told {
    pub used: usize,
    pub counted: usize,
    pub raised: bool,
}

/// The use to tell against `limit`: what is counted, raised so that what
/// the title is told it has free is no more than the PC can still commit
/// less `margin` (for its own counts only: not `Process`, not `Forced`).
pub(super) fn answer(parts: &Parts, counted: Counted, limit: usize, margin: Option<usize>) -> Told {
    let used = parts.used(counted, limit);
    let bounded = matches!(counted, Counted::Title | Counted::Committed);
    if let (true, Some(margin)) = (bounded, margin) {
        let floor = limit.saturating_sub(parts.room.saturating_sub(margin));
        if floor > used {
            return Told { used: floor, counted: used, raised: true };
        }
    }
    Told { used, counted: used, raised: false }
}

fn process_commit() -> usize {
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    counters.PagefileUsage
}

/// The host's own `GlobalMemoryStatusEx`.
fn host_memory() -> Option<MEMORYSTATUSEX> {
    // SAFETY: plain data; zero is a valid value.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    (unsafe { host_status(&mut m) } != 0).then_some(m)
}

/// Bytes committed in the reservation `[base, base + size)`, as far as it is
/// still the one made there.
fn committed_in(base: usize, size: usize) -> usize {
    let mut bytes = 0;
    let mut at = base;
    while at < base + size {
        // SAFETY: plain data; zero is a valid value.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        // Freed meanwhile, or another allocation there now.
        if got == 0 || info.AllocationBase as usize != base || info.RegionSize == 0 {
            break;
        }
        let end = (info.BaseAddress as usize + info.RegionSize).min(base + size);
        if info.State == MEM_COMMIT {
            bytes += end.saturating_sub(at);
        }
        at = end;
    }
    bytes
}

/// Bytes the title's reservations have committed: a walk of each with
/// `VirtualQuery`, kept for a quarter of a second (a title may ask every
/// frame).
fn reserved_committed() -> usize {
    static KEPT: Mutex<Option<(u64, usize)>> = Mutex::new(None);
    let now = now_ms();
    if let Some((at, bytes)) = *KEPT.lock().unwrap_or_else(|e| e.into_inner())
        && now.saturating_sub(at) < 250
    {
        return bytes;
    }
    let regions: Vec<(usize, usize)> =
        REGIONS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(&a, &s)| (a, s)).collect();
    let bytes = regions.into_iter().map(|(base, size)| committed_in(base, size)).sum();
    *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = Some((now, bytes));
    bytes
}

/// `SizeOfImage` of the PE image mapped at `base`, read from its headers if
/// they are there and readable; else 0.
fn size_of_image(base: usize) -> usize {
    let readable = |at: usize, len: usize| {
        // SAFETY: plain data; zero is a valid value.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        const READABLE: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
        got != 0
            && info.State == MEM_COMMIT
            && info.Protect & READABLE != 0
            && info.Protect & 0x100 == 0
            && at + len <= info.BaseAddress as usize + info.RegionSize
    };
    if base == 0 || !readable(base, 0x40) {
        return 0;
    }
    // SAFETY: checked readable above.
    let (mz, lfanew) = unsafe { ((base as *const u16).read_unaligned(), ((base + 0x3c) as *const u32).read_unaligned()) };
    let nt = base + lfanew as usize;
    if mz != 0x5a4d || lfanew > 0x1000 || !readable(nt, 0x54) {
        return 0;
    }
    // SAFETY: checked readable above. Signature, then the file header (20
    // bytes); `SizeOfImage` is 56 bytes into the optional header.
    let (pe, size) = unsafe { ((nt as *const u32).read_unaligned(), ((nt + 24 + 56) as *const u32).read_unaligned()) };
    if pe != 0x4550 { 0 } else { size as usize }
}

/// The title's main image as loaded, once it is known.
fn image() -> usize {
    static SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&size) = SIZE.get() {
        return size;
    }
    match crate::runtime::main_image() {
        Some(base) => *SIZE.get_or_init(|| size_of_image(base)),
        None => 0,
    }
}

pub(super) fn parts() -> Parts {
    Parts {
        pages: PAGES_HELD.load(Ordering::Relaxed),
        pages_committed: PAGES_COMMITTED.load(Ordering::Relaxed),
        reserved_committed: reserved_committed(),
        heap: HEAP_HELD.load(Ordering::Relaxed),
        image: image(),
        process: process_commit(),
        room: host_memory().map_or(usize::MAX, |m| m.ullAvailPageFile as usize),
    }
}

/// The title's limit and its GPU-optimal part, in bytes, less what it handed
/// to the system.
///
/// With its heaps given their Series X sizes on Series S
/// (`VICTORY_X_HEAPS`, `victory_loader::x_heaps`) the limit is Series X's
/// too, 13,824 MiB: the heaps alone are 13,312 MiB then (8,572 on Series S),
/// so against Series S's 7,776 MiB the title would always read over its
/// budget. The PC has the memory. The GPU-optimal part stays Series S's (none):
/// the title reads Series S as one range, and the rest of it stays Series S.
/// `Process` (the old answer) keeps the console's own limit, as before.
pub(super) fn limits(console: Console, x_heaps: bool, counted: Counted, transferred: usize) -> (usize, usize) {
    let (gpu_optimal, _) = console.title_memory();
    let sized_by = if x_heaps && counted != Counted::Process { Console::SeriesX } else { console };
    let (x_optimal, standard) = sized_by.title_memory();
    ((x_optimal + standard).saturating_sub(transferred), gpu_optimal)
}

/// Where an answer stands against the limit: under, near (90 % or more),
/// over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Standing {
    Under,
    Near,
    Over,
}

pub(super) fn standing(used: usize, limit: usize) -> Standing {
    if used > limit {
        Standing::Over
    } else if used as u128 * 100 >= limit as u128 * 90 {
        Standing::Near
    } else {
        Standing::Under
    }
}

/// Which question the title asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ask {
    WorkingSet,
    Status,
}

/// The asks of one kind in one window of time: how many, the least and
/// most use answered, how many answers were near or over the limit, and
/// what was measured.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Window {
    pub began_ms: u64,
    pub asks: u64,
    pub least: usize,
    pub most: usize,
    pub near: u64,
    pub over: u64,
    pub limit: usize,
    pub raised: u64,
    pub measure: &'static str,
}

/// How often the asks are summed up ([`Window::take`]).
pub(super) const WINDOW_MS: u64 = 10_000;

impl Window {
    const EMPTY: Window =
        Window { began_ms: 0, asks: 0, least: 0, most: 0, near: 0, over: 0, limit: 0, raised: 0, measure: "" };

    /// Notes an ask at `now_ms`.
    pub(super) fn note(&mut self, now_ms: u64, measure: &'static str, told: &Told, limit: usize) {
        if self.asks == 0 {
            *self = Window { began_ms: now_ms, least: told.used, ..Window::EMPTY };
        }
        self.asks += 1;
        self.least = self.least.min(told.used);
        self.most = self.most.max(told.used);
        self.limit = limit;
        self.measure = measure;
        self.raised += u64::from(told.raised);
        match standing(told.used, limit) {
            Standing::Near => self.near += 1,
            Standing::Over => self.over += 1,
            Standing::Under => {}
        }
    }

    /// The window so far, if it has asks; a new one begins with the next.
    pub(super) fn take(&mut self) -> Option<Window> {
        (self.asks > 0).then(|| std::mem::replace(self, Window::EMPTY))
    }
}

/// At most one line per `gap_ms`: whether one is due now, and how many were
/// held back since the last.
#[derive(Debug, Default)]
pub(super) struct Every {
    last_ms: Option<u64>,
    held: u64,
}

impl Every {
    pub(super) const fn new() -> Every {
        Every { last_ms: None, held: 0 }
    }

    pub(super) fn due(&mut self, now_ms: u64, gap_ms: u64) -> Option<u64> {
        match self.last_ms {
            Some(last) if now_ms.saturating_sub(last) < gap_ms => {
                self.held += 1;
                None
            }
            _ => {
                self.last_ms = Some(now_ms);
                Some(std::mem::take(&mut self.held))
            }
        }
    }
}

fn now_ms() -> u64 {
    static BEGAN: std::sync::LazyLock<std::time::Instant> = std::sync::LazyLock::new(std::time::Instant::now);
    BEGAN.elapsed().as_millis() as u64
}

/// The open window of each kind of ask.
static WINDOWS: [Mutex<Window>; 2] = [const { Mutex::new(Window::EMPTY) }; 2];
static NEAR_LINES: Mutex<Every> = Mutex::new(Every::new());
static RAISED_LINES: Mutex<Every> = Mutex::new(Every::new());
/// Asks since the start, of each kind.
static ASKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// When the last ask came ([`now_ms`]).
static LAST_ASK_MS: AtomicU64 = AtomicU64::new(0);

fn name(ask: Ask) -> &'static str {
    match ask {
        Ask::WorkingSet => "XMemGetWorkingSetStatistics",
        Ask::Status => "GlobalMemoryStatusEx",
    }
}

pub(super) fn counted_name(counted: Counted) -> &'static str {
    match counted {
        Counted::Title => "its pages as allocated + its reservations committed + its heap + its image",
        Counted::Committed => {
            "its pages as committed + its reservations committed + its heap + its image (VICTORY_TITLE_USED=committed)"
        }
        Counted::Process => "all the process has committed (VICTORY_TITLE_USED=process)",
        Counted::Forced(_) => "a share of its limit whatever it uses, forced (VICTORY_TITLE_USED=low or =<n>%)",
    }
}

/// What the host's own answer measures (`VICTORY_TITLE_STATUS=host`).
const PC_MEASURE: &str = "the PC's RAM in use, the host's own answer (VICTORY_TITLE_STATUS=host or VICTORY_TITLE_USED=process)";

/// Every [`WINDOW_MS`], from the first ask on: the asks of each kind in that
/// time, and the asks since the start with how long ago the last was, also
/// once the title stops asking (on the first quiet turn, then each minute).
fn sum_up_every_ten_seconds() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("victory title memory asks".into()).spawn(|| {
        let mut quiet = 0u64;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(WINDOW_MS));
            let now = now_ms();
            let since = || {
                format!(
                    "since the start {} XMemGetWorkingSetStatistics and {} GlobalMemoryStatusEx asks, the last {:.1} s ago",
                    ASKED[0].load(Ordering::Relaxed),
                    ASKED[1].load(Ordering::Relaxed),
                    now.saturating_sub(LAST_ASK_MS.load(Ordering::Relaxed)) as f64 / 1000.0
                )
            };
            let mut any = false;
            for ask in [Ask::WorkingSet, Ask::Status] {
                let Some(w) = WINDOWS[ask as usize].lock().unwrap_or_else(|e| e.into_inner()).take() else {
                    continue;
                };
                any = true;
                tracing::info!(
                    "the title asked {} how much memory it uses {} times in {:.1} s: told {}-{} MB of a limit of {} MB, \
                     {} answers near (90 %) and {} over it, {} raised to what the PC can still commit; told {}; {}",
                    name(ask),
                    w.asks,
                    now.saturating_sub(w.began_ms) as f64 / 1000.0,
                    w.least / MIB,
                    w.most / MIB,
                    w.limit / MIB,
                    w.near,
                    w.over,
                    w.raised,
                    w.measure,
                    since()
                );
            }
            if any {
                quiet = 0;
            } else {
                if quiet.is_multiple_of(6) {
                    tracing::info!(
                        "the title has not asked how much memory it uses for {} s; {}",
                        (quiet + 1) * WINDOW_MS / 1000,
                        since()
                    );
                }
                quiet += 1;
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no thread to sum up the title's memory asks");
    }
}

/// Logs what the title was told: the first ask of each kind, answers near
/// or over the limit (a line a second at most), answers raised to what the
/// PC can commit (likewise), and every ten seconds how many asks there were
/// and the least and most use told ([`sum_up_every_ten_seconds`]).
pub(super) fn told(ask: Ask, which: u32, measure: &'static str, told: &Told, limit: usize, parts: &Parts) {
    let now = now_ms();
    let n = ASKED[ask as usize].fetch_add(1, Ordering::Relaxed) + 1;
    LAST_ASK_MS.store(now, Ordering::Relaxed);
    sum_up_every_ten_seconds();
    let used = told.used;
    let room_mb = if parts.room == usize::MAX { -1 } else { (parts.room / MIB) as i64 };
    if n == 1 {
        tracing::info!(
            ask = name(ask),
            which,
            limit_mb = limit / MIB,
            used_mb = used / MIB,
            counted_mb = told.counted / MIB,
            pages_mb = parts.pages / MIB,
            pages_committed_mb = parts.pages_committed / MIB,
            reserved_committed_mb = parts.reserved_committed / MIB,
            heap_mb = parts.heap / MIB,
            image_mb = parts.image / MIB,
            process_mb = parts.process / MIB,
            pc_commit_left_mb = room_mb,
            margin_mb = margin().map_or(-1, |m| (m / MIB) as i64),
            x_heaps = victory_loader::x_heaps(),
            "the title asks how much memory it uses (first ask; told {measure})"
        );
    }
    // The console refuses physical pages past the limit: if the title holds
    // more, the limit or what is counted is not the console's.
    if measure != PC_MEASURE && parts.pages > limit {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                pages_mb = parts.pages / MIB,
                limit_mb = limit / MIB,
                x_heaps = victory_loader::x_heaps(),
                "the title holds more physical pages than its limit, which the console would have refused: the limit \
                 or what is counted is not the console's (an answer by its own use reads over its limit)"
            );
        });
    }
    if told.raised {
        let due = RAISED_LINES.lock().unwrap_or_else(|e| e.into_inner()).due(now, 1000);
        if let Some(held) = due {
            tracing::info!(
                ask = name(ask),
                counted_mb = told.counted / MIB,
                used_mb = used / MIB,
                limit_mb = limit / MIB,
                pc_commit_left_mb = room_mb,
                margin_mb = margin().map_or(0, |m| m / MIB),
                "the title's use is told higher than counted: it is told no more free than the PC can still commit \
                 less VICTORY_TITLE_MARGIN_MB ({held} more such answers since the last line)"
            );
        }
    }
    let state = standing(used, limit);
    if state != Standing::Under {
        let due = NEAR_LINES.lock().unwrap_or_else(|e| e.into_inner()).due(now, 1000);
        if let Some(held) = due {
            tracing::info!(
                ask = name(ask),
                used_mb = used / MIB,
                limit_mb = limit / MIB,
                pages_mb = parts.pages / MIB,
                pages_committed_mb = parts.pages_committed / MIB,
                reserved_committed_mb = parts.reserved_committed / MIB,
                heap_mb = parts.heap / MIB,
                process_mb = parts.process / MIB,
                pc_commit_left_mb = room_mb,
                "the title is told its memory is {} its limit, by {measure} ({held} more such answers since the last line)",
                if state == Standing::Over { "over" } else { "near (90 %)" }
            );
        }
    }
    WINDOWS[ask as usize].lock().unwrap_or_else(|e| e.into_inner()).note(now, measure, told, limit);
}

/// The console's answer: the title's limit as all of memory, what it does
/// not use of it as what is free; no page file (the commit limit is the
/// limit). The address space is the host's, as it really is.
pub(super) fn console_status(host: &MEMORYSTATUSEX, limit: usize, used: usize) -> MEMORYSTATUSEX {
    let limit = limit as u64;
    let free = limit.saturating_sub(used as u64);
    MEMORYSTATUSEX {
        dwMemoryLoad: if limit == 0 { 100 } else { ((limit - free) * 100 / limit) as u32 },
        ullTotalPhys: limit,
        ullAvailPhys: free,
        ullTotalPageFile: limit,
        ullAvailPageFile: free,
        ..*host
    }
}

/// Whether `GlobalMemoryStatusEx` passes the host's answer on
/// (`VICTORY_TITLE_STATUS=host`, or `VICTORY_TITLE_USED=process`).
fn host_answer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        counted() == Counted::Process || std::env::var("VICTORY_TITLE_STATUS").is_ok_and(|v| v.trim() == "host")
    })
}

/// The title's `GlobalMemoryStatusEx`: on the console it describes the
/// title's memory ([`console_status`]); the host's would describe the PC.
pub extern "system" fn GlobalMemoryStatusEx(out: *mut MEMORYSTATUSEX) -> BOOL {
    // The host checks the structure and its length, and fills the address
    // space's figures.
    // SAFETY: the title's own argument.
    if unsafe { host_status(out) } == 0 {
        return 0;
    }
    // SAFETY: the host filled it: a valid, writable structure.
    let host = unsafe { out.read() };
    let mut parts = parts();
    // (What the process can commit, as the host just said.)
    parts.room = host.ullAvailPageFile as usize;
    if host_answer() {
        // What the title was really told: the PC's RAM.
        let total = host.ullTotalPhys as usize;
        let used = total.saturating_sub(host.ullAvailPhys as usize);
        told(Ask::Status, 0, PC_MEASURE, &Told { used, counted: used, raised: false }, total, &parts);
        return 1;
    }
    let (limit, _) = super::title_limits();
    let counted = counted();
    let answer = answer(&parts, counted, limit, margin());
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            host_total_mb = host.ullTotalPhys >> 20,
            host_free_mb = host.ullAvailPhys >> 20,
            host_commit_left_mb = host.ullAvailPageFile >> 20,
            total_mb = limit / MIB,
            free_mb = limit.saturating_sub(answer.used) / MIB,
            "GlobalMemoryStatusEx: the title is told its own memory, not the PC's (VICTORY_TITLE_STATUS=host: the PC's)"
        );
    });
    // SAFETY: as above.
    unsafe { out.write(console_status(&host, limit, answer.used)) };
    told(Ask::Status, 0, counted_name(counted), &answer, limit, &parts);
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    #[test]
    fn the_switch_picks_what_is_counted() {
        assert_eq!(parse_counted(None), Counted::Title);
        assert_eq!(parse_counted(Some("")), Counted::Title);
        assert_eq!(parse_counted(Some("process")), Counted::Process);
        assert_eq!(parse_counted(Some(" committed ")), Counted::Committed);
        assert_eq!(parse_counted(Some("anything")), Counted::Title);
        assert_eq!(parse_counted(Some("low")), Counted::Forced(50));
        assert_eq!(parse_counted(Some("30%")), Counted::Forced(30));
        assert_eq!(parse_counted(Some(" 0 % ")), Counted::Forced(0));
        assert_eq!(parse_counted(Some("100%")), Counted::Forced(100));
        assert_eq!(parse_counted(Some("101%")), Counted::Title);
        assert_eq!(parse_counted(Some("%")), Counted::Title);
    }

    #[test]
    fn the_margin_switch() {
        assert_eq!(parse_margin(None), Some(512 * MIB));
        assert_eq!(parse_margin(Some(" off ")), None);
        assert_eq!(parse_margin(Some("1024")), Some(GIB));
        assert_eq!(parse_margin(Some("0")), Some(0));
        assert_eq!(parse_margin(Some("lots")), Some(512 * MIB));
    }

    #[test]
    fn use_is_the_title_s_own_unless_asked() {
        let p = Parts {
            pages: 6 * GIB,
            pages_committed: 2 * GIB,
            reserved_committed: GIB,
            heap: 3 * MIB,
            image: 100 * MIB,
            process: 9 * GIB,
            room: usize::MAX,
        };
        assert_eq!(p.used(Counted::Title, 8 * GIB), 7 * GIB + 103 * MIB);
        assert_eq!(p.used(Counted::Committed, 8 * GIB), 3 * GIB + 103 * MIB);
        assert_eq!(p.used(Counted::Process, 8 * GIB), 9 * GIB);
        assert_eq!(p.used(Counted::Forced(50), 8 * GIB), 4 * GIB);
        assert_eq!(p.used(Counted::Forced(0), 8 * GIB), 0);
    }

    #[test]
    fn what_is_told_free_is_never_more_than_the_pc_can_commit() {
        let p = Parts { pages: 4 * GIB, room: 3 * GIB / 2, ..Parts::default() };
        let margin = Some(512 * MIB);
        // 4 of 13 GiB counted, but the PC has 1.5 GiB of commit, 1 past the
        // margin: told 12 used, 1 free.
        let t = answer(&p, Counted::Title, 13 * GIB, margin);
        assert_eq!(t, Told { used: 12 * GIB, counted: 4 * GIB, raised: true });
        assert_eq!(answer(&p, Counted::Committed, 13 * GIB, margin).used, 12 * GIB);
        // The PC has room: as counted.
        let roomy = Parts { room: 20 * GIB, ..p };
        assert_eq!(answer(&roomy, Counted::Title, 13 * GIB, margin), Told { used: 4 * GIB, counted: 4 * GIB, raised: false });
        // Less commit left than the margin: told all of it used.
        let none = Parts { room: 100 * MIB, ..p };
        assert_eq!(answer(&none, Counted::Title, 13 * GIB, margin).used, 13 * GIB);
        // Not bounded: off, the old answer, a forced one.
        assert_eq!(answer(&p, Counted::Title, 13 * GIB, None).used, 4 * GIB);
        let process = Parts { process: 8 * GIB, ..p };
        assert_eq!(answer(&process, Counted::Process, 13 * GIB, margin), Told { used: 8 * GIB, counted: 8 * GIB, raised: false });
        assert_eq!(answer(&p, Counted::Forced(50), 13 * GIB, margin).used, 13 * GIB / 2);
        // Counted over the limit already: no lower.
        let over = Parts { pages: 14 * GIB, ..p };
        assert_eq!(answer(&over, Counted::Title, 13 * GIB, margin), Told { used: 14 * GIB, counted: 14 * GIB, raised: false });
    }

    #[test]
    fn the_limit_follows_the_heaps() {
        let x = 10 * GIB + 7 * GIB / 2;
        let t = Counted::Title;
        // Series S alone: its one range, nothing GPU-optimal.
        assert_eq!(limits(Console::SeriesS, false, t, 0), (7_776 * MIB, 0));
        // Series S with Series X heaps: Series X's limit, still one range.
        assert_eq!(limits(Console::SeriesS, true, t, 0), (x, 0));
        assert_eq!(limits(Console::SeriesS, true, Counted::Forced(50), 0), (x, 0));
        assert_eq!(limits(Console::SeriesX, false, t, 0), (x, 10 * GIB));
        assert_eq!(limits(Console::SeriesX, true, t, 128 * MIB), (x - 128 * MIB, 10 * GIB));
        assert_eq!(limits(Console::SeriesS, false, t, 8 * GIB).0, 0, "never below nothing");
    }

    #[test]
    fn the_old_answer_keeps_the_console_s_own_limit() {
        let p = Counted::Process;
        assert_eq!(limits(Console::SeriesS, true, p, 0), (7_776 * MIB, 0));
        assert_eq!(limits(Console::SeriesS, false, p, 0), (7_776 * MIB, 0));
        assert_eq!(limits(Console::SeriesS, true, p, 128 * MIB), (7_648 * MIB, 0));
        let x = 10 * GIB + 7 * GIB / 2;
        assert_eq!(limits(Console::SeriesX, true, p, 0), (x, 10 * GIB));
    }

    #[test]
    fn standing_against_the_limit() {
        assert_eq!(standing(89, 100), Standing::Under);
        assert_eq!(standing(90, 100), Standing::Near);
        assert_eq!(standing(100, 100), Standing::Near);
        assert_eq!(standing(101, 100), Standing::Over);
        assert_eq!(standing(1, 0), Standing::Over);
        assert_eq!(standing(0, 0), Standing::Near);
    }

    #[test]
    fn a_window_counts_its_asks_until_taken() {
        let t = |used| Told { used, counted: used, raised: false };
        let mut w = Window::EMPTY;
        assert_eq!(w.take(), None, "no asks, no line");
        w.note(5_000, "ours", &t(500), 1000);
        w.note(6_000, "ours", &Told { used: 950, counted: 400, raised: true }, 1000);
        w.note(14_999, "ours", &t(300), 1000);
        w.note(15_000, "ours", &t(1200), 1000);
        let done = w.take().expect("asks");
        assert_eq!((done.asks, done.began_ms, done.measure), (4, 5_000, "ours"));
        assert_eq!((done.least, done.most, done.near, done.over, done.raised), (300, 1200, 1, 1, 1));
        // A new one begins with the next ask.
        assert_eq!(w.take(), None);
        w.note(20_000, "theirs", &t(700), 900);
        assert_eq!((w.began_ms, w.asks, w.least, w.most, w.limit, w.measure), (20_000, 1, 700, 700, 900, "theirs"));
    }

    #[test]
    fn near_lines_come_a_second_apart_and_count_the_rest() {
        let mut e = Every::default();
        assert_eq!(e.due(0, 1000), Some(0));
        assert_eq!(e.due(10, 1000), None);
        assert_eq!(e.due(999, 1000), None);
        assert_eq!(e.due(1000, 1000), Some(2));
        assert_eq!(e.due(5000, 1000), Some(0));
    }

    #[test]
    fn the_console_status_describes_the_title_s_memory() {
        // SAFETY: plain data; zero is a valid value.
        let mut host: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        host.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        host.ullTotalPhys = 31 << 30;
        host.ullAvailPhys = 1 << 30;
        host.ullTotalVirtual = 1 << 47;
        host.ullAvailVirtual = 1 << 46;
        let s = console_status(&host, 8 * GIB, 6 * GIB);
        assert_eq!((s.ullTotalPhys, s.ullAvailPhys), (8 << 30, 2 << 30));
        assert_eq!((s.ullTotalPageFile, s.ullAvailPageFile), (8 << 30, 2 << 30));
        assert_eq!(s.dwMemoryLoad, 75);
        assert_eq!((s.dwLength, s.ullTotalVirtual, s.ullAvailVirtual), (host.dwLength, 1 << 47, 1 << 46));
        let over = console_status(&host, 8 * GIB, 9 * GIB);
        assert_eq!((over.ullAvailPhys, over.dwMemoryLoad), (0, 100));
    }

    #[test]
    fn reservations_are_walked_for_what_they_committed() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: a reservation of our own, part of it committed.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 16 * MIB, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        // SAFETY: inside the reservation.
        assert!(!unsafe { VirtualAlloc(base.cast::<u8>().add(4 * MIB).cast(), 2 * MIB, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        assert_eq!(committed_in(base as usize, 16 * MIB), 2 * MIB);
        // Past its end: not asked.
        assert_eq!(committed_in(base as usize, 4 * MIB), 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn an_image_s_size_is_read_from_its_headers() {
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        // SAFETY: our own test executable's module.
        let base = unsafe { GetModuleHandleW(std::ptr::null()) } as usize;
        let size = size_of_image(base);
        assert!(size > 4096 && size.is_multiple_of(4096), "{size}");
        assert_eq!(size_of_image(0), 0);
        // Not an image: no size.
        let plain = vec![0u8; 8192];
        assert_eq!(size_of_image(plain.as_ptr() as usize), 0);
    }
}
