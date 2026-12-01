//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are another project's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id, its efficiency
/// class (higher is faster) and its core (which two of them may share).
fn cpu_sets() -> Vec<(u32, u8, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass, set.CoreIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The logical processors our own threads keep to (`VICTORY_PLACE`), as an
/// inclusive range of group 0's logical processor numbers. `ccd`: from 14 on,
/// the processors the title's console cores do not land on (the title's
/// fourteen logical processors 0-13 are passed through as they are,
/// `victory_hle::modules::affinity`); on a 7900X3D that is cores 7-11 of the
/// second CCD, which ran no title thread. `a-b`: those. Unset: no placement.
fn place() -> Option<(u8, u8)> {
    static PLACE: std::sync::OnceLock<Option<(u8, u8)>> = std::sync::OnceLock::new();
    *PLACE.get_or_init(|| {
        let v = std::env::var("VICTORY_PLACE").ok()?;
        parse_place(v.trim())
    })
}

fn parse_place(v: &str) -> Option<(u8, u8)> {
    if v.eq_ignore_ascii_case("ccd") {
        return Some((14, u8::MAX));
    }
    let (a, b) = v.split_once('-')?;
    let (a, b) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
    (a <= b).then_some((a, b))
}

/// `VICTORY_TITLE_PLACE=a-b` (unset: anywhere): the logical processors of the
/// process's default sets, which every thread that picks none of its own
/// keeps to: the title's (its own masks are not applied with
/// `VICTORY_AFFINITY=free`) and the system's. Ours that ask keep to
/// [`place`]. On this 7900X3D, 0-11 are the CCD with the 96 MB cache: the
/// title's main thread, whose own code was most of the chain each present
/// came out of (timelines of 2026-11-28 23:03, Series X), then shares neither
/// that cache nor its cores with our helpers (`VICTORY_PLACE=12-23`).
fn title_place() -> Option<(u8, u8)> {
    static AT: std::sync::OnceLock<Option<(u8, u8)>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| parse_title_place(std::env::var("VICTORY_TITLE_PLACE").ok()?.trim()))
}

/// [`parse_place`] without `ccd` (which names where the title does not run).
fn parse_title_place(v: &str) -> Option<(u8, u8)> {
    if v.eq_ignore_ascii_case("ccd") {
        None
    } else {
        parse_place(v)
    }
}

/// The process's default sets: the title's ([`title_place`]; none: all),
/// less the submitting thread's own core when [`lane_core`] gives it one
/// (`others`: every set but that core's; none: no such core). Empty: all.
fn default_sets(title: &[u32], others: &[u32]) -> Vec<u32> {
    if title.is_empty() {
        return others.to_vec();
    }
    if others.is_empty() {
        return title.to_vec();
    }
    let both: Vec<u32> = title
        .iter()
        .copied()
        .filter(|t| others.contains(t))
        .collect();
    if both.is_empty() {
        title.to_vec()
    } else {
        both
    }
}

/// Sets the process's default sets ([`default_sets`]).
fn settle_default(others: &[u32]) {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessDefaultCpuSets};
    let title = title_place()
        .map(|range| placed_of(&set_processors(), range))
        .unwrap_or_default();
    let sets = default_sets(&title, others);
    let at = if sets.is_empty() {
        std::ptr::null()
    } else {
        sets.as_ptr()
    };
    // SAFETY: our own process and the system's own set ids (none: all).
    unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), at, sets.len() as u32) };
}

/// Before the title's threads run: the process's default sets for
/// `VICTORY_TITLE_PLACE`.
pub fn place_title() {
    let Some((from, to)) = title_place() else {
        return;
    };
    let sets = placed_of(&set_processors(), (from, to));
    settle_default(&[]);
    tracing::info!(
        from,
        to,
        sets = sets.len(),
        "threads that pick no processors of their own (the title's) keep to these logical processors (VICTORY_TITLE_PLACE)"
    );
}

/// Group 0's processor sets: each one's id and logical processor number.
fn set_processors() -> Vec<(u32, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.LogicalProcessorIndex));
        }
        at += info.Size as usize;
    }
    sets
}

/// The sets of the placed range ([`place`]), if it holds some but not all.
fn placed_of(sets: &[(u32, u8)], (from, to): (u8, u8)) -> Vec<u32> {
    let placed: Vec<u32> = sets.iter().filter(|s| (from..=to).contains(&s.1)).map(|s| s.0).collect();
    if placed.len() == sets.len() { Vec::new() } else { placed }
}

/// How many physical cores `VICTORY_PLACE` keeps our threads to, if it is
/// set and holds some (the storage pool's default size then).
pub fn placed_cores() -> Option<usize> {
    let range = place()?;
    let placed = placed_of(&set_processors(), range);
    let mut cores: Vec<u8> = cpu_sets().iter().filter(|c| placed.contains(&c.0)).map(|c| c.2).collect();
    cores.sort_unstable();
    cores.dedup();
    (!cores.is_empty()).then_some(cores.len())
}

/// Our threads' sets: the placed range with `VICTORY_PLACE`, else the
/// fastest class.
fn ours_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    match place() {
        Some(range) => placed_of(&set_processors(), range),
        None => fast_of(sets),
    }
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets of slower classes (e.g. Intel E-cores), if there are faster ones too.
fn slow_of(sets: &[(u32, u8, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let slow: Vec<u32> = sets.iter().filter(|c| c.1 < best).map(|c| c.0).collect();
    if slow.len() == sets.len() { Vec::new() } else { slow }
}

/// The sets of one fast core of the last, and all the others, for
/// [`lane_core`]; `None` with fewer than six fast cores.
fn one_core(sets: &[(u32, u8, u8)]) -> Option<(Vec<u32>, Vec<u32>)> {
    let best = sets.iter().map(|c| c.1).max()?;
    let mut cores: Vec<u8> = sets.iter().filter(|c| c.1 == best).map(|c| c.2).collect();
    cores.sort_unstable();
    cores.dedup();
    let core = *cores.last().filter(|_| cores.len() >= 6)?;
    let of = |own: bool| sets.iter().filter(|c| (c.2 == core) == own).map(|c| c.0).collect();
    Some((of(true), of(false)))
}

/// [`one_core`] inside the placed sets `ours` ([`place`]): the last of their
/// cores for the submitting thread, every other set for the rest; `None`
/// with fewer than two cores placed.
fn one_core_of(sets: &[(u32, u8, u8)], ours: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut cores: Vec<u8> = sets.iter().filter(|c| ours.contains(&c.0)).map(|c| c.2).collect();
    cores.sort_unstable();
    cores.dedup();
    let core = *cores.last().filter(|_| cores.len() >= 2)?;
    let of = |own: bool| sets.iter().filter(|c| (c.2 == core) == own).map(|c| c.0).collect();
    Some((of(true), of(false)))
}

/// Whether the submitting thread has a fast core to itself, as far as this
/// process goes (`VICTORY_LANE_CORE=1`): nothing else of it runs on the
/// core's two threads. It was the one a frame waited for (94 % of it in a
/// street), and shared its core's units with whatever ran beside it.
fn lane_core() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LANE_CORE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LANE_CORE").is_some_and(|v| v == "1"))
}

/// Threads that asked: a handle of each, and whether it is the submitting one.
static ASKED: std::sync::Mutex<Vec<(usize, bool)>> = std::sync::Mutex::new(Vec::new());

/// What the threads of the process, and those that asked, are told now
/// ([`lane_core`], which may have changed).
pub(crate) fn settle() {
    use windows_sys::Win32::System::Threading::SetThreadSelectedCpuSets;
    if stage() == 0 {
        return;
    }
    let sets = cpu_sets();
    let fast = ours_of(&sets);
    let one = if place().is_some() { one_core_of(&sets, &fast) } else { one_core(&sets) }.filter(|_| lane_core());
    let others: &[u32] = one.as_ref().map_or(&[], |o| &o.1);
    settle_default(others);
    let helpers: Vec<u32> = match &one {
        Some((own, _)) => fast.iter().copied().filter(|id| !own.contains(id)).collect(),
        None => fast.clone(),
    };
    for &(thread, lane) in ASKED.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let sets = match &one {
            Some((own, _)) if lane => own,
            _ => &helpers,
        };
        // SAFETY: a handle kept open, and the system's own set ids.
        unsafe { SetThreadSelectedCpuSets(thread as _, sets.as_ptr(), sets.len() as u32) };
    }
    tracing::info!(on = one.is_some(), core = ?one.as_ref().map(|o| &o.0), "the submitting thread has a core of its own (VICTORY_LANE_CORE)");
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// Keeps background disk / decompression workers on slower efficiency cores
/// when `VICTORY_DISK_CORES=slow` is set (hybrid P/E-core CPUs, e.g. Intel
/// 12th-14th gen), leaving fast P-cores free for frame submission and title work.
pub fn keep_on_slow_cores(what: &str) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    // With `VICTORY_PLACE` the storage workers keep to the placed range too:
    // on the console the system's storage work runs on the cores the title
    // does not schedule on (its last two), never beside the title's own.
    if disk_cores() == DiskCores::Any && place().is_none() {
        return;
    }
    static SLOW: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (slow, of) = SLOW.get_or_init(|| {
        let sets = cpu_sets();
        let kept = match place() {
            Some(range) => placed_of(&set_processors(), range),
            None => slow_of(&sets),
        };
        (kept, sets.len())
    });
    if slow.is_empty() {
        return;
    }
    // SAFETY: current thread handle and valid system CPU set IDs.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), slow.as_ptr(), slow.len() as u32) };
    if ok != 0 {
        tracing::info!(what, slow = slow.len(), of, mode = ?disk_cores(), "background worker kept on efficiency cores (VICTORY_DISK_CORES)");
    }
}

/// `VICTORY_DISK_CORES`: `slow` keeps the storage workers on the efficiency
/// cores; `adaptive` does too, except while a burst of reads waits for them
/// ([`disk_cores_for_backlog`]); anything else (unset): any core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskCores {
    Any,
    Slow,
    Adaptive,
}

pub fn disk_cores() -> DiskCores {
    static MODE: std::sync::OnceLock<DiskCores> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_DISK_CORES").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "slow" => DiskCores::Slow,
        "adaptive" => DiskCores::Adaptive,
        _ => DiskCores::Any,
    })
}

/// For `VICTORY_DISK_CORES=adaptive`: the title's loading comes in bursts of
/// hundreds of reads that queued behind the workers on the efficiency cores
/// (median wait 30-216 ms, p90 up to 2.7 s at world entry on an i5-13600K,
/// while each read took 1-6 ms). A worker that starts a read while more than
/// `VICTORY_DISK_BACKLOG` (default 64) wait runs on any core until fewer than
/// a quarter of that wait. `wide`: where the calling worker runs now; returns
/// the new state when it changed (the thread's selection is set then).
pub fn disk_cores_for_backlog(waiting: usize, wide: bool) -> Option<bool> {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadSelectedCpuSets};
    if disk_cores() != DiskCores::Adaptive {
        return None;
    }
    static BACKLOG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let high = *BACKLOG.get_or_init(|| {
        std::env::var("VICTORY_DISK_BACKLOG").ok().and_then(|v| v.trim().parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(64)
    });
    let want = if wide { waiting >= high / 4 } else { waiting > high };
    if want == wide {
        return None;
    }
    let slow: Vec<u32> = if want { Vec::new() } else { slow_of(&cpu_sets()) };
    let at = if slow.is_empty() { std::ptr::null() } else { slow.as_ptr() };
    // SAFETY: the current thread; no ids (any core) or the system's own ids.
    unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), at, slow.len() as u32) };
    Some(want)
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThreadId, OpenThread, THREAD_SET_LIMITED_INFORMATION,
    };
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        (ours_of(&sets), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread; the handle stays open.
    let thread = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, GetCurrentThreadId()) };
    if thread.is_null() {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
        return;
    }
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).push((thread as usize, what == "victory-submit"));
    settle();
    tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY=1`; off by default; in diagnostics builds
/// `VICTORY_AB` can flip it while the title runs): above normal, ahead of the
/// title's threads and of the threads that translate lists. They are the
/// threads that spread its work (`shadow::wide`, the pools of `land`), the
/// one that makes the heaps' records and the one that passes over the heap's
/// views beside the lists. Raised only for the work: a helper that finds
/// none goes back to normal before it busy-waits (`VICTORY_WIDE_SPIN`, 10 us
/// by default) or sleeps ([`Priority::rest`]), so its idle spins do not run
/// ahead of the title's threads.
///
/// The idea is another project's (another project): the submitting thread is above
/// normal (`queue::behind`), its helpers are not, so on a busy processor it
/// can stand waiting for helpers that are not running. Their six-core
/// measurement: refreshes 19.1 / 16.9 ms a frame, the heaps' records' wait
/// 0.5 / 0.0 ms, the frame rate flat. Off until measured here: raised, the
/// helpers run ahead of the title's own normal-priority threads (simulation,
/// audio, streaming).
fn helpers_raised() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        // (Exactly `1`, as the switches beside it: an empty value is off.)
        let on = std::env::var_os("VICTORY_HELPER_PRIORITY").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "VICTORY_HELPER_PRIORITY=1: the threads the submitting thread waits for (victory-wide, the landing pools, \
                 victory-aside, victory-heap-sync) run above normal priority"
            );
        }
        on
    });
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HELPER_PRIORITY") {
        return on;
    }
    on
}

/// What a helper asks of the system for [`helpers_raised`]: the priority, or
/// nothing (it is at normal, as it was made).
fn helper_priority(raised: bool) -> i32 {
    use windows_sys::Win32::System::Threading::{
        THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    if raised {
        THREAD_PRIORITY_ABOVE_NORMAL
    } else {
        THREAD_PRIORITY_NORMAL
    }
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work and [`Self::rest`] when the helper finds none and is
/// about to spin or sleep; they ask the system only when the priority
/// changes, and never while the switch stays off (the thread stays as it was
/// made). Raised, that is two asks a batch a helper.
pub(crate) struct Priority {
    raised: bool,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { raised: false };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        let on = helpers_raised();
        if self.changes(on) {
            Self::ask(on);
        }
    }

    /// No work found: back to normal before the helper spins or sleeps, if it
    /// was raised.
    pub(crate) fn rest(&mut self) {
        if self.changes(false) {
            Self::ask(false);
        }
    }

    fn ask(on: bool) {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        let priority = helper_priority(on);
        // SAFETY: our own thread.
        if unsafe { SetThreadPriority(GetCurrentThread(), priority) } == 0 {
            let error = std::io::Error::last_os_error();
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(
                || tracing::warn!(%error, priority, "could not set a submitting helper's priority"),
            );
        }
    }

    /// Whether `on` is a change to ask the system for; noted.
    fn changes(&mut self, on: bool) -> bool {
        std::mem::replace(&mut self.raised, on) != on
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The title's range alone, our lane core's exclusion alone, or both
    /// (the title's range less that core); nothing asked: all.
    #[test]
    fn the_default_sets_are_the_titles_less_the_lane_core() {
        assert!(default_sets(&[], &[]).is_empty());
        assert_eq!(default_sets(&[1, 2, 3], &[]), vec![1, 2, 3]);
        assert_eq!(default_sets(&[], &[4, 5]), vec![4, 5]);
        assert_eq!(default_sets(&[1, 2, 3], &[2, 3, 4]), vec![2, 3]);
        // The lane core is the whole title range: the title's range stays.
        assert_eq!(default_sets(&[1, 2], &[3, 4]), vec![1, 2]);
    }

    /// `VICTORY_HELPER_PRIORITY`: off, a helper never asks the system for a
    /// priority; on, it asks once, and again only when the switch changes.
    #[test]
    fn a_helper_asks_for_its_priority_only_when_the_switch_changes() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let mut priority = Priority { raised: false };
        assert!(!priority.changes(false), "off: left as made");
        assert!(!priority.changes(false));
        assert!(priority.changes(true));
        assert!(!priority.changes(true), "once");
        assert!(priority.changes(false), "back to normal when switched off");
        // Resting: back to normal only if raised, raised again for the work.
        let mut priority = Priority { raised: false };
        priority.rest();
        assert!(!priority.raised, "off: resting asks for nothing");
        assert!(priority.changes(true));
        assert!(priority.changes(false), "a raised helper rests at normal");
        assert!(!priority.changes(false), "and asks once");
        assert!(priority.changes(true), "raised again for the next work");
        assert_eq!(helper_priority(true), THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(helper_priority(false), THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn the_placed_range_is_parsed_and_picks_its_processors_only() {
        assert_eq!(parse_place("ccd"), Some((14, u8::MAX)));
        assert_eq!(parse_place("CCD"), Some((14, u8::MAX)));
        assert_eq!(parse_place("12-23"), Some((12, 23)));
        assert_eq!(parse_place(" 3 - 5 "), Some((3, 5)));
        assert_eq!(parse_place("9-2"), None);
        assert_eq!(parse_place("all"), None);
        assert_eq!(parse_title_place("0-11"), Some((0, 11)));
        assert_eq!(parse_title_place("ccd"), None);
        assert_eq!(parse_title_place(""), None);
        let sets: Vec<(u32, u8)> = (0..24u8).map(|lp| (256 + u32::from(lp), lp)).collect();
        assert_eq!(placed_of(&sets, (14, u8::MAX)), (270..280).collect::<Vec<u32>>());
        assert_eq!(placed_of(&sets, (22, 23)), [278, 279]);
        // A range holding every processor (or none) asks for nothing.
        assert!(placed_of(&sets, (0, u8::MAX)).is_empty());
        assert!(placed_of(&sets, (30, 40)).is_empty());
    }

    #[test]
    fn the_submitting_thread_takes_the_last_placed_core() {
        // Six cores, two sets each; cores 4 and 5 are placed.
        let sets: Vec<(u32, u8, u8)> = (0..12u32).map(|i| (256 + i, 0, (i / 2) as u8)).collect();
        let ours: Vec<u32> = (264..268).collect();
        let (own, others) = one_core_of(&sets, &ours).unwrap();
        assert_eq!(own, [266, 267]);
        assert_eq!(others.len(), 10);
        assert!(one_core_of(&sets, &[266, 267]).is_none(), "one core placed: nothing to set aside");
    }

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_of(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]), [256, 257]);
        assert!(fast_of(&[(256, 0, 0), (257, 0, 1)]).is_empty());
        assert!(one_core(&[(256, 1, 0), (257, 1, 0), (258, 0, 2)]).is_none());
        let eight: Vec<(u32, u8, u8)> = (0..16).map(|n| (n, 1, n as u8 / 2 * 2)).chain((16..24).map(|n| (n, 0, n as u8))).collect();
        let (own, others) = one_core(&eight).unwrap();
        assert_eq!((own, others.len()), (vec![14, 15], 22));
        assert!(fast_of(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }
}
