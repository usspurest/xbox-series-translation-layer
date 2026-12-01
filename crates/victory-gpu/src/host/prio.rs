//! How Windows shares the card between us and the other programs drawing on
//! it (a recorder's capture and encoder, a frame generator's queue, the
//! desktop). Both off by default: `VICTORY_QUEUE_HIGH=1` makes the direct
//! queue made first (the drawing queue; with `VICTORY_PRESENT_QUEUE=1` the
//! one the swap chain presents on) at high priority, and
//! `VICTORY_GPU_PRIO=high` (or `above`) asks the card's scheduler for that
//! class for the whole process (no administrator rights needed; realtime
//! would need them, and is not offered).
//!
//! Port of another project and (another project; the idea
//! from another project, after another project
//! 25ac4c695; all GPL-3.0).

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_COMMAND_QUEUE_PRIORITY_HIGH, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL};

/// The drawing queue's priority (`VICTORY_QUEUE_HIGH=1`: high; otherwise
/// normal, as before).
pub(crate) fn drawing_queue() -> i32 {
    static HIGH: OnceLock<bool> = OnceLock::new();
    let high = *HIGH.get_or_init(|| {
        let on = crate::switch::on("VICTORY_QUEUE_HIGH");
        if on {
            tracing::info!("the drawing queue is made at high priority (VICTORY_QUEUE_HIGH=1)");
        }
        on
    });
    if high { D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0 } else { D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0 }
}

/// The scheduler class `VICTORY_GPU_PRIO` asks for
/// (`D3DKMT_SCHEDULINGPRIORITYCLASS`: 3 above normal, 4 high); `None`: left
/// alone (unset, `normal`, `0`, anything else).
fn class_of(setting: Option<&str>) -> Option<i32> {
    match setting.map(str::trim) {
        Some("high") => Some(4),
        Some("above") => Some(3),
        _ => None,
    }
}

/// Sets the process's class in the card's scheduler once, when
/// `VICTORY_GPU_PRIO` asks for one; logs the system's answer.
pub(crate) fn process_class() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let Some(class) = class_of(std::env::var("VICTORY_GPU_PRIO").ok().as_deref()) else {
            return;
        };
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        type SetClass = unsafe extern "system" fn(*mut core::ffi::c_void, i32) -> i32;
        // SAFETY: gdi32 is a system library; the entry point has this
        // signature and takes the current process's pseudo handle.
        let status = unsafe {
            let gdi = LoadLibraryA(c"gdi32.dll".as_ptr().cast());
            if gdi.is_null() {
                -1
            } else {
                match GetProcAddress(gdi, c"D3DKMTSetProcessSchedulingPriorityClass".as_ptr().cast()) {
                    Some(f) => std::mem::transmute::<unsafe extern "system" fn() -> isize, SetClass>(f)(GetCurrentProcess(), class),
                    None => -1,
                }
            }
        };
        tracing::info!(class, status = format_args!("{status:#x}"), "the process's class in the card's scheduler (VICTORY_GPU_PRIO)");
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_high_or_above_ask_for_a_class() {
        assert_eq!(super::class_of(None), None);
        assert_eq!(super::class_of(Some("normal")), None);
        assert_eq!(super::class_of(Some("0")), None);
        assert_eq!(super::class_of(Some("realtime")), None);
        assert_eq!(super::class_of(Some(" high ")), Some(4));
        assert_eq!(super::class_of(Some("above")), Some(3));
    }
}
