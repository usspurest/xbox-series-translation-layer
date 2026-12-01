//! Byte patches of the title's code (`VICTORY_CODE_PATCH`, off unless given),
//! for experiments on what a title decides from a value: a call replaced by
//! a constant, a branch made always or never taken.
//!
//! `VICTORY_CODE_PATCH=<module>@<rva>:<old hex>=<new hex>[;<rva>:<old>=<new>...]`
//! (`|` works between patches too):
//! in the loaded image `<module>`, the bytes at each `<rva>` (hex, from the
//! image's base) are replaced, but only where they are `<old>` now and the
//! two are the same length; anything else is left as it is and said. Applied
//! once, when the host device is made (before the title's first frame; code
//! the title ran before that ran unpatched). Nothing of any title is in this
//! file: what to patch comes with the switch.

use std::sync::OnceLock;

/// Applies `VICTORY_CODE_PATCH`, once.
pub(crate) fn install() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let Ok(spec) = std::env::var("VICTORY_CODE_PATCH") else {
            return;
        };
        let (done, refused) = apply(spec.trim());
        tracing::info!(
            done,
            refused,
            "the title's code patched (VICTORY_CODE_PATCH)"
        );
    });
}

fn hex(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
        .collect()
}

fn apply(spec: &str) -> (usize, usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some((module, patches)) = spec.split_once('@') else {
        tracing::warn!("VICTORY_CODE_PATCH: expected <module>@<rva>:<old>=<new>;...");
        return (0, 0);
    };
    let wide: Vec<u16> = module.trim().encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated name.
    let base = unsafe { GetModuleHandleW(wide.as_ptr()) } as usize;
    if base == 0 {
        tracing::warn!(module, "VICTORY_CODE_PATCH: no such module loaded");
        return (0, 0);
    }
    let (mut done, mut refused) = (0, 0);
    // (`;` or `|` between patches: a launcher that cuts its own lists on one
    // of them can use the other.)
    for patch in patches
        .split([';', '|'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        let parsed = patch.split_once(':').and_then(|(rva, change)| {
            let rva = usize::from_str_radix(rva.trim().trim_start_matches("0x"), 16).ok()?;
            let (old, new) = change.split_once('=')?;
            let (old, new) = (hex(old)?, hex(new)?);
            (old.len() == new.len() && !old.is_empty() && old.len() <= 64)
                .then_some((rva, old, new))
        });
        let Some((rva, old, new)) = parsed else {
            tracing::warn!(patch, "VICTORY_CODE_PATCH: not understood");
            refused += 1;
            continue;
        };
        let at = base + rva;
        // SAFETY: inside the loaded image (its code); read before written.
        let now = unsafe { std::slice::from_raw_parts(at as *const u8, old.len()) };
        if now != old.as_slice() {
            tracing::warn!(
                rva = format_args!("{rva:#x}"),
                "VICTORY_CODE_PATCH: the bytes there are not the ones given: left as they are"
            );
            refused += 1;
            continue;
        }
        let mut was = 0;
        // SAFETY: our writes into the image's code, made writable for them.
        let ok = unsafe {
            if VirtualProtect(at as *const _, new.len(), PAGE_EXECUTE_READWRITE, &mut was) == 0 {
                false
            } else {
                std::ptr::copy_nonoverlapping(new.as_ptr(), at as *mut u8, new.len());
                VirtualProtect(at as *const _, new.len(), was, &mut was);
                FlushInstructionCache(GetCurrentProcess(), at as *const _, new.len());
                true
            }
        };
        if ok {
            done += 1;
        } else {
            tracing::warn!(
                rva = format_args!("{rva:#x}"),
                "VICTORY_CODE_PATCH: could not be made writable"
            );
            refused += 1;
        }
    }
    (done, refused)
}
