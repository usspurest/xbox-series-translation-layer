//! `VICTORY_CODE_TABLE_JOIN=1` (off by default): a read of the program's
//! code table that joins paths (offset 0, the whole byte offset in the
//! computed term) counts from the end of the decoded instructions, not from
//! the code's first byte. Taken as it stood, the table held all the code (some
//! 17 KB in six compute programs, which the driver keeps once per thread).
//! Other reads keep their offsets. Part of the translation: the shader cache
//! keys on it.
//!
//! Port of another project (another project, from
//! another project; GPL-3.0).

use crate::ir::Program;
use crate::resource::Address;

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CODE_TABLE_JOIN").is_some_and(|v| v == "1"))
}

/// Where the tables after `p`'s instructions start in `code` (dword-aligned),
/// or 0 if the instructions run to the code's end.
fn after_instructions(p: &Program, code: &[u8]) -> u32 {
    let ends = p.blocks.iter().flat_map(|b| &b.insts).map(|i| i.machine.offset + 4 * i.machine.words.len());
    after(ends, code.len())
}

/// [`after_instructions`] of instructions ending at `ends`, in code of `len` bytes.
fn after(ends: impl Iterator<Item = usize>, len: usize) -> u32 {
    let end = ends.max().unwrap_or(0);
    if end < len { (end as u32 + 3) & !3 } else { 0 }
}

/// The byte in `code` at which a code-table read at `a` starts, as the
/// table's lowest one is taken: the address's offset, dword-aligned, or with
/// the switch on a joined read's [`after_instructions`].
pub(super) fn first_byte<'a>(p: &'a Program, code: &'a [u8]) -> impl Fn(Address) -> u32 + 'a {
    let join = if on() { after_instructions(p, code) } else { 0 };
    move |a| if join > 0 && a.dynamic.is_some() && a.offset == 0 { join } else { a.offset & !3 }
}

#[cfg(test)]
mod tests {
    use super::after;

    #[test]
    fn the_table_starts_after_the_instructions() {
        assert_eq!(after([4usize, 12].into_iter(), 64), 12);
        assert_eq!(after([4usize, 10].into_iter(), 64), 12, "dword-aligned");
        assert_eq!(after([4usize, 12].into_iter(), 12), 0, "no room after");
        assert_eq!(after(std::iter::empty(), 64), 0);
    }
}
