//! `VICTORY_DUP_RANGES=1` (off by default): every five seconds, with the
//! memory lines, how many distinct ranges of title memory the live host
//! copies of textures the title fills stand for.
//!
//! In the drive of 2026-11-30 23:08 the gunfight took the host textures from
//! 57,606 (6.4 GB) to 123,716 (10.6 GB), the copies the title fills from 4.6
//! to 8.6 GB: more than the title's own texture pool should hold. If several
//! title textures (objects) lie over the same memory (the title placing a
//! new texture where one was, the old object not released yet), each has a
//! host copy of its own. This counts the copies, the distinct starts among
//! them, and the ranges their whole layouts cover once overlaps are joined;
//! the copies past the first of a start (or of a joined range) are
//! duplicates, with their bytes (all but the largest copy of each).
//!
//! A scan of the table under its lock, without waiting for it (the sweep
//! holds it a while: then no line), reading each copy without waiting for
//! its lock, at most [`MOST`] textures: under the lock only the title start,
//! the description and the copy's bytes are taken; the layouts
//! ([`footprint`]) and the counting are worked out after the lock is let go.
//! The line says how long the lock was held, and how many copies were busy
//! (their lock held: left out of the counts).

use super::{BUFFER, Resource, fills, footprint, textures_now};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_DUP_RANGES=1`.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_DUP_RANGES"))
}

/// The most textures of the table one scan looks at.
const MOST: usize = 1 << 18;

/// What one scan counted ([`count`]).
#[derive(Debug, Default, PartialEq, Eq)]
struct Dups {
    /// Host copies, and their bytes on the card.
    copies: u64,
    bytes: u64,
    /// Distinct title starts among them; copies past the first of a start,
    /// and their bytes (all but the largest of each start).
    starts: u64,
    same_start: u64,
    same_start_bytes: u64,
    /// Ranges their whole layouts cover once overlapping ones are joined;
    /// copies past the first of a range, and their bytes (all but the
    /// largest of each range).
    ranges: u64,
    overlapping: u64,
    overlapping_bytes: u64,
}

/// [`Dups`] of `copies` (title start, length of its whole layout, the host
/// copy's bytes), which it sorts.
fn count(copies: &mut [(u64, u64, u64)]) -> Dups {
    copies.sort_unstable_by_key(|&(start, len, bytes)| (start, std::cmp::Reverse(bytes), len));
    let mut d = Dups { copies: copies.len() as u64, ..Dups::default() };
    let mut last_start = None;
    // The range being joined: its end, its bytes, its largest copy.
    let mut range: Option<(u64, u64, u64)> = None;
    for &(start, len, bytes) in copies.iter() {
        d.bytes += bytes;
        if last_start == Some(start) {
            // Sorted largest first within a start: this one is past it.
            d.same_start += 1;
            d.same_start_bytes += bytes;
        } else {
            d.starts += 1;
            last_start = Some(start);
        }
        let end = start.saturating_add(len.max(1));
        match &mut range {
            Some((range_end, sum, largest)) if start < *range_end => {
                d.overlapping += 1;
                *range_end = (*range_end).max(end);
                *sum += bytes;
                *largest = (*largest).max(bytes);
            }
            _ => {
                if let Some((_, sum, largest)) = range {
                    d.overlapping_bytes += sum - largest;
                }
                d.ranges += 1;
                range = Some((end, bytes, bytes));
            }
        }
    }
    if let Some((_, sum, largest)) = range {
        d.overlapping_bytes += sum - largest;
    }
    d
}

fn line_of(d: &Dups, held_us: u64, busy: u64, capped: bool) -> String {
    format!(
        "host copies over the same title memory (VICTORY_DUP_RANGES=1): {} copies of textures the title fills ({} MB); {} \
         distinct starts, {} copies past the first of a start ({} MB); {} ranges once overlapping layouts are joined, {} copies \
         past the first of one ({} MB); the table's lock held {:.2} ms; copies busy, left out {busy}{}",
        d.copies,
        d.bytes >> 20,
        d.starts,
        d.same_start,
        d.same_start_bytes >> 20,
        d.ranges,
        d.overlapping,
        d.overlapping_bytes >> 20,
        held_us as f64 / 1000.0,
        if capped { format!(", the first {MOST} textures of the table only") } else { String::new() }
    )
}

/// The line, at most every five seconds (with [`on`]); none while another
/// thread holds the table.
pub(super) fn line_due() {
    if !on() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now.saturating_sub(last) < 5000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let began = std::time::Instant::now();
    let Some(all) = textures_now() else {
        return;
    };
    let capped = all.len() > MOST;
    let mut taken = Vec::with_capacity(all.len().min(MOST) / 2);
    let mut busy = 0u64;
    for &at in all.iter().take(MOST) {
        // SAFETY: in the table under its lock: a texture leaves it before
        // it is freed.
        let r = unsafe { &*(at as *const Resource) };
        if r.desc.dimension == BUFFER || !fills(&r.desc) {
            continue;
        }
        match r.host.made.try_lock() {
            Ok(made) => {
                if let Some((host, _)) = made.as_ref() {
                    taken.push((r.data() as u64, r.desc, host.bytes));
                }
            }
            Err(_) => busy += 1,
        }
    }
    drop(all);
    let held = began.elapsed().as_micros() as u64;
    // (The layouts, off the lock.)
    let mut copies: Vec<(u64, u64, u64)> =
        taken.iter().map(|(start, desc, bytes)| (*start, footprint(desc).map_or(0, |f| f.size), *bytes)).collect();
    drop(taken);
    tracing::info!("{}", line_of(&count(&mut copies), held, busy, capped));
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn copies_over_distinct_memory_are_no_duplicates() {
        let mut v = vec![(0x3000, 0x1000, MB), (0x1000, 0x1000, 2 * MB), (0x2000, 0x1000, MB)];
        let d = count(&mut v);
        assert_eq!(
            d,
            Dups { copies: 3, bytes: 4 * MB, starts: 3, same_start: 0, same_start_bytes: 0, ranges: 3, overlapping: 0, overlapping_bytes: 0 }
        );
    }

    #[test]
    fn copies_of_one_start_count_past_the_largest() {
        // Three title textures over 0x1000 (copies of 4, 1 and 2 MB), one
        // over 0x9000.
        let mut v = vec![(0x1000, 0x1000, MB), (0x9000, 0x100, MB), (0x1000, 0x1000, 4 * MB), (0x1000, 0x800, 2 * MB)];
        let d = count(&mut v);
        assert_eq!((d.copies, d.bytes), (4, 8 * MB));
        assert_eq!((d.starts, d.same_start, d.same_start_bytes), (2, 2, 3 * MB));
        assert_eq!((d.ranges, d.overlapping, d.overlapping_bytes), (2, 2, 3 * MB));
    }

    #[test]
    fn overlapping_layouts_join_into_one_range() {
        // 0x1000..0x5000, then 0x2000 inside it, 0x4800 reaching past it to
        // 0x6000, and 0x6000 just past: a new range.
        let mut v = vec![(0x1000, 0x4000, 3 * MB), (0x2000, 0x100, MB), (0x4800, 0x1800, 2 * MB), (0x6000, 0x10, MB)];
        let d = count(&mut v);
        assert_eq!((d.starts, d.same_start), (4, 0));
        assert_eq!((d.ranges, d.overlapping, d.overlapping_bytes), (2, 2, 3 * MB));
        assert_eq!(count(&mut []), Dups::default());
    }

    #[test]
    fn the_line_says_copies_starts_and_ranges() {
        let d = Dups {
            copies: 123_716,
            bytes: 8600 * MB,
            starts: 60_000,
            same_start: 63_716,
            same_start_bytes: 4000 * MB,
            ranges: 59_000,
            overlapping: 64_716,
            overlapping_bytes: 4100 * MB,
        };
        let s = line_of(&d, 2500, 7, false);
        assert!(s.contains("123716 copies of textures the title fills (8600 MB); 60000 distinct starts, 63716 copies past"), "{s}");
        assert!(s.contains("(4000 MB); 59000 ranges"), "{s}");
        assert!(s.contains("held 2.50 ms; copies busy, left out 7"), "{s}");
        assert!(line_of(&d, 0, 0, true).contains("the first 262144 textures"));
    }
}
