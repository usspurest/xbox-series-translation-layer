//! `VICTORY_MARK_KEY` (off by default): a key that marks a moment of a drive
//! in the log. Each press, while the game's window is in front, logs one line
//! "mark N: ..." with the time since the world was reached, so a moment the
//! driver saw (a stutter, a black texture, a spot to compare) can be found in
//! the lines of every 5 s around it afterwards.
//!
//! - `=1`: Scroll Lock (nothing in the runtime or the title's pad layer uses it);
//! - `=<n>`: the Windows virtual key `n` (decimal, or hex as `0x..`), 2 to 254.
//!   F2 to F10 and F12 are refused (in use by the runtime or kept for it), as
//!   are 0 and anything unreadable: the switch then stays off, with a warning.
//!
//! Unset (or refused) costs one relaxed atomic load a present. On: the key's
//! state is asked once a present (`GetAsyncKeyState`, under a microsecond),
//! the window in front only on a press. The world is the first present after
//! which a frame drew `VICTORY_WORLD_DRAWS` draws or more (500 when unset, as
//! the loop tools' caption counts it); until then a mark tells the time since
//! the first present instead.
//!
//! The key is read once, at the first present, into an atomic: a later live
//! toggle could store another key (or 0) there.
//!
//! No pad combination: the title's pad layer hands the title each reading as
//! it comes, so a combination held for a second (both stick clicks) is seen by
//! the title before it is one; hiding it would mean holding back stick clicks
//! from the title, which changes its input.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Once, OnceLock};
use std::time::Instant;

/// The virtual key that marks; 0: off.
static KEY: AtomicU32 = AtomicU32::new(0);
static READ: Once = Once::new();

/// Scroll Lock's virtual key (`VK_SCROLL`).
const SCROLL_LOCK: u32 = 0x91;
/// F2 to F10 and F12: in use by the runtime (F3, F4, F9 ...) or kept for it.
const REFUSED: [u32; 10] = [0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7B];

/// The key a value of `VICTORY_MARK_KEY` names, or why it names none.
fn parse(value: &str) -> Result<u32, &'static str> {
    let v = value.trim();
    if v == "1" {
        return Ok(SCROLL_LOCK);
    }
    let n = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => v.parse::<u32>(),
    }
    .map_err(|_| "not a number")?;
    if n == 0 {
        return Err("0 is off");
    }
    if !(2..=254).contains(&n) {
        return Err("not a virtual key (2 to 254)");
    }
    if REFUSED.contains(&n) {
        return Err("F2 to F10 and F12 are in use or kept");
    }
    Ok(n)
}

/// The key a value names, for the line that says the switch is on.
fn name(key: u32) -> String {
    if key == SCROLL_LOCK { "Scroll Lock (vk 0x91)".into() } else { format!("vk {key} (0x{key:02x})") }
}

/// Reads the switch, once.
fn key() -> u32 {
    READ.call_once(|| {
        let Some(value) = std::env::var_os("VICTORY_MARK_KEY") else {
            return;
        };
        let value = value.to_string_lossy();
        match parse(&value) {
            Ok(key) => {
                KEY.store(key, Relaxed);
                tracing::info!(
                    "mark key on (VICTORY_MARK_KEY={value}): {} with the game's window in front logs \"mark N\" with the \
                     time since the world was reached (the first frame of {} draws or more)",
                    name(key),
                    world_draws()
                );
            }
            Err(_) if value.trim() == "0" => {}
            Err(why) => tracing::warn!("VICTORY_MARK_KEY={value} refused ({why}): no mark key"),
        }
    });
    KEY.load(Relaxed)
}

/// The draws of a frame that make it a world frame (`VICTORY_WORLD_DRAWS`, 500).
fn world_draws() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_WORLD_DRAWS").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0).unwrap_or(500)
    })
}

/// The first present, and the present the world was reached at (with its frame).
static FIRST: OnceLock<Instant> = OnceLock::new();
static WORLD: OnceLock<(Instant, u64)> = OnceLock::new();
/// The draws run so far at the last present.
static DRAWN: AtomicU64 = AtomicU64::new(0);
static DOWN: AtomicBool = AtomicBool::new(false);
static MARKS: AtomicU64 = AtomicU64::new(0);
static NOT_IN_FRONT: AtomicU64 = AtomicU64::new(0);

/// Whether the window in front is one of this process.
fn ours_in_front() -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// At each present (on the presenting thread, after the frame meter):
/// `frame` is the title's frame.
pub(crate) fn presented(frame: u64) {
    let key = key();
    if key == 0 {
        return;
    }
    let drawn = crate::draw::drawn();
    let now = Instant::now();
    let mut opening = false;
    let first = *FIRST.get_or_init(|| {
        opening = true;
        now
    });
    // (The first present only sets where the draws are counted from.)
    let drew = drawn.saturating_sub(DRAWN.swap(drawn, Relaxed));
    if !opening && WORLD.get().is_none() && drew >= world_draws() && WORLD.set((now, frame)).is_ok() {
        tracing::info!(
            frame,
            draws = drew,
            "mark key: the world counted as reached here ({:.1} s after the first present); marks count from now",
            now.duration_since(first).as_secs_f64()
        );
    }
    // SAFETY: a plain query of the keyboard's state.
    let down = unsafe { windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(key as i32) } < 0;
    if !down {
        DOWN.store(false, Relaxed);
        return;
    }
    if DOWN.swap(true, Relaxed) {
        return;
    }
    if !ours_in_front() {
        NOT_IN_FRONT.fetch_add(1, Relaxed);
        return;
    }
    let n = MARKS.fetch_add(1, Relaxed) + 1;
    let ignored = NOT_IN_FRONT.load(Relaxed);
    match WORLD.get().copied() {
        Some((at, world_frame)) => tracing::info!(
            "mark {n}: {:.1} s since the world was reached (frame {frame}, {} frames after the world's first; \
             {ignored} presses ignored with another window in front)",
            now.duration_since(at).as_secs_f64(),
            frame.saturating_sub(world_frame)
        ),
        None => tracing::info!(
            "mark {n}: before the world, {:.1} s since the first present (frame {frame}; {ignored} presses ignored \
             with another window in front)",
            now.duration_since(first).as_secs_f64()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn one_is_scroll_lock() {
        assert_eq!(parse("1"), Ok(0x91));
        assert_eq!(parse(" 1 "), Ok(0x91));
    }

    #[test]
    fn a_number_names_a_key() {
        assert_eq!(parse("145"), Ok(145));
        assert_eq!(parse("0x13"), Ok(0x13));
        assert_eq!(parse("0X7A"), Ok(0x7A));
    }

    #[test]
    fn the_function_keys_in_use_are_refused() {
        for f in (0x71..=0x79).chain([0x7B]) {
            assert!(parse(&f.to_string()).is_err(), "{f:#x}");
        }
        // F1 and F11 are free.
        assert_eq!(parse("112"), Ok(0x70));
        assert_eq!(parse("122"), Ok(0x7A));
    }

    #[test]
    fn nothing_else_is_a_key() {
        for v in ["0", "", "x", "255", "-3", "0x", "1.5"] {
            assert!(parse(v).is_err(), "{v:?}");
        }
    }
}
