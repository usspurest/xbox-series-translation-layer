//! `VICTORY_RAYS_FIRST=1` (off by default): what rays are traced through
//! takes its room on the card (`VICTORY_RAY_ROOM_MB`, `crate::guide::ray_room`)
//! before windows and card copies of title buffers, and before the reserve
//! `VICTORY_TEXTURE_KEEP_FREE_MB` holds under `VICTORY_CARD_KEEP_FREE_ALL=1`.
//!
//! Under that reserve `super::by_address_room` and `crate::memory`'s
//! `card_room` asked `super::card_keep_fits` first and the rays' room only
//! after it: arenas were turned away while 222 MB of the rays' room was free,
//! and 1.4 GB of what the title's structure builder writes lay in the PC's
//! memory, read over the bus with every step of every ray (drive of
//! 2026-11-30). Windows made while the world loads went up to their own line
//! with no regard for the rays' room either. With the switch:
//!
//! - the window line (`crate::shadow`'s `window_under_line`) and card copies
//!   of title buffers (`card_room_for`) count what is not taken yet of the
//!   rays' room as the texture queue weighs it ([`kept_for_rays`]) as used,
//!   so windows made at load-in leave
//!   it free (a window turned away for it alone is counted in the third slot
//!   of `crate::shadow::WINDOW_REFUSED`);
//! - an arena, the ray guide's pool and other title memory by address within
//!   the rays' room and under 97 % of the budget ([`sure`]) is made before
//!   the reserve is asked; past either the reserve and the 97 % rule hold as
//!   before (`super::by_address_room`);
//! - the texture queue and the gate on new blocks weigh all of the rays'
//!   room not taken (`crate::guide::ray_room_weighed`), not only what is left
//!   under the reserve's line (`super::ray_weighed`): rays may take it now.
//!
//! Nothing without `VICTORY_RAY_ROOM_MB`: the rays' room is 0 then.

/// `VICTORY_RAYS_FIRST=1`, read once (said once in the log when on).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_RAYS_FIRST");
        if on {
            tracing::info!(
                "VICTORY_RAYS_FIRST=1: the rays' room (VICTORY_RAY_ROOM_MB={} MB) is taken before windows, card copies of \
                 title buffers and the card's reserve (VICTORY_TEXTURE_KEEP_FREE_MB)",
                crate::guide::ray_room() >> 20
            );
        }
        on
    })
}

/// The bytes of the rays' room not taken yet that windows and card copies of
/// title buffers count as used with the switch on (else none): as much as the
/// texture queue and its blocks weigh ([`crate::guide::ray_room_weighed`]):
/// all of it, or under `VICTORY_RAY_ROOM_AHEAD_MB` its near-term part, so
/// that windows are not kept out of room textures may take.
pub(crate) fn kept_for_rays() -> u64 {
    if on() { crate::guide::ray_room_weighed() } else { 0 }
}

/// With the switch on: whether `len` more bytes of title memory by address
/// are made on the card before the reserve is asked: within the rays' room
/// ([`crate::guide::ray_room_has`]) and while the card's use `used` with them
/// stays under 97 hundredths of `budget` (the rays' room alone does not say
/// the card has the bytes: the budget can fall in a run, and other memory
/// can fill the card). Off: never.
pub(crate) fn sure(budget: u64, used: u64, len: u64) -> bool {
    on() && crate::guide::ray_room_has(len) && used + len < budget / 100 * 97
}
