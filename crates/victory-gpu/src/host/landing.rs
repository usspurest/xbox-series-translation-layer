//! `VICTORY_MEMORY_LAND_BATCH=1` (`crate::memory`): the addresses a list's
//! landing steps of title memory by address land at its submission, joined
//! into one step where that does what one step each did
//! ([`HostList::defer_land`]).

use std::sync::{Arc, Mutex};

use super::{HostList, Step};
use crate::shadow::Shadow;

/// The addresses one landing step lands, in recorded order.
pub(crate) type Landings = Arc<Mutex<Vec<u64>>>;

/// The list's last landing step: its place among the steps, the address of
/// its work (the step is the one it was while that work is alive there: it
/// holds the addresses, so its allocation is no one else's while they are),
/// how many steps are known to let an address join it, and its addresses.
/// Reset with the list's steps.
#[derive(Default)]
pub(super) struct Open(Option<(usize, usize, usize, Landings)>);

/// The address of a step's work.
fn work_of(work: &(dyn Fn() + Send)) -> usize {
    std::ptr::from_ref(work).cast::<()>() as usize
}

/// Whether a landing moved ahead of `step` does what it did after it:
/// `step` writes no title memory (a landing reads it) and neither reads nor
/// writes what a landing writes (pages of the arenas, the directory, the
/// write journal's notes of them, `Memory` itself). A refresh only notes its
/// range (done at a later flush); a fill writes the list's upload memory; a
/// texture's staging is no copy of `Memory`'s; shaders' writes to a copy
/// that is not `ours` flush that copy alone. Anything else may write title
/// memory (title buffer copies, at their place or not, steps that write it)
/// or is not known (other steps of ours).
fn passes(step: &Step, ours: &dyn Fn(&Arc<Shadow>) -> bool) -> bool {
    match step {
        Step::Refresh(..) | Step::Fill(..) | Step::Texture(_) => true,
        Step::GpuWrite(shadow, ..) => !ours(shadow),
        Step::Copy(..) | Step::Run(_) | Step::Host(..) | Step::Placed(_) => false,
    }
}

impl Open {
    /// The open step's addresses, if an address recorded now may join it:
    /// the step is still there and every step after it [`passes`].
    fn joins(&mut self, steps: &[Step], ours: &dyn Fn(&Arc<Shadow>) -> bool) -> Option<&Landings> {
        let &(at, work, checked, _) = self.0.as_ref()?;
        let alive = matches!(steps.get(at), Some(Step::Host(step, _)) if work_of(&**step) == work);
        if !alive || !steps.get(checked..).is_some_and(|since| since.iter().all(|step| passes(step, ours))) {
            self.0 = None;
            return None;
        }
        let open = self.0.as_mut()?;
        open.2 = steps.len();
        Some(&open.3)
    }

    /// A landing step of `land` starts with `address`: what goes into the
    /// list's steps (at `place`).
    fn start(&mut self, place: usize, address: u64, land: fn(&Landings)) -> Step {
        let landings: Landings = Arc::new(Mutex::new(vec![address]));
        let work: Box<dyn Fn() + Send> = Box::new({
            let landings = landings.clone();
            move || land(&landings)
        });
        self.0 = Some((place, work_of(&*work), place + 1, landings));
        Step::Host(work, (0, 0))
    }
}

impl HostList {
    /// `address` is landed when the list is submitted, by `land` with the
    /// other addresses of its step: it joins the list's last landing step
    /// if every step recorded since lets it ([`passes`]; `ours`: the copies
    /// a landing writes), else a step starts. Whether it joined.
    pub(crate) fn defer_land(&self, address: u64, ours: &dyn Fn(&Arc<Shadow>) -> bool, land: fn(&Landings)) -> bool {
        let mut deferred = self.deferred();
        let deferred = &mut *deferred;
        if let Some(landings) = deferred.land.joins(&deferred.copies, ours) {
            landings.lock().unwrap_or_else(|e| e.into_inner()).push(address);
            return true;
        }
        let step = deferred.land.start(deferred.copies.len(), address, land);
        deferred.copies.push(step);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: &Arc<Shadow>) -> bool {
        false
    }

    fn landed(landings: &Landings) -> Vec<u64> {
        landings.lock().unwrap().clone()
    }

    #[test]
    fn addresses_join_the_last_step_only_past_steps_that_let_them() {
        let mut open = Open::default();
        let mut steps = vec![Step::Copy(0x1000, 0x2000, 0x10)];
        assert!(open.joins(&steps, &none).is_none());
        let step = open.start(steps.len(), 0x10_0000_0000, |_| {});
        steps.push(step);
        // A fill of the list's upload memory: the next joins.
        steps.push(Step::Fill(0x3000, 0x4000, 0x100, None, super::super::FillFor::Table));
        let landings = open.joins(&steps, &none).unwrap().clone();
        landings.lock().unwrap().push(0x10_0000_1000);
        assert_eq!(landed(&landings), [0x10_0000_0000, 0x10_0000_1000]);
        // Nothing since: still open.
        assert!(open.joins(&steps, &none).is_some());
        // A title buffer copy: closed, and stays so.
        steps.push(Step::Copy(0x5000, 0x6000, 0x10));
        assert!(open.joins(&steps, &none).is_none());
        steps.push(Step::Fill(0x3000, 0x4000, 0x100, None, super::super::FillFor::Table));
        assert!(open.joins(&steps, &none).is_none());
        let step = open.start(steps.len(), 0x10_0000_2000, |_| {});
        steps.push(step);
        assert!(open.joins(&steps, &none).is_some());
        // Work that may write title memory, and another step of ours.
        steps.push(Step::Run(Box::new(|| {})));
        assert!(open.joins(&steps, &none).is_none());
        let step = open.start(steps.len(), 0x10_0000_3000, |_| {});
        steps.push(step);
        steps.push(Step::Host(Box::new(|| {}), (0, 0)));
        assert!(open.joins(&steps, &none).is_none());
    }

    #[test]
    fn a_step_not_there_any_more_is_not_joined() {
        let mut open = Open::default();
        let mut steps = Vec::new();
        let step = open.start(steps.len(), 0x10_0000_0000, |_| {});
        steps.push(step);
        // The list's steps were reset and another step took the place.
        steps.clear();
        steps.push(Step::Host(Box::new(|| {}), (0, 0)));
        assert!(open.joins(&steps, &none).is_none());
        assert!(open.joins(&[], &none).is_none());
    }

    #[test]
    fn the_step_lands_its_addresses_in_order() {
        static LANDED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let mut open = Open::default();
        let step = open.start(0, 7, |landings| LANDED.lock().unwrap().extend(landings.lock().unwrap().iter()));
        let steps = vec![step];
        open.joins(&steps, &none).unwrap().lock().unwrap().push(9);
        open.joins(&steps, &none).unwrap().lock().unwrap().push(8);
        let Step::Host(work, range) = &steps[0] else { panic!("a step of ours") };
        assert_eq!(*range, (0, 0));
        work();
        assert_eq!(*LANDED.lock().unwrap(), [7, 9, 8]);
    }
}
