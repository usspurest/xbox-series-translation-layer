//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are another project's, commit
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// Renderer port #7 (`crate::port_journal`): a mark taken when an entry is
    /// put in the line: the round of the heaps' records begun after that. 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written only
    /// just before the wait was met (by the CPU).
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// Told just before [`Work::go`] of a submission: the highest number of
    /// the line's entries it is made of (those taken along counted).
    fn numbered(&mut self, _highest: u64) {}
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past.
    floors: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Entries of `queue` in the line, one being done counted.
    fn entries_of(&self, queue: usize) -> u64 {
        let state = self.lock();
        state.items.iter().filter(|e| e.queue == queue).count() as u64 + u64::from(state.running == Some(queue))
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if state.items.is_empty() {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours: looked at again every
                        // `VICTORY_LANE_POLL_US` microseconds.
                        let (back, out) = self
                            .work
                            .wait_timeout(state, lane_poll())
                            .unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let (number, queue, runs, mark) = (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
        let parts = entry.what.unfold();
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, what, mark });
        }
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        {
            let state = self.lock();
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                    folded |= e.what.folded();
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
            Some(ask) => W::met(ask),
            // A present comes behind everything given before it.
            None => !shows || *number == first || !super::forces(),
        });
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work whose
                // parts are not known: it may be what is waited for.)
                if folded {
                    return false;
                }
                let state = self.lock();
                if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                    return false;
                }
                (first, true)
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (renderer port #7).
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            let later = W::mark_later();
            self.lock().raise(entry.queue, later);
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let mut state = self.lock();
            state.running = None;
            let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
            Self::unfold(&mut state, at, entry);
            drop(state);
            self.moved.notify_all();
            return true;
        }
        // The highest number of what it is made of.
        let mut highest = entry.number;
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        while runs > 0 && !forced {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                let mut state = self.lock();
                if free {
                    Self::unfold(&mut state, at, next);
                    continue;
                }
                state.items.insert(at, next);
                break;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let waits = what.ask().is_some() && what.raises();
            match entry.what.take_along(what) {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    highest = highest.max(number);
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, what, mark: theirs });
                    break;
                }
            }
        }
        if runs > 0 {
            let floor = self.lock().floor(entry.queue);
            entry.what.marked(mark.max(floor));
            entry.what.numbered(highest);
        }
        entry.what.go(forced);
        {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(usize, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(usize, u64)>),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: the texture and the state its lists leave it in.
    Present(Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>, super::Shown),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, &lists, true);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        if !crate::port_journal::on() {
            return true;
        }
        match self {
            Job::Value(wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::port_journal::set_mark(mark);
    }

    fn numbered(&mut self, highest: u64) {
        SENDING.store(highest, Relaxed);
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => (1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || crate::host::late_met_known(wait) == Some(true)
                    || hosts().any(|list| crate::host::will_meet(list, wait));
                if !met {
                    // (Who could still write it: `Some(false)`, nothing sent and
                    // not run yet does; `None`, a flight in the air may.)
                    let known = crate::host::late_met_known(wait);
                    REFUSED_VALUE_BY[usize::from(known.is_none())].fetch_add(1, Relaxed);
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Relaxed) % 2000 < 6 {
                        tracing::info!(place = ?wait.place(), ?known, parts = count, "a group of submissions ends at a wait for a memory value not met");
                    }
                    REFUSED[REFUSED_VALUE].fetch_add(1, Relaxed);
                    return Err(next);
                }
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value && !signals.iter().any(|&(f, v)| f == fence && v >= value) {
                    REFUSED[REFUSED_FENCE].fetch_add(1, Relaxed);
                    return Err(next);
                }
            }
            &Job::Signal(fence, _) => {
                // (`VICTORY_JOIN_SIGNAL_END`: the group ends here, and the
                // signal lands as soon as the card has done the parts ahead
                // of it, not those joined after it.)
                let end = match signal_end() {
                    1 => crate::fence::asked(fence),
                    2 => true,
                    _ => false,
                };
                if end {
                    SIGNAL_ENDS.fetch_add(1, Relaxed);
                    return Err(next);
                }
            }
            Job::Run(_, more, order) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if count >= most {
                    REFUSED[REFUSED_PARTS].fetch_add(1, Relaxed);
                    return Err(next);
                }
                if lists.1.len() + runs.len() > most_lists {
                    REFUSED[REFUSED_LISTS].fetch_add(1, Relaxed);
                    return Err(next);
                }
                if !crate::host::joinable(hosts(), &runs) {
                    REFUSED[REFUSED_NOT].fetch_add(1, Relaxed);
                    return Err(next);
                }
            }
            Job::Present(..) => {
                REFUSED[REFUSED_PRESENT].fetch_add(1, Relaxed);
                return Err(next);
            }
            Job::Joined(..) | Job::Lists(..) => {
                REFUSED[REFUSED_KIND].fetch_add(1, Relaxed);
                return Err(next);
            }
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(fence, value) => {
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(texture, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    super::show(&texture.texture, state, shown);
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone, and its number.)
        crate::port_journal::set_mark(0);
        SENDING.store(u64::MAX, Relaxed);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present.
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// `VICTORY_JOIN_SIGNAL_END=<1|2>` (off by default): a group of submissions
/// prepared together ([`Job::take_along`]) ends at a signal of the title's
/// on a fence a CPU of the title spins on (1, `crate::fence::asked`), or at
/// any signal (2). A signal taken along is set only once the whole group has
/// run: the title's game thread spun 26 ms a frame on its main queue's fence,
/// whose values were set three at a time (a timeline of 2026-11-30).
fn signal_end() -> u8 {
    static END: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *END.get_or_init(|| {
        let end = std::env::var("VICTORY_JOIN_SIGNAL_END")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0)
            .min(2);
        if end > 0 {
            tracing::info!(
                end,
                "groups of submissions end at the title's signals (VICTORY_JOIN_SIGNAL_END)"
            );
        }
        end
    })
}

/// Since the last frame line: groups ended at a signal ([`signal_end`]).
static SIGNAL_ENDS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_LANE_POLL_US=<us>` (20 to 1000; 1000 unless given): how often the
/// lane looks again at a wait the title's CPU meets by writing memory (a
/// memory value no flight writes), when nothing else wakes it. At 1000 the
/// submitting thread found such a value up to a millisecond after the title
/// wrote it, 15 times a frame: 6 ms a frame of its waits stood here in a
/// timeline of 2026-11-29, the thread that bounds the frame.
fn lane_poll() -> Duration {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_micros(*US.get_or_init(|| {
        std::env::var("VICTORY_LANE_POLL_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(1000, |us| us.clamp(20, 1000))
    }))
}

/// Since the last frame line: times what followed a submission in its queue
/// was not taken along with it ([`Job::take_along`]), by why: a wait for a
/// memory value not met, a wait for a fence not met, the most parts, the
/// most lists, not joinable (`crate::host::joinable`), a present, another
/// kind of work.
static REFUSED: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const REFUSED_VALUE: usize = 0;
/// Of the waits for a memory value not met: nothing sent ahead writes the
/// value, and a flight in the air may.
static REFUSED_VALUE_BY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
const REFUSED_FENCE: usize = 1;
const REFUSED_PARTS: usize = 2;
const REFUSED_LISTS: usize = 3;
const REFUSED_NOT: usize = 4;
const REFUSED_PRESENT: usize = 5;
const REFUSED_KIND: usize = 6;
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                if prep_on() {
                    let prep = || {
                        if std::panic::catch_unwind(prep_worker).is_err() {
                            // The submissions' own refreshes do it all, as without it.
                            tracing::warn!("the thread that refreshes textures ahead (VICTORY_PREP_AHEAD=1) panicked: no more refreshes ahead");
                        }
                    };
                    match std::thread::Builder::new().name("victory-prep".into()).spawn(prep) {
                        Ok(_) => tracing::info!(
                            "VICTORY_PREP_AHEAD=1: the textures of submissions in the line are brought up to date by a thread of ours (victory-prep) ahead of their turn; each submission still checks them, and refreshes again what was written since"
                        ),
                        Err(e) => tracing::warn!(error = %e, "no thread to refresh textures ahead (VICTORY_PREP_AHEAD=1)"),
                    }
                }
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

/// Entries of queue `queue` in the line that the host has not been given
/// all of (one being done counts).
pub(super) fn ahead_of(queue: usize) -> u64 {
    LANE.entries_of(queue)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    if crate::list::thin::on() {
        let recordings = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue, [Job::Lists(queue, recordings)]);
        prep_wake();
        room(before + 1);
        return;
    }
    let jobs = jobs_of(this, lists, false);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue, jobs);
    prep_wake();
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line. With `thin`, `lists` are
/// single-use backing shells of thin recordings whose `HostList` is taken
/// without allocating or closing a replacement on `victory-submit`.
fn jobs_of(this: This, lists: &[This], thin: bool) -> Vec<Job> {
    let queue = this as usize;
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = if thin {
            crate::list::detach_thin(&lists[..first])
        } else {
            crate::list::detach(&lists[..first])
        };
        jobs.push(Job::Run(queue, taken, order));
    }
    if first < lists.len() {
        let parts = if thin {
            crate::list::detach_parts_thin(&lists[first..])
        } else {
            crate::list::detach_parts(&lists[first..])
        };
        for (waits, taken, order) in parts {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(fence, value), || {
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(fence as usize, value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(this: This, texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>, shown: super::Shown) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push(this as usize, [Job::Present(texture, shown)]);
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// Whether the textures of submissions in the line are brought up to date
/// ahead of their turn by a thread of ours, `victory-prep`
/// (`VICTORY_PREP_AHEAD=1`; off by default until a drive confirms it).
///
/// The thread that serves the line was found working 34 of a 38 ms frame in
/// release (drive x-wave-pairs), the title waiting 7 ms a frame at presents
/// for it, and the card idle 12-13 ms a frame between submissions, 3-8 ms
/// of it waiting for that preparing (timelines x-timeline11): what a
/// submission's preparing does on another thread, before its turn, is off
/// that path. The textures are: read, hashed and detiled into their
/// staging buffers (4.7 ms a frame over all threads; 26-32 MB a frame
/// hashed, 3.8 MB of them changed and detiled, in the diagnostics drive
/// x-timeline11), each under its own lock, by the same refresh the
/// submission makes (`crate::texture::Staging::prepare_ahead`).
///
/// The order is the line's, unchanged: nothing is taken out of it, sent or
/// signalled here. The submission's own refresh still asks the write watch
/// and the guards about each texture, and reads again what they saw written
/// since, by the title or by us (a buffer copy at an earlier submission, a
/// texture read back at a landing, a CPU write behind a fence the queue
/// waits for). What it leaves to the check ahead is the hash that looks for
/// writes they cannot see (through another view of the pages), and only if
/// that check was made after the title submitted everything being sent
/// (`crate::texture::stands_in`, by [`SENDING`] and the line's next number):
/// the same check at an earlier moment the submission could have been sent
/// at. Such a write between the two is found by the next hash, as one just
/// after a submission's own check is. With the switch a texture's turn to be
/// hashed unasked is taken once, by the first check of its eight frames, not
/// by every check in the first of them (`crate::texture::hash_turn`). The
/// buffer the card copies a texture from is written while earlier
/// submissions are on the card as before (a submission's refresh does that
/// too). Not refreshed ahead: what `crate::texture::Staging::prepare_ahead`
/// leaves out.
pub(super) fn prep_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PREP_AHEAD").is_some_and(|v| v == "1"))
}

/// The highest number of the line's entries in the submission our thread is
/// preparing now ([`Work::numbered`]); `u64::MAX`: it prepares none (and
/// what another thread prepares did not come through the line).
static SENDING: AtomicU64 = AtomicU64::new(u64::MAX);

/// [`SENDING`].
pub(super) fn sending() -> u64 {
    SENDING.load(Relaxed)
}

/// Something to refresh ahead may have come: counted, and the thread woken.
static PREP_WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

/// A submission came into the line, or one there has its lists now
/// (`crate::queue::line_moved`): [`prep_on`]'s thread looks.
pub(super) fn prep_wake() {
    if !prep_on() {
        return;
    }
    *PREP_WAKE.0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    PREP_WAKE.1.notify_one();
}

/// Waits until [`prep_wake`] was called since its count was `seen`, or a
/// few milliseconds: the count now.
fn prep_wait(seen: u64) -> u64 {
    let n = PREP_WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    if *n != seen {
        return *n;
    }
    *PREP_WAKE
        .1
        .wait_timeout(n, Duration::from_millis(5))
        .unwrap_or_else(|e| e.into_inner())
        .0
}

/// Since the last frame line, of [`prep_on`]'s thread: submissions looked at,
/// textures refreshed ahead, of them detiled, bytes read, microseconds, staging
/// buffers passed over, looks that found a list's steps busy, and the longest
/// hold of the line's lock (microseconds).
static PREP: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const PREP_RUNS: usize = 0;
const PREP_TEXTURES: usize = 1;
const PREP_DETILED: usize = 2;
const PREP_BYTES: usize = 3;
const PREP_US: usize = 4;
const PREP_PASSED: usize = 5;
const PREP_BUSY: usize = 6;
const PREP_HELD: usize = 7;

/// What a look ahead makes of an entry of the line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ahead {
    /// A submission, or parts of one, whose lists are known.
    Lists,
    /// One whose lists are still being translated: looked at once they are.
    Translating,
    Present,
    /// A wait or a signal: nothing to refresh.
    Other,
}

/// The place of the entry to look at next of `entries` (number and kind, in
/// the line's order): the first submission whose number is neither in `done`
/// (looked at whole) nor in `tried` (this time round, a list was busy),
/// before the second present: this frame's and the next one's, no further
/// (what the title writes for later frames would be refreshed again).
/// `done` keeps only the numbers still in the line (the parts a submission
/// unfolds into share its number: looked at with it).
fn ahead_place(entries: &[(u64, Ahead)], done: &mut Vec<u64>, tried: &[u64]) -> Option<usize> {
    let oldest = entries.first().map_or(u64::MAX, |e| e.0);
    done.retain(|&n| n >= oldest);
    let mut presents = 0;
    for (at, &(number, kind)) in entries.iter().enumerate() {
        match kind {
            Ahead::Present => {
                presents += 1;
                if presents == 2 {
                    return None;
                }
            }
            Ahead::Lists if !done.contains(&number) && !tried.contains(&number) => return Some(at),
            _ => {}
        }
    }
    None
}

impl Lane<Job> {
    /// Takes the staging buffers of the next submission to look at
    /// ([`ahead_place`]) into `out`, each once by `seen`, with the line held
    /// for that one submission only. Its number, whether all of its lists
    /// could be looked at, and the line's next number (everything below it
    /// was submitted before this look); `None` if there is none to look at.
    ///
    /// `seen` holds what was taken since the line's next number was `top`:
    /// emptied when something has come into the line since, for which a
    /// hash made before does not stand in.
    fn ahead(
        &self,
        done: &mut Vec<u64>,
        tried: &[u64],
        (seen, top): (&mut std::collections::HashSet<usize>, &mut u64),
        out: &mut Vec<std::sync::Arc<crate::texture::Staging>>,
    ) -> Option<(u64, bool, u64)> {
        let state = self.lock();
        let held = Instant::now();
        if *top != state.next {
            *top = state.next;
            seen.clear();
        }
        let entries: Vec<(u64, Ahead)> = state
            .items
            .iter()
            .map(|e| {
                let kind = match &e.what {
                    Job::Run(..) | Job::Joined(..) => Ahead::Lists,
                    Job::Lists(_, recordings) if recordings.iter().all(|r| r.done()) => {
                        Ahead::Lists
                    }
                    Job::Lists(..) => Ahead::Translating,
                    Job::Present(..) => Ahead::Present,
                    Job::Wait(..) | Job::Value(..) | Job::Signal(..) => Ahead::Other,
                };
                (e.number, kind)
            })
            .collect();
        let at = ahead_place(&entries, done, tried)?;
        let entry = &state.items[at];
        let whole = match &entry.what {
            Job::Run(_, lists, order) | Job::Joined(_, lists, order, ..) => order
                .iter()
                .all(|&i| lists[i].host().textures_ahead(seen, out)),
            Job::Lists(_, recordings) => recordings.iter().all(|r| {
                // SAFETY: translated to its end (above), and the line is held:
                // the unfolding that detaches its lists waits for it.
                unsafe { crate::list::hosts_in(r.back(), |host| host.textures_ahead(seen, out)) }
            }),
            _ => true,
        };
        PREP[PREP_HELD].fetch_max(held.elapsed().as_micros() as u64, Relaxed);
        Some((entry.number, whole, state.next))
    }
}

/// [`prep_on`]'s thread: looks at the line whenever something came into it,
/// and refreshes the textures of the submissions there ahead of their turn.
fn prep_worker() {
    crate::cores::keep_helper_on_fast_cores("victory-prep");
    let mut priority = crate::cores::Priority::new();
    let mut done: Vec<u64> = Vec::new();
    let mut tried: Vec<u64> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut seen_top = 0;
    let mut todo = Vec::new();
    let mut asked = 0;
    loop {
        priority.rest();
        asked = prep_wait(asked);
        priority.keep();
        // (What two submissions share is refreshed ahead once a round.)
        seen.clear();
        tried.clear();
        while let Some((number, whole, top)) =
            LANE.ahead(&mut done, &tried, (&mut seen, &mut seen_top), &mut todo)
        {
            PREP[PREP_RUNS].fetch_add(1, Relaxed);
            if whole {
                done.push(number);
            } else {
                PREP[PREP_BUSY].fetch_add(1, Relaxed);
                tried.push(number);
            }
            if todo.is_empty() {
                continue;
            }
            let began = Instant::now();
            let _prep = crate::timeline::span("prep ahead: textures of a submission in the line");
            for staging in todo.drain(..) {
                match staging.prepare_ahead(top) {
                    Some((read, detiled)) => {
                        PREP[PREP_TEXTURES].fetch_add(1, Relaxed);
                        PREP[PREP_DETILED].fetch_add(u64::from(detiled), Relaxed);
                        PREP[PREP_BYTES].fetch_add(read as u64, Relaxed);
                    }
                    None => {
                        PREP[PREP_PASSED].fetch_add(1, Relaxed);
                    }
                }
            }
            PREP[PREP_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
    }
}

/// [`prep_on`]'s part of the frame-rate line.
fn prep_line(frames: f64) {
    if !prep_on() {
        return;
    }
    let p: Vec<f64> = PREP.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let s = crate::texture::PREP_SEND
        .each_ref()
        .map(|s| s.swap(0, Relaxed) as f64);
    let mb = |bytes: f64| bytes / 1048576.0 / frames;
    tracing::info!(
        "refreshed ahead, per frame (VICTORY_PREP_AHEAD=1): {:.1} submissions looked at while the line held them, \
         {:.1} textures checked ahead ({:.1} of them detiled, {:.1} MB read) in {:.2} ms on victory-prep, {:.1} passed \
         over (read once, levels on demand, a partial delta's plan, a video's planes), {:.2} looks found a list's steps \
         busy, the line's lock held {:.0} us at most; hashed ahead {:.1} MB as written, {:.1} MB as hot, {:.1} MB for \
         their turn; at the submissions: {:.1} checks a hash ahead stood in for, {:.1} MB still hashed there as \
         written, {:.1} MB as hot, {:.1} MB for their turn; of the textures detiled ahead {:.1} found nothing new at \
         their submission, {:.1} were detiled again (written since)",
        p[PREP_RUNS] / frames,
        p[PREP_TEXTURES] / frames,
        p[PREP_DETILED] / frames,
        mb(p[PREP_BYTES]),
        p[PREP_US] / 1000.0 / frames,
        p[PREP_PASSED] / frames,
        p[PREP_BUSY] / frames,
        p[PREP_HELD],
        mb(s[6]),
        mb(s[7]),
        mb(s[8]),
        s[2] / frames,
        mb(s[3]),
        mb(s[4]),
        mb(s[5]),
        s[0] / frames,
        s[1] / frames,
    );
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    prep_line(frames);
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms; threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
    let r: Vec<f64> = REFUSED
        .iter()
        .map(|r| r.swap(0, Relaxed) as f64 / frames)
        .collect();
    let why = crate::host::join_whys().map(|n| n as f64 / frames);
    let by = [0, 1].map(|i| REFUSED_VALUE_BY[i].swap(0, Relaxed) as f64 / frames);
    tracing::info!("{}", crate::draw::tables_line(frames));
    tracing::info!(
        "what ended a group of submissions prepared together, per frame: a wait for a memory value not met {:.1} (nothing sent          ahead writes it {:.1}, a flight in the air may {:.1}), a wait for a fence not met {:.1}, the most parts {:.1} (VICTORY_JOIN_PARTS), the most lists {:.1} (VICTORY_JOIN_LISTS), the next not          joinable {:.1} (it copies or runs on the CPU {:.1}, it reads on the CPU what those ahead write {:.1}), a present {:.1},          another kind of work {:.1}, a signal (VICTORY_JOIN_SIGNAL_END) {:.1}; the rest ended with nothing behind them in the line",
        r[REFUSED_VALUE],
        by[0],
        by[1],
        r[REFUSED_FENCE],
        r[REFUSED_PARTS],
        r[REFUSED_LISTS],
        r[REFUSED_NOT],
        why[0],
        why[1],
        r[REFUSED_PRESENT],
        r[REFUSED_KIND],
        SIGNAL_ENDS.swap(0, Relaxed) as f64 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..))
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }

    /// A look ahead takes the submissions in the line's order, each once,
    /// passes over waits, signals and lists still being translated, comes
    /// back to a busy one only in the next round, and stops at the second
    /// present.
    #[test]
    fn a_look_ahead_takes_each_submission_once_up_to_the_next_frames_present() {
        use Ahead::*;
        let line = [
            (3, Other),
            (4, Lists),
            (5, Translating),
            (6, Lists),
            (7, Present),
            (8, Lists),
            (9, Present),
            (10, Lists),
        ];
        let mut done = vec![1, 2, 4];
        // Numbers no longer in the line are forgotten; 4 was looked at whole.
        assert_eq!(ahead_place(&line, &mut done, &[]), Some(3));
        assert_eq!(done, [4]);
        done.push(6);
        // 8 was busy this round: not again until the next.
        assert_eq!(
            ahead_place(&line, &mut done, &[8]),
            None,
            "nothing before the second present is left"
        );
        assert_eq!(ahead_place(&line, &mut done, &[]), Some(5));
        done.push(8);
        assert_eq!(
            ahead_place(&line, &mut done, &[]),
            None,
            "10 is behind the second present"
        );
        // Once translated, 5 is looked at.
        let line = [(5, Lists), (6, Lists), (7, Present)];
        assert_eq!(ahead_place(&line, &mut done, &[]), Some(0));
        // The parts a submission unfolds into share its number: done with it.
        let line = [(6, Lists), (6, Other), (6, Lists), (7, Present)];
        assert_eq!(ahead_place(&line, &mut done, &[]), None);
        assert_eq!(ahead_place(&[], &mut done, &[]), None);
        assert!(done.is_empty(), "an empty line forgets them all");
    }
}
