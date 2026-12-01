//! The drawing queue's calls on a thread of their own (`VICTORY_SEND_THREAD=1`,
//! off by default).
//!
//! `ExecuteCommandLists`, `Signal` and `Wait` on the queue everything of ours
//! runs on cost the submitting thread 2.8 to 3.1 ms a frame in some 24
//! executes (a timeline of 2026-11-29, at the load-in point with ray tracing
//! on), and that thread is the one the frame waits for. None of them answers
//! anything the caller uses: they go into a line here, in the order they are
//! made, and one thread makes them on the queue in that order. So the queue
//! sees what it saw, only a little later.
//!
//! Whoever must have what was given to the queue on it before a call of its
//! own (the swap chain's present, tile mappings, a read in order with the
//! lists) asks for the queue through [`HostQueue::ordered`], which waits
//! until the line is empty. A list object reset with a new allocator while
//! its last execute may still be in the line waits the same way
//! ([`HostQueue::settle_line`]).
//!
//! What it does not change: when the card runs them (the queue's own order),
//! and when the fences say they ran; a fence is set later at most by the
//! time the line takes.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// `VICTORY_SEND_THREAD=1`.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_THREAD").is_some_and(|v| v == "1"))
}

enum Op {
    Execute(Vec<Option<ID3D12CommandList>>),
    Signal(ID3D12Fence, u64),
    Wait(ID3D12Fence, u64),
    /// Work that must come to the queue in this place of the line (the
    /// present, [`HostQueue::run`]).
    Run(Box<dyn FnOnce() + Send>),
}

struct Line {
    ops: VecDeque<Op>,
    /// An op is being made on the queue.
    busy: bool,
}

struct Fifo {
    line: Mutex<Line>,
    more: Condvar,
    empty: Condvar,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Op {}

/// Since the last line: ops made, their microseconds on the thread, waits
/// for the line to be empty and their microseconds, the most ops in the line.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl Fifo {
    fn push(&self, op: Op) {
        let mut line = self.line.lock().unwrap_or_else(|e| e.into_inner());
        line.ops.push_back(op);
        STATS[4].fetch_max(line.ops.len() as u64, Relaxed);
        drop(line);
        self.more.notify_one();
    }

    fn settle(&self) {
        let mut line = self.line.lock().unwrap_or_else(|e| e.into_inner());
        if line.ops.is_empty() && !line.busy {
            return;
        }
        let started = std::time::Instant::now();
        let _waiting = crate::timeline::span("the drawing queue's line: waiting until it is empty");
        while !line.ops.is_empty() || line.busy {
            line = self.empty.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        STATS[2].fetch_add(1, Relaxed);
        STATS[3].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    }

    fn serve(&self, queue: &ID3D12CommandQueue) -> ! {
        let mut last_line = std::time::Instant::now();
        loop {
            let op = {
                let mut line = self.line.lock().unwrap_or_else(|e| e.into_inner());
                line.busy = false;
                while line.ops.is_empty() {
                    self.empty.notify_all();
                    line = self.more.wait(line).unwrap_or_else(|e| e.into_inner());
                }
                line.busy = true;
                line.ops.pop_front()
            };
            let Some(op) = op else { continue };
            let started = std::time::Instant::now();
            // SAFETY: our queue; closed lists and live fences, as the caller
            // would have made the call itself.
            let failed = unsafe {
                match &op {
                    Op::Execute(lists) => {
                        let _span =
                            crate::timeline::span("the drawing queue's line: ExecuteCommandLists");
                        queue.ExecuteCommandLists(lists);
                        None
                    }
                    Op::Signal(fence, value) => queue.Signal(fence, *value).err(),
                    Op::Wait(fence, value) => queue.Wait(fence, *value).err(),
                    Op::Run(_) => None,
                }
            };
            if let Op::Run(work) = op {
                let _span = crate::timeline::span("the drawing queue's line: work in its place");
                work();
            } else {
                drop(op);
            }
            STATS[0].fetch_add(1, Relaxed);
            STATS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            if let Some(e) = failed {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 4 {
                    tracing::warn!(error = %e, "the drawing queue's line: a signal or wait failed");
                }
            }
            if last_line.elapsed().as_secs_f64() >= 10.0 {
                let secs = last_line.elapsed().as_secs_f64();
                last_line = std::time::Instant::now();
                let [ops, us, settles, settle_us, most] =
                    std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
                tracing::info!(
                    "the drawing queue's calls on a thread of their own (VICTORY_SEND_THREAD=1), a second: {:.0} made in {:.2} ms; \
                     {:.1} waits until the line was empty, {:.2} ms; at most {most} in the line",
                    ops as f64 / secs,
                    us as f64 / 1000.0 / secs,
                    settles as f64 / secs,
                    settle_us as f64 / 1000.0 / secs,
                );
            }
        }
    }
}

/// The queue everything of ours runs on: its `ExecuteCommandLists`,
/// `Signal` and `Wait` go through the line with `VICTORY_SEND_THREAD=1`,
/// anything else is the queue's own ([`std::ops::Deref`]).
pub(crate) struct HostQueue {
    queue: ID3D12CommandQueue,
    fifo: Option<Arc<Fifo>>,
}

impl std::ops::Deref for HostQueue {
    type Target = ID3D12CommandQueue;
    fn deref(&self) -> &ID3D12CommandQueue {
        &self.queue
    }
}

#[allow(non_snake_case)]
impl HostQueue {
    pub(crate) fn new(queue: ID3D12CommandQueue) -> HostQueue {
        let fifo = on().then(|| {
            let fifo = Arc::new(Fifo {
                line: Mutex::new(Line { ops: VecDeque::new(), busy: false }),
                more: Condvar::new(),
                empty: Condvar::new(),
            });
            let (theirs, queue) = (fifo.clone(), SendQueue(queue.clone()));
            let made = std::thread::Builder::new().name("victory-send".into()).spawn(move || {
                let queue = queue;
                theirs.serve(&queue.0)
            });
            match made {
                Ok(_) => {
                    tracing::info!("the drawing queue's calls go to a thread of their own (VICTORY_SEND_THREAD=1)");
                    Some(fifo)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "no thread for the drawing queue's calls: they are made where they are asked for");
                    None
                }
            }
        });
        HostQueue {
            queue,
            fifo: fifo.flatten(),
        }
    }

    /// The queue's `ExecuteCommandLists`, in the line.
    ///
    /// # Safety
    /// As the queue's: closed lists of this device.
    pub(crate) unsafe fn ExecuteCommandLists(&self, lists: &[Option<ID3D12CommandList>]) {
        match &self.fifo {
            Some(fifo) => fifo.push(Op::Execute(lists.to_vec())),
            // SAFETY: the caller's.
            None => unsafe { self.queue.ExecuteCommandLists(lists) },
        }
    }

    /// The queue's `Signal`, in the line (an error is said there).
    ///
    /// # Safety
    /// As the queue's.
    pub(crate) unsafe fn Signal(
        &self,
        fence: &ID3D12Fence,
        value: u64,
    ) -> windows::core::Result<()> {
        match &self.fifo {
            Some(fifo) => {
                fifo.push(Op::Signal(fence.clone(), value));
                Ok(())
            }
            // SAFETY: the caller's.
            None => unsafe { self.queue.Signal(fence, value) },
        }
    }

    /// The queue's `Wait`, in the line (an error is said there).
    ///
    /// # Safety
    /// As the queue's.
    pub(crate) unsafe fn Wait(&self, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        match &self.fifo {
            Some(fifo) => {
                fifo.push(Op::Wait(fence.clone(), value));
                Ok(())
            }
            // SAFETY: the caller's.
            None => unsafe { self.queue.Wait(fence, value) },
        }
    }

    /// `work` done by the line's thread in this place of the line, after what
    /// was given to the queue before it and before what comes after; or here
    /// and now without the line (false).
    pub(crate) fn run(&self, work: Box<dyn FnOnce() + Send>) -> bool {
        match &self.fifo {
            Some(fifo) => {
                fifo.push(Op::Run(work));
                true
            }
            None => {
                work();
                false
            }
        }
    }

    /// Whether the queue's calls go through the line.
    pub(crate) fn lined(&self) -> bool {
        self.fifo.is_some()
    }

    /// Waits until everything given to the line is on the queue.
    pub(crate) fn settle_line(&self) {
        if let Some(fifo) = &self.fifo {
            fifo.settle();
        }
    }

    /// The queue itself, for a call that must come after everything given
    /// to it so far (the present, tile mappings, reads in order).
    pub(crate) fn ordered(&self) -> &ID3D12CommandQueue {
        self.settle_line();
        &self.queue
    }
}

struct SendQueue(ID3D12CommandQueue);
// SAFETY: D3D12 queues are free-threaded.
unsafe impl Send for SendQueue {}
