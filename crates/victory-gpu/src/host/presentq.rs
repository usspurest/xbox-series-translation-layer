//! The swap chain on a queue of its own, presented on a thread of its own
//! (`VICTORY_PRESENT_QUEUE=1`, off by default).
//!
//! With frame generation on, the swap chain's Present waits in the driver
//! until the card has done with the frame (Streamline blocks the presenting
//! queue until frame generation's work is done, and only Vulkan can be told
//! otherwise): 9 to 12 ms of every frame of the submitting thread, the one
//! the frame waits for (timelines and a profile of 2026-11-30). On one queue
//! nothing could be given to the card meanwhile either: the next frame's
//! lists had to come after the present, so the card then stood idle waiting
//! for them.
//!
//! Here everything of ours runs on a queue (B, `Host::queue`) and the swap
//! chain is made on another (A, the one Streamline proxies). Per frame, in
//! B's order: a signal that the frame is done, then a wait until A has
//! presented it; on A, by the present thread: a wait for that signal, the
//! copy of the frame into the back buffer, frame generation's tags, Present,
//! and the signal B waits for. So the card does the same in the same order
//! (frame generation reads the frame after it is done and before the next
//! frame's lists write what it reads), and the submitting thread gives B the
//! next frame's lists while the present thread waits in Present.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};


/// `VICTORY_PRESENT_QUEUE=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_QUEUE").is_some_and(|v| v == "1"))
}

type Job = Box<dyn FnOnce() + Send>;

struct Slot {
    job: Option<Job>,
    busy: bool,
}

/// Since the last line: presents made, their microseconds on the thread,
/// waits for the thread to be idle and their microseconds.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) struct PresentQueue {
    /// A: the swap chain's queue.
    pub(crate) queue: ID3D12CommandQueue,
    /// Signalled on B when a frame's lists are done.
    pub(crate) frame: ID3D12Fence,
    frame_value: AtomicU64,
    /// Signalled on A when a frame is presented.
    pub(crate) done: ID3D12Fence,
    done_value: AtomicU64,
    slot: Arc<(Mutex<Slot>, Condvar)>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PresentQueue {}
// SAFETY: as above.
unsafe impl Sync for PresentQueue {}

impl PresentQueue {
    pub(crate) fn new(
        device: &ID3D12Device,
        queue: ID3D12CommandQueue,
    ) -> windows::core::Result<PresentQueue> {
        // SAFETY: plain object creation.
        let (frame, done): (ID3D12Fence, ID3D12Fence) = unsafe {
            (
                device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            )
        };
        let slot = Arc::new((
            Mutex::new(Slot {
                job: None,
                busy: false,
            }),
            Condvar::new(),
        ));
        let theirs = slot.clone();
        std::thread::Builder::new()
            .name("victory-present".into())
            .spawn(move || serve(&theirs))
            .map_err(|e| windows::core::Error::new(windows::core::HRESULT(-1), e.to_string()))?;
        tracing::info!(
            "the swap chain presents on a queue and a thread of its own (VICTORY_PRESENT_QUEUE=1)"
        );
        Ok(PresentQueue {
            queue,
            frame,
            frame_value: AtomicU64::new(0),
            done,
            done_value: AtomicU64::new(0),
            slot,
        })
    }

    /// The value the next frame-done signal (on B) is given.
    pub(crate) fn next_frame(&self) -> u64 {
        self.frame_value.fetch_add(1, Relaxed) + 1
    }

    /// The value the next present-done signal (on A) is given.
    pub(crate) fn next_done(&self) -> u64 {
        self.done_value.fetch_add(1, Relaxed) + 1
    }

    /// The last present-done value the card reached.
    pub(crate) fn completed(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.done.GetCompletedValue() }
    }

    /// `job` for the present thread, after the one before it.
    pub(crate) fn hand(&self, job: Job) {
        let (lock, moved) = &*self.slot;
        let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        while slot.job.is_some() {
            slot = moved.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
        slot.job = Some(job);
        drop(slot);
        moved.notify_all();
    }

    /// Waits until the present thread has done what it was given.
    pub(crate) fn idle(&self) {
        let (lock, moved) = &*self.slot;
        let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        if slot.job.is_none() && !slot.busy {
            return;
        }
        let started = std::time::Instant::now();
        let _waiting = crate::timeline::span("waiting for the present thread");
        while slot.job.is_some() || slot.busy {
            slot = moved.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
        STATS[2].fetch_add(1, Relaxed);
        STATS[3].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    }
}

fn serve(slot: &(Mutex<Slot>, Condvar)) -> ! {
    let (lock, moved) = slot;
    let mut last_line = std::time::Instant::now();
    loop {
        let job = {
            let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
            slot.busy = false;
            moved.notify_all();
            while slot.job.is_none() {
                slot = moved.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
            slot.busy = true;
            let job = slot.job.take();
            moved.notify_all();
            job
        };
        let started = std::time::Instant::now();
        if let Some(job) = job {
            let _span = crate::timeline::span("the present thread: a present");
            job();
        }
        STATS[0].fetch_add(1, Relaxed);
        STATS[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        if last_line.elapsed().as_secs_f64() >= 10.0 {
            let secs = last_line.elapsed().as_secs_f64();
            last_line = std::time::Instant::now();
            let [n, us, idles, idle_us] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
            tracing::info!(
                "the present thread (VICTORY_PRESENT_QUEUE=1), a second: {:.1} presents in {:.2} ms; the submitting thread waited for it {:.1} times, {:.2} ms",
                n as f64 / secs,
                us as f64 / 1000.0 / secs,
                idles as f64 / secs,
                idle_us as f64 / 1000.0 / secs,
            );
        }
    }
}

// What the present thread does with a frame, moved here from `host.rs` (its size).

use super::*;

/// A frame for the present thread (`VICTORY_PRESENT_QUEUE=1`,
/// [`Host::present_on`]).
pub(super) struct PresentJob {
    pub(super) texture: ID3D12Resource,
    pub(super) state: u32,
    pub(super) over: Option<(ID3D12Resource, u32)>,
    pub(super) size: [u32; 2],
    pub(super) frame: u64,
    /// What our queue signals on [`presentq::PresentQueue::frame`] once the
    /// frame is done, and what the swap chain's queue then signals on
    /// [`presentq::PresentQueue::done`] once it is presented.
    pub(super) frame_done: u64,
    pub(super) presented: u64,
}

// SAFETY: D3D12 objects are free-threaded; only the present thread touches
// these.
unsafe impl Send for PresentJob {}

impl Host {
    /// The present thread's half of [`Host::present_over`]
    /// (`VICTORY_PRESENT_QUEUE=1`): the back buffer, the copy into it and the
    /// present on the swap chain's queue, behind a wait until our queue has
    /// done the frame; then the signal our queue's next lists wait for. The
    /// submitting thread is not waited for, nor waits for this.
    pub(super) fn present_on(&self, job: PresentJob) {
        let Some(present) = &self.present else { return };
        // (Whatever happens, our queue's wait must be met: it holds every
        // later list of ours.)
        let release = |why: &str| {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    why,
                    frame = job.frame,
                    "the present thread: a frame not shown"
                );
            }
            // SAFETY: our queue and fences.
            unsafe {
                let _ = present.queue.Wait(&present.frame, job.frame_done);
                let _ = present.queue.Signal(&present.done, job.presented);
            }
        };
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = presenter.as_mut() else {
            return release("no swap chain");
        };
        let texture = &job.texture;
        let state = D3D12_RESOURCE_STATES(job.state as i32);
        // SAFETY: our swap chain, lists, queue and fences; a live source
        // texture our queue does not write before `done` passes `presented`.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return release("no back buffer");
            };
            // A list whose last present the swap chain's queue has made.
            let finished = present.completed();
            let slot = p
                .ahead
                .iter()
                .position(|(_, flown)| *flown <= finished)
                .or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                });
            let Some(i) = slot else {
                return release("no list for the copy");
            };
            let copy = &p.ahead[i].0;
            copy.reset();
            let list = &copy.list;
            let turned = state != D3D12_RESOURCE_STATE_COPY_SOURCE;
            let mut barriers = vec![transition(
                &back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )];
            if turned {
                barriers.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
            }
            list.ResourceBarrier(&barriers);
            let over = job.over.as_ref().map(|(t, s)| (t, *s));
            let laid = over.and_then(|(ui, ui_state)| {
                crate::compose::record(&self.device, list, texture, ui, ui_state)
            });
            if let Some(laid) = &laid {
                copy.keep(laid);
            }
            list.CopyResource(&back, laid.as_ref().unwrap_or(texture));
            let mut barriers = vec![transition(
                &back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PRESENT,
            )];
            if turned {
                barriers.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
            }
            list.ResourceBarrier(&barriers);
            crate::passtime::mark(
                list,
                crate::passtime::label("the present: the frame copied to the back buffer"),
            );
            crate::passtime::frame(list);
            copy.close();
            let cmd: Option<ID3D12CommandList> = copy.list.cast().ok();
            p.ahead[i].1 = job.presented;
            // (`VICTORY_TAG_NOW`: the slot's list for frame generation's
            // input copies; free when the slot is.)
            let tag_list = if crate::streamline::tag_now() {
                while p.tags_ahead.len() <= i {
                    match self.new_list() {
                        Ok(list) => {
                            list.close();
                            p.tags_ahead.push(list);
                        }
                        Err(_) => break,
                    }
                }
                p.tags_ahead.get(i).map(|t| {
                    t.reset();
                    t.list.clone()
                })
            } else {
                None
            };
            let swap_chain = p.swap_chain.clone();
            p.meter.frame(p.hwnd);
            drop(presenter);
            if let Err(e) = present.queue.Wait(&present.frame, job.frame_done) {
                tracing::warn!(error = %e, "the present thread: the wait for the frame failed");
            }
            if let Some(cmd) = cmd {
                present.queue.ExecuteCommandLists(&[Some(cmd)]);
            }
            if let Some(tags) = tag_list {
                // Frame generation's inputs copied now, on the swap chain's
                // queue behind the frame; our queue goes on once they are.
                let presenting = crate::streamline::present_begins_on(
                    job.frame,
                    crate::streamline::Planes {
                        base: (&job.texture, job.state),
                        overlay: job.over.as_ref().map(|(t, s)| (t, *s)),
                        size: job.size,
                    },
                    tags.as_raw(),
                );
                if tags.Close().is_ok()
                    && let Ok(list) = tags.cast::<ID3D12CommandList>()
                {
                    present.queue.ExecuteCommandLists(&[Some(list)]);
                }
                if let Err(e) = present.queue.Signal(&present.done, job.presented) {
                    tracing::warn!(error = %e, "the present thread: the signal ahead of the present failed");
                }
                let called = crate::streamline::present_called(&presenting);
                let _ = swap_chain.Present(present_sync(), DXGI_PRESENT(0));
                crate::streamline::present_returned(called);
                crate::streamline::present_ends(presenting);
                return;
            }
            PresentAside {
                swap_chain,
                base: (job.texture.clone(), job.state),
                overlay: job.over.clone(),
                size: job.size,
                frame: job.frame,
            }
            .present();
            if let Err(e) = present.queue.Signal(&present.done, job.presented) {
                tracing::warn!(error = %e, "the present thread: the signal after the present failed");
            }
        }
    }
}

/// What [`present_aside`] gives the line's thread.
pub(super) struct PresentAside {
    pub(super) swap_chain: IDXGISwapChain3,
    pub(super) base: (ID3D12Resource, u32),
    pub(super) overlay: Option<(ID3D12Resource, u32)>,
    pub(super) size: [u32; 2],
    pub(super) frame: u64,
}

// SAFETY: D3D12 and DXGI objects are free-threaded; the line's thread is the
// only one that touches these.
unsafe impl Send for PresentAside {}

impl PresentAside {
    pub(super) fn present(self) {
        let presenting = crate::streamline::present_begins(
            self.frame,
            crate::streamline::Planes {
                base: (&self.base.0, self.base.1),
                overlay: self.overlay.as_ref().map(|(t, s)| (t, *s)),
                size: self.size,
            },
        );
        let called = crate::streamline::present_called(&presenting);
        // SAFETY: our swap chain; its frame's copy is on the queue before this.
        let _ = unsafe { self.swap_chain.Present(present_sync(), DXGI_PRESENT(0)) };
        crate::streamline::present_returned(called);
        crate::streamline::present_ends(presenting);
    }
}

/// `VICTORY_PRESENT_SYNC=1..4`: presents wait for that many refreshes of the
/// display, so that on one without variable refresh every frame is shown
/// for the same time (at 120 Hz: 4 is 30 fps, 2 is 60); 0 or unset: shown
/// at the next refresh, as before.
pub(super) fn present_sync() -> u32 {
    static SYNC: OnceLock<u32> = OnceLock::new();
    *SYNC.get_or_init(|| {
        let n = std::env::var("VICTORY_PRESENT_SYNC")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
            .min(4);
        if n > 0 {
            tracing::info!(
                n,
                "presents wait for the display's refreshes (VICTORY_PRESENT_SYNC)"
            );
        }
        n
    })
}
