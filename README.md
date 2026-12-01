<div align="center">

# Xbox Series translation layer · NVIDIA RT hybrid

**Xbox Series titles running natively on Windows, with ray tracing on the RT cores and a card-memory system that keeps a 16 GB card under its budget.**

![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)
![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6?logo=windows&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX-76B900?logo=nvidia&logoColor=white)
![Rust](https://img.shields.io/badge/Rust-pinned%20toolchain-000000?logo=rust&logoColor=white)
![DLSS](https://img.shields.io/badge/DLSS-SR%20%2B%20Ray%20Reconstruction-76B900?logo=nvidia&logoColor=white)
![Status](https://img.shields.io/badge/status-experimental-orange)

</div>

> [!WARNING]
> **Unless your rig matches or exceeds mine (see "Test system" below), I wouldn't expect this to perform as well as my footage.**

> [!NOTE]
> **No game files are in this repository, and none are needed to build it.** You supply your own legally
> obtained copy of the title. This project is not affiliated with or endorsed by any game's developer or
> publisher, or by Microsoft or NVIDIA.

## At a glance

| | |
|---|---|
| **What it is** | A loader, runtime services, a Direct3D 12 back end and a GPU shader translator that run an Xbox Series title on a Windows PC |
| **Ray tracing** | The title's own ray tracing, with the card's RT hardware finding candidates for its BVH walks |
| **Card memory** | **0** samples over budget in the last pass drive (was 18-19), peak **14.7 GB** on a 16 GB card (was 16.9 GB) |
| **Idle-texture sweep** | **1.94 GB** freed in one 20-second lap, at **0.41 µs** a texture |
| **Frame rate** | **22 fps** median in the dense city (low 14.8), Series X profile, 1440p, DLSS Quality + RR |
| **Switches** | Every new behaviour behind a `VICTORY_*` switch; one script sets the exact tested set |

## How it fits together

```mermaid
flowchart LR
  T["Title code<br/>(runs natively on the CPU)"] --> H["victory-hle<br/>console system services,<br/>re-implemented"]
  T --> L["Title command lists"]
  L --> G["victory-gpu<br/>lists translated on our threads;<br/>title memory copied to the card"]
  S["Title shaders<br/>(console GPU code)"] --> X["victory-shader<br/>translator to DXIL"]
  X --> G
  G --> D["Direct3D 12<br/>on an NVIDIA RTX card"]
  R["Title's ray tracing<br/>(its BVH builder and walks)"] --> RG["Ray guide<br/>host BLAS/TLAS, RayQuery"]
  RG --> D
  D --> U["DLSS SR + RR<br/>(NVIDIA Streamline)"]
```

## Test system

| | |
|---|---|
| GPU | RTX 4080 SUPER 16 GB (driver 617.42) |
| CPU | Ryzen 9 7900X3D (12 cores, 24 threads) |
| RAM | 32 GB DDR5-6600 |
| OS | Windows 11 (26200) |
| Settings | Series X profile, 1440p output, DLSS Quality + Ray Reconstruction, ray tracing on, frame generation off |

## Status

Figures come from the runtime's own log, sampled every 5 seconds, on the test system above. Each one says
which build and drive it is from.

### Frame rate

| Where (build) | Ray Reconstruction | Median fps | Low (10th percentile) |
|---|---|---|---|
| Dense city, normal driving (this build) | on | **22.0** | **14.8** |
| Heaviest city stretches (this build) | on | 14-20 | 9-10 in short spikes |
| A whole drive, city approach included (an earlier build of this fork) | off | **25.5** | - |

- **The host adds the rest.** Frame preparation is about 26-33 ms in normal driving and
 40-51 ms in the heaviest stretches. There the title's BVH builder surges to 450-580 dispatches a frame,
 and eight recording threads wait on one global memory lock for up to 23 ms a frame.
- **The card is busy most of the frame.** Per-pass GPU timing (this build, 12-01, averaged over every
 window): 38.2 ms busy steady and 53.8 ms late, against 6.2 / 12.3 ms waiting for the host. Host-side
 work can buy at most about 6 / 12 ms; about 72 % of the late growth is the guided ray walks.
- **Frame generation** works, but at this base rate it costs about 3.5 real fps and switches itself off
 when the card runs out of memory, so the tested set leaves it off.

### Card memory: the last two builds on the same downtown route

"Before" is the keep-free build with the hard stop and the live sweep (kf3); "after" adds the clock walk
and the urgent sweep (this build). All of the new memory switches were on together in both drives.

| | Before | After |
|---|---|---|
| Samples more than 200 MB over the budget Windows gives us | 18-19 of 91 | **0 of 73** |
| Peak card use (16 GB card, 16,384 MB) | 16,948 MB (over the card) | **14,667 MB** |
| Texture blocks made with no room left | 68 | **22** (0 for copies) |
| Free space left inside texture blocks at the end | about 45 MB | **1,210 MB** |
| Idle textures freed per sweep pass ("before": a firefight drive) | 4 | **about 980** (28,742 in one 20 s lap, 1.94 GB) |
| Sweep cost per texture looked at | about 3.5 µs | **0.41 µs** |
| Crashes / device losses | 0 | 0 |

Earlier builds of this fork crashed in the same area with "out of memory" device losses, and textures the
card had no room for stayed black for good. The "after" drive lasted 6 min 11 s in the world, short of the
8 minutes a pass drive normally needs; it covered the same area.

### What changed for the player

- **Ray tracing on the RT cores.** Host BLAS/TLAS built from the title's geometry; RayQuery guides the
 title's own BVH walks (`VICTORY_RAY_GUIDE`, ported ). The title's structure
 builder runs (`VICTORY_BVH_BUILDER=1`), so rays walk real structures.
- **No more boiling light indoors.** The screen probes' shading-bin program (one 64-lane program)
 shaded ray hits in the wrong bin on 32-lane hardware, differently every frame. It now runs in the exact
 paired form (built on a ported paired form). Found by narrowing in-game captures down to that one program.
 This one is **on by default**: it is in the default list of paired programs (`VICTORY_WAVE_PAIRS_ONLY=`
 with an empty value turns the list off).
- **No more permanent black textures.** When the card is full a texture gets its small mip levels
 instead of nothing (`VICTORY_SMALL_WHEN_FULL`; 80,433 made small in one drive, all grown back), behind a
 keep-free reserve, a hard stop at the real budget (`VICTORY_SMALL_HARD_STOP`) and an emergency reserve
 for textures a draw needs right now (`VICTORY_SMALL_RESERVE_MB`, `VICTORY_MUST_SMALL`).
- **An idle sweep that keeps up** (`VICTORY_SWEEP_LIVE`, `VICTORY_SWEEP_CLOCK`, `VICTORY_SWEEP_URGENT`).
 The old sweep copied and sorted a 16,384-entry window every pass and ran out of time after a few hundred
 entries; the clock walk resumes where it stopped, with no copy and no sort, and runs early whenever a
 block has to be made with no room left.
- **Fewer black flashes:** a texture slot found stale is replaced only after the frames already in
 flight finish (`VICTORY_STALE_FLIP`), instead of being nulled while the card may still read it.
- **Faster refreshes and copies:** refresh coalescing and heap skip () and the other ports
 above.
- **Measured, not guessed:** counters for card memory by owner, texture blocks by allocation path,
 duplicate copies, the sweep's reasons for keeping each texture, lock wait against hold, per-pass GPU
 time, and an outside logger for the whole card's memory.

### How a texture finds room now

```mermaid
flowchart TD
  A["A draw needs a texture"] --> B{"Room under the<br/>keep-free line?"}
  B -- yes --> C["Whole copy on the card"]
  B -- no --> D{"Needed right now?"}
  D -- yes --> E["Small mip levels<br/>(must-small, emergency reserve,<br/>free pieces of existing blocks)"]
  D -- no --> F["Small levels when full"]
  E --> G{"At the real budget?"}
  F --> G
  G -- yes --> H["Hard stop: the copy waits<br/>(never black)"]
  G -- no --> I["Made"]
  J["Clock-walk sweep<br/>frees idle copies"] --> K["Room comes back"]
  K --> L["Small textures grow back<br/>to full size"]
```

### Known limits

- **Host-bound in dense areas** (the global memory lock under the title's BVH-builder surge).
- **Ray data spills to PC memory in the city:** in the last pass drive 18 ray arenas (about 1.15 GB) were
 read over the bus late, and the 3 GiB page cap was reached 24 s before the end; past it, rays read zeros
 and RT lighting gets unstable.
- **Texture blocks rarely go back to Windows:** a block returns only when completely empty.
- **Duplicate texture copies** remain (up to about 3.6 GB in the worst case measured).
- **Textures can stay blurry for a while:** about 54,000 were still waiting to grow back late in a drive.
- **The memory rules read Windows' instant budget,** which swings by about 300 MB within a second.
- **Heavy firefights in the city** can still push card use past the budget.
- **Per-switch attribution is not done yet:** the memory switches were tested together; which of them
 carries the gain is still to be measured one at a time.

## Run the tested setup

> [!TIP]
> **Every `VICTORY_*` switch is off in the code unless something sets it**, except where the tables below
> say otherwise. `scripts\play-rt-hybrid.ps1` sets exactly the 158 settings of the pass drive measured
> above (checked setting by setting against that drive). Upstream's `scripts\play-nvidia.ps1` gives its own
> Series S set with ray tracing off instead.

**You need**

- Windows 10 or 11 x64, a CPU with AVX2, an NVIDIA RTX card with a current driver (Direct3D 12 with shader
 model 6.6 and mesh shaders). Tested on an RTX 4080 SUPER 16 GB; the memory figures above assume 16 GB.
- On **Windows 10**: the Agility SDK's `D3D12\D3D12Core.dll` beside `victory.exe` (or
 `VICTORY_D3D12_AGILITY=<folder>`). Windows 11 uses it if present and falls back to the system's
 `d3d12.dll` otherwise.
- Rust (the toolchain is pinned by `rust-toolchain.toml`) and the MSVC build tools.
- Your own dump of the title (Series X retail image).
- For DLSS: the NVIDIA Streamline SDK's `bin\x64` folder (`sl.interposer.dll`, its plugins and the
 `nvngx_dlss*.dll` files; tested with Streamline 2.14.16). Without it the title's own upscaling is used
 and the log says why.

**Build, configure, warm, play** (PowerShell, from the repository's folder)

```powershell
git clone https://github.com/usspurest/xbox-series-translation-layer
cd xbox-series-translation-layer
copy victory.example.toml victory.toml   # then set your paths, all OUTSIDE this folder
cargo build --release -p victory
# Once after each build: translate every shader and build the D3D12 pipelines with these exact switches.
scripts\play-rt-hybrid.ps1 -Exe "<your copy>\<title executable>" -Warm
# Play.
scripts\play-rt-hybrid.ps1 -Exe "<your copy>\<title executable>" -StreamlineDir "<Streamline SDK>\bin\x64"
```

**Options** (all in the script's header)

| Option | What it does |
|---|---|
| `-DlssMode` | `dlaa`, `quality` (tested), `balanced`, `performance`, `ultraperformance` |
| `-NoRR` | Ray Reconstruction off: noisier ray-traced light; its frame-rate gain has not been measured on its own |
| `-FrameGen` | DLSS Frame Generation. Not part of the tested set: about -3.5 real fps at this base rate, and it switches itself off when the card runs out of memory |
| `-Place 0-11,12-23` | Pins the title's threads to the first range and ours to the second. Tested on a 7900X3D (the title on the 96 MB-cache CCD); leave it out on other CPUs |
| `-Diagnostics` | The measuring counters the pass drive also had on, and info-level logging (see "Diagnostics" below) |
| `-More @{ VICTORY_X = '1' }` | Any override, applied last |

**Trying a change:** set one switch with `-More @{ VICTORY_SMALL_HARD_STOP = '1' }` and compare the same
route with and without it on the same build. That is the method this fork aims for; see "Tools and method"
for what has and has not been measured that way yet.

## What made the difference, in the order it was done

Every row is from a drive or a run on the test system, compared with the run just before it on the same
build. The rows were measured under different settings over several days (some with frame generation on,
some standing still at the load-in point), so **the gains do not add up**; read each row against its own
"measured as".

### Picture

| # | Date | Change | Switch | What it fixed | Judged by |
|---|---|---|---|---|---|
| 1 | 11-26 | Pipelines with static samplers made every run, not loaded from the saved library | `VICTORY_SAMPLERS_MADE=1` () | A flat, dark sea whenever the pipeline library had been saved | Drive |
| 2 | 11-27 | Card steps off (with relay stage 1 at the time; the fill gate later brought stage 2 back) | `VICTORY_CARD_STEPS=0` | Flashing textures | Drive |
| 3 | 11-28 | The BC7 dictionary read the way the console's decoder reads it | `VICTORY_BCPACK_BC7_DICT=1` | Wrong pixels in BC7-compressed textures | Code check, drive |
| 4 | 11-28 | The volumetric programs NVIDIA's compiler refused run wave-wide, with the water light's tile lists fixed | `VICTORY_WAVE64_REFUSED=1` | No volumetrics, and the water all dark | Drive: water "mostly fixed" |
| 5 | 11-29 | Paired 64-lane waves on 32-lane hardware | default list () | Blocks along the water's shoreline | Drive: "the water looks perfect" |
| 6 | 11-29 | The title's ray-tracing structures built correctly on 32-lane cards | `VICTORY_COUNTED_SPLIT`, `VICTORY_WAVE_PAIRS_SPILLED`, `VICTORY_BVH_SOURCES` | Rays walked garbage structures: every earlier "RT on" picture was wrong | Drive: the dark room "definitely correct" |
| 7 | 11-29 | Room on the card kept for ray data | `VICTORY_RAY_ROOM_MB` | On a full card the ray guide's pool got 0-64 MB and most rays fell back to software | Log |
| 8 | 11-29 | Structure transforms taken when the build is recorded | `VICTORY_BVH_TRANSFORMS=1` | Garbage static structures while driving: vertices outside their bounds 36 to 0 | Log, drive |
| 9 | 11-29 | DLSS Ray Reconstruction | `VICTORY_DLSS_RR=1` | A denoiser in place of the upscaling (about -1 fps). It did not remove the dark trails behind moving things | Drive |
| 10 | 11-29 | More probe rays and longer probe gathering | `VICTORY_PROBE_RAYS=96`, `_FRAMES=16`, `_CONFIDENCE=1`, `_ATLAS_FRAMES=128` | Noisy ray-traced light: 40-70 % less noise a frame, for no fps | Drive: "looks best" |
| 11 | 11-30 | Smaller memory reserves | `VICTORY_RAY_ROOM_MB=2048`, `VICTORY_CARD_ROOM_FOR_TARGETS_MB=1536` | Black textures | Drive: "better" |
| 12 | 11-30 | Small mip levels when the card is full | `VICTORY_SMALL_WHEN_FULL=1` () | Textures left black for good: 80,433 made small in one drive, all grown back, fps unchanged | Drive: "much better" |
| 13 | 11-30 | The screen probes' shading bins in the exact paired form | on by default | Boiling, blotchy light indoors | Drive: no boiling |
| 14 | 12-01 | The keep-free memory work and the clock-walk sweep | the card-memory switches below | Card over its budget and over the physical 16 GB; textures popping and going black | Drives: "looked really good", 0 samples over budget |

### Frame rate

| # | Date | Change | Switch | Before → after | Measured as |
|---|---|---|---|---|---|
| 1 | 11-28 | The fill gate | `VICTORY_FILL_GATE=1` with `RELAY=2`, `LAZY_COPYBACK=0` | **15.7 → 20.2 fps** | Drive, real fps |
| 2 | 11-28 | Memory with no GPU write right left out of shader views' declared writes | `VICTORY_PROTECT_EXTENT=1` | **20.2 → 21.6 fps**, settles 10 → 0 ms | Drive, real fps |
| 3 | 11-28 | Guards opened under the read lock, batch room kept, helper priority | `VICTORY_GUARD_OPEN`, `VICTORY_BATCH_KEEP`, `VICTORY_HELPER_PRIORITY` | 99th-percentile frame **67 → 58 ms**, frames over 100 ms 22 → 13, median about +0.5 fps | Drive, Series X Quality + frame generation |
| 4 | 11-28 | Windows (title memory the card reads) in CPU-written card memory instead of read over PCIe | `VICTORY_WINDOWS_BAR_MB=3072` | **20.4 → 23.9 fps**, PCIe reads 5.14 → 3.85 GB/s | Drive, Series X Quality + frame generation |
| 5 | 11-28 | Each list thread keeps the views it looked up | `VICTORY_VIEW_CACHE=1` | **46.0 → 49.6 frames shown/s**, 95th percentile 35.6 → 28.9 ms, 99th 47.4 → 38.9 ms | Drive (PresentMon), frame generation on |
| 6 | 11-28 | The title's threads on the 96 MB-cache CCD, Reflex's sleep on the title's thread | `VICTORY_TITLE_PLACE`, `VICTORY_PLACE`, `VICTORY_FAST_CORES=3`, `VICTORY_REFLEX_SLEEP` | 95th percentile 28.9 → 27.5 ms, 99th 38.9 → 36.9 ms, frames over 100 ms 3 → 1 | Drive (PresentMon), frame generation on |
| 7 | 11-29 | The fill gate's limit raised to 16,384 fills a submission (ray tracing needs 5,850-6,570) | `VICTORY_FILL_GATE_MOST` | **74.4 → 67.2 ms** a frame at 7,000 draws, 23.8 → 27.3 shown/s | Drive, RT on, DLSS Performance |
| 8 | 11-29 | Ray walks on the RT cores (the ray guide), host top levels made once where the title builds them | `VICTORY_RAY_GUIDE=3`, `VICTORY_RAY_GUIDE_TOP_WITH=1` | Software walks **16.7 → 25.0 fps** (22.9 before `TOP_WITH`) | Standing at the load-in point, RT on, DLSS Performance |
| 9 | 11-30 | The submission line: its own send thread, quiet blocks asked about less, exact uploads, batched descriptors, two frames in the line, Reflex's sleep skipped | `VICTORY_SEND_THREAD`, `VICTORY_ASK_QUIET=8`, `VICTORY_UPLOAD_EXACT`, `VICTORY_DESCRIPTOR_BATCH`, `VICTORY_SUBMIT_FRAMES=2`, `VICTORY_REFLEX_SKIP_SLEEP` | **20.9 → about 22 fps** | Standing at the load-in point, RT on, DLSS Quality |

The memory work of 11-30 and 12-01 was about the picture and stability, not speed: the frame rate stayed
about the same (22.0 fps median in the dense city with every switch on).

## In the code, not yet driven

> [!CAUTION]
> These are in the code, build cleanly with their unit tests, and each had a read-only review. **No drive has
> judged them yet**, so no gain is claimed for any of them. Every one is **off by default**, and
> `scripts\play-rt-hybrid.ps1` turns none of them on. "Porch" means an unattended smoke run of 2 minutes at
> one save's spawn point (12-01): it shows the game launches, holds, keeps card memory sane and that the
> switch's own log line appears. It says nothing about speed or picture.

| Area | Switch | What it does | Test status (12-01) |
|---|---|---|---|
| Fragmentation | `VICTORY_POOL_OWN_MB=<n>` | A texture of n MB or more gets memory of its own instead of a place in a 64 MB block | porch: held, live |
| Fragmentation | `VICTORY_POOL_MUST_FLOOR_MB=<n>` | While no new block fits, small copies that can wait leave n MB of block space for copies that cannot | porch: held, live |
| Fragmentation | `VICTORY_POOL_FULLEST=1` (older) | Fullest block first | porch: held; **no log line proves it acted** (counter being added) |
| Sweep | `VICTORY_SWEEP_TRY_LOCK=1` | The sweep takes the texture table's lock only if it is free | porch: held, live |
| Sweep | `VICTORY_SWEEP_SLOT_SKIP=1` | Copies held by a descriptor slot are skipped until asked for again | porch: held, live |
| Budget | `VICTORY_BUDGET_MEDIAN_S=<s>` | The memory rules weigh the median budget of the last s seconds; a real drop of more than 512 MB is honoured at once | porch: held, live |
| Duplicates | `VICTORY_SUPERSEDE=1` | Older copies at an address that gets a new texture description are let go first once nothing uses them | porch: held, live |
| Memory lock | `VICTORY_MEMORY_FAST=1\|check` | Calls that find nothing to do skip the global title-memory lock; `check` takes the lock anyway and counts disagreements | porch: held; took 14 % of calls; **check: 0 mismatches** |
| Memory lock | `VICTORY_MEMORY_LAND_BATCH=1` | One landing step per list instead of one per packed address | porch: held, live |
| Memory lock | `VICTORY_MEMORY_OURS_CACHE=1` | Whether a page is the title's is asked once a frame (membership only, never "changed?") | porch (all-on run): held, live |
| Memory lock | `VICTORY_MEMORY_ROLL_THREAD=1` | The frame rollover runs on a thread of ours | porch (all-on run): held, live; needs written guarantees and a stress test before a drive |
| Refresh | `VICTORY_NOTE_TABLE=1\|check` | An exact table of each 64 KiB page's last write answers checks the buckets cannot | porch: held; answered 86 % of those checks; **check: 2 mismatches in one run** (table said unchanged, bytes differed). Not trusted until zero; being classified |
| Refresh | `VICTORY_WRITES_SINCE=1`, `VICTORY_LOOK_EARLY=1` | Cheaper write-watch questions | porch (all-on): held; no counter yet; need verify modes |
| Memory | `VICTORY_SWEEP_WEAK=1` | The heap buffer pass holds copies weakly | porch (all-on): held; no counter yet |
| Threads | `VICTORY_WIDE_EACH=1` | Nested wide calls wait only for helpers that took work | porch (all-on): held, live; needs a verify mode |
| Scheduling | `VICTORY_QUEUE_HIGH=1`, `VICTORY_GPU_PRIO=high\|above` | Queue and process GPU priority | QUEUE_HIGH porch (all-on): held; GPU_PRIO not run |
| Slot eviction | `VICTORY_SLOT_EVICT=1` (+`_BY_INDEX`) | Idle slot-only copies let go under pressure | built only: greyed visible textures on 11-30; waits for a read signal |
| Copies | `VICTORY_RANGE_MEMO`, `VICTORY_SKIP_WC_MIN_BYTES/_PIECES/_ALIAS` | Copy range memo; write-combining floors | RANGE_MEMO porch (all-on): held; WC floors not run |
| Pipelines | `VICTORY_PIPELINE_WAIT_ALL`, `VICTORY_LIBRARY_SAVE_ACK`, `VICTORY_PIPELINE_OWN_WAKE` | Pipeline waits and cache saves | porch (all-on): held; no log line |
| Translator | `VICTORY_BVH_FAULT_READS_ONLY`, `VICTORY_BVH_SHARED_HEAD` | BVH-walk changes | offline: validated on 14 programs; **not run**: they were reverted elsewhere for a device loss in the first cutscene, cause unknown |
| Translator | `VICTORY_CONSTANT_TRIPS`, `VICTORY_PACKED_STORE`, `VICTORY_CODE_TABLE_JOIN`, `VICTORY_WAVE_PAIRS_MORE`, `VICTORY_RAY_QUERY_CHECK` | Loops past the stage cap, packed integer stores, joined code tables, more paired forms, a RayQuery check | built only; not validated offline yet |
| Diagnostics | `VICTORY_MIP_CENSUS=1`, `VICTORY_SHARED_CENSUS=1`, `VICTORY_MARK_KEY=1` | Unviewed mip levels; who holds shared memory; a key that marks a moment in the log | censuses porch: held, live; mark key logs only when pressed |
| Fix | `VICTORY_LOCK_SAMPLE=N` | Now times one call in N (N > 1 used to time every call and scale the sum N times) | porch: held |

Existing settings tested in tonight's drives: `VICTORY_RAYS_FIRST=1` (the rays' room is taken before
textures) and `VICTORY_RAY_GUIDE_TRIANGLES=10000` (the guide builds up to 10,000 triangles a frame instead of
2,000). Results will be added here when the drives are done.

## Switches this fork adds or depends on

All are environment variables, read once at start. "Default" is what the code does when the variable is
unset; "tested" is the pass drive's value, which `scripts\play-rt-hybrid.ps1` sets. Upstream's own base
set (relay, joins, landing, ambient light and the rest) is described in `scripts\play-nvidia.ps1` and
is set by the script with upstream's values.

On without being set: `VICTORY_LOCK_SAMPLE` (1), `VICTORY_X_HEAPS` (with an output above 1080p) and the default
list of paired 64-lane programs (the GI fix). Click a group to open it.

<details>
<summary><b>Card memory (this fork's main work)</b></summary>

| Switch | Default | Tested | What it does |
|---|---|---|---|
| `VICTORY_SMALL_WHEN_FULL` | off | `1` | A texture the card has no room for is made from its small mip levels instead of waiting (black) for room; it grows back later. Port of upstream 38b983ea |
| `VICTORY_TEXTURE_KEEP_FREE_MB` | 0 | `768` | Megabytes of the card's budget that new texture copies leave free (at most a quarter of the budget). Upstream's idea (3fed39f8) |
| `VICTORY_CARD_KEEP_FREE_ALL` | off | `1` | The same reserve also holds back copies of title buffers, title memory by address and the ray guide's pool |
| `VICTORY_MUST_SMALL` | off | `1` | A texture a draw needs right now gets its small levels when its whole copy would need new card memory past the line |
| `VICTORY_SMALL_IN_FREE` | off | `1` | A small copy refused past 97 % of the budget is still made if it fits a free piece of an existing texture block (no new memory) |
| `VICTORY_SMALL_IN_FREE_FLOOR_MB` | 128 | `8192` | Texture-block space that growth past the room must leave free for small copies. The tested 8192 in effect stops that growth |
| `VICTORY_SMALL_RESERVE_MB` | 0 (off) | `48` | An emergency reserve kept only for small copies of textures a draw needs now |
| `VICTORY_GROW_HOLD` | off | `1` | Free pieces are held for a while for a texture waiting to grow back, so it can |
| `VICTORY_SMALL_HARD_STOP` | 0 | `2` | At the real budget, new copies wait instead of overshooting: `1` small copies, `2` whole title-filled copies too. Copy sources and destinations, bakes, render targets and host-written textures are never held |
| `VICTORY_CARD_ROOM_FOR_TARGETS_MB` | 3072 | `1536` | Card memory kept back for render targets |
| `VICTORY_STALE_TEXTURES` | default rule | `heads` | When a texture write makes older views of the same memory stale. `heads`: the default rule without its misfires (small textures back to back, views at address 0). `0` never, `overlap` the old rule |
| `VICTORY_STALE_FLIP` | off | `1` | A slot found stale is made null only after every submission already in flight finishes, instead of in place (a source of black flashes) |
| `VICTORY_COLD_RECLAIM` | off | `1` | Host copies of textures whose title memory is no longer mapped are let go on a thread of their own |
| `VICTORY_SWEEP_LIVE` | off | `1` | The idle-texture sweep walks only textures that have a card copy now, instead of a window of the whole table |
| `VICTORY_SWEEP_CLOCK` | off | `1` | With `SWEEP_LIVE`: the sweep walks 256-entry chunks from where it last stopped, with no window copy and no sort. One lap freed 1.94 GB in 20 s |
| `VICTORY_SWEEP_URGENT` | off | `1` | A texture block made with no room left runs the sweep at the next submission, with a larger time budget (`VICTORY_SWEEP_URGENT_MS`, 6 ms), at most every 250 ms |
| `VICTORY_WINDOW_BYTES_EXACT` | off | `1` | Counts window bytes that live in PC memory as PC memory (an accounting fix) |
</details>

<details>
<summary><b>Ray tracing on the RT cores</b></summary>

| Switch | Default | Tested | What it does |
|---|---|---|---|
| `VICTORY_SKIP_PIPELINES` | none | `none` | Upstream's list of ray-tracing shaders to skip; `none` keeps the title's ray tracing |
| `VICTORY_SKIP_SYNC` | 0 | `0` | Goes with the skip list; off when nothing is skipped |
| `VICTORY_BVH_BUILDER` | off | `1` | The title's own BVH builder programs run, so its ray-tracing structures exist |
| `VICTORY_BVH_MISS` | off | `0` | `1` makes every BVH walk miss (a stand-in when RT is off). Must be `0` for real ray tracing |
| `VICTORY_BVH_SOURCES` | off | `1` | The geometry a build reads is made ready before the build's dispatch runs |
| `VICTORY_BVH_TRANSFORMS` | off | `1` | With `BVH_SOURCES`: transforms are made ready too |
| `VICTORY_ARENA_DIRTY` | off | `1` | Each list brings up only the arena parts written since the last refresh |
| `VICTORY_RAY_GUIDE` | 0 (off) | `4` | The card's RT hardware finds candidates for the title's own BVH walks. `1` table only, `2` a top level of stand-in boxes, `3` plus static bottom levels, `4` plus run-time ones. |
| `VICTORY_RAY_GUIDE_MB` | 128 | `256` | Cap of the ray guide's pool of host bottom levels (MB) |
| `VICTORY_RAY_GUIDE_RING_MB` | 4 | `64` | Room for the guide pass's build jobs (4 MB ran out 1,547 times in 80 s at step 4) |
| `VICTORY_RAY_GUIDE_IDLE` | 120 | `1000000` | Frames after which a run-time bottom level that only moves is let go and becomes a stand-in box (the tested value never lets go) |
| `VICTORY_RAY_GUIDE_TOP_WITH` | off | `1` | A host top level is made where the title builds its own, not once per list that walks it |
| `VICTORY_UPLOAD_EXACT` | off | `1` | An upload hands out only what one request asked for (the guide read whole 4 MB arenas for uploads of a few KB) |
| `VICTORY_RAY_ROOM_MB` | 0 (off) | `3584` | Card memory kept for what rays walk: the builder's arenas and the guide's pool |
| `VICTORY_PROBE_RAYS` | title's | `96` | Extra rays a lighting probe traces while its light is new (0-96) |
| `VICTORY_PROBE_FRAMES` | title's | `16` | Frames a pixel's indirect light is gathered over (1-16) |
| `VICTORY_PROBE_CONFIDENCE` | 1.0 | `1` | Scale on how much the title trusts old probe light (1-8) |
| `VICTORY_PROBE_ATLAS_FRAMES` | 16 | `128` | Frames the probes' own light is gathered over (16-128) |
</details>

<details>
<summary><b>Frame rate: threads, submission, fills and copies</b></summary>

| Switch | Default | Tested | What it does |
|---|---|---|---|
| `VICTORY_FILL_GATE` | off | `1` | The fill gate (15.7 to 20.2 fps when first tried). Needs `RELAY=2` and `LAZY_COPYBACK=0`; its log line says why if it stays off |
| `VICTORY_GATE_EARLY` | off | `1` | The relay passes a gate before landing its batch when nothing that landing writes is needed first |
| `VICTORY_PROTECT_EXTENT` | off | `1` | Memory with no GPU write right (rings, descriptors) is left out of shader views' declared writes |
| `VICTORY_GUARD_OPEN` | off | `1` | A guarded block is opened under the read lock at its fault, before it is made writable |
| `VICTORY_BATCH_KEEP` | off | `1` | What a submission leaves in its batch is kept for the next one instead of rebuilt |
| `VICTORY_HELPER_PRIORITY` | off | `1` | Helper threads ask the system for a higher priority |
| `VICTORY_ALLOCATOR_TRIM` | off | `1` | Command allocators that once grew large (a loading frame) are trimmed back |
| `VICTORY_VIEW_CACHE` | off | `1` | Each list thread keeps the views it looked up, without the table's lock |
| `VICTORY_FAST_CORES` | 2 | `3` | Which of our threads ask for the fast cores (3: also those working beside the rest) |
| `VICTORY_THIN_THREADS` | 8 | `8` | Command-list recording threads |
| `VICTORY_SEND_THREAD` | off | `1` | The drawing queue's calls run on a thread of their own |
| `VICTORY_SUBMIT_FRAMES` | 1 | `2` | Presents that may be in flight when a present call returns |
| `VICTORY_PRESENT_QUEUE` | off | `1` | The swap chain gets its own queue and thread |
| `VICTORY_TAG_NOW` | off | `1` | With `PRESENT_QUEUE`: frame-generation inputs are tagged on the present thread's list |
| `VICTORY_REFLEX_SLEEP` | off | `1` | NVIDIA Reflex's sleep runs on the title's thread right after its present |
| `VICTORY_REFLEX_SKIP_SLEEP` | off | `1` | Reflex stays on with its markers, but its sleep is not called (it waited on our submit thread, not the card) |
| `VICTORY_LATE_WAIT_LISTS` | 256 | `512` | Lists in flight before the submitting thread waits for the oldest (their descriptor slots and upload memory are held until then) |
| `VICTORY_CARD_RESULTS_MB` | 1 | `16` | Area for the card's range results per submission |
| `VICTORY_DESCRIPTOR_BATCH` | off | `1` | A table's descriptor copies go to the device in one call, not one per slot |
| `VICTORY_ASK_QUIET` | 0 (off) | `8` | Blocks not written for this many frames are asked about once a frame; a later write is seen the next frame (at most one frame stale) |
| `VICTORY_ASK_QUIET_GAP` | 32 | `0` | How far apart (MB) two quiet blocks may lie and still be asked about together |
| `VICTORY_CARD_BATCH` | off | `1` | Card compares are batched into pieces, not one per range (, ) |
| `VICTORY_SKIP_WC_MIN_KB` | 1024 | `64` | Smallest write-combined buffer whose copy-back and compare are skipped |
| `VICTORY_TEXTURE_ASIDE` | off | `1` | Texture slot writes are put aside instead of waiting for the table's lock |
| `VICTORY_WINDOWS_BAR_MB` | 0 | `3072` | Windows (title memory the card reads) in CPU-written card memory, up to this many MB, instead of read over PCIe. Upstream warns that BAR caps can render black with Resizable BAR on; it was on in every tested drive here |
| `VICTORY_REFRESH_COALESCE` | off | `1` | Buffer refreshes next to each other are joined into one. |
| `VICTORY_HEAP_SKIP` | off | `1` | The pass over a descriptor heap skips slots that have not changed. |
| `VICTORY_HEAP_SKIP_VERIFY` | off | `1` | Checks what `HEAP_SKIP` skipped (safety net while it is new) |
</details>

<details>
<summary><b>Title and picture fixes</b></summary>

| Switch | Default | Tested | What it does |
|---|---|---|---|
| `VICTORY_X_HEAPS` | on above 1080p | `1` | The title's memory heaps get their Series X sizes |
| `VICTORY_NATIVE_1440P` | off | `1` | A 2560x1440 output instead of the Series X's 4K one. |
| `VICTORY_DLSS` | off | `1` | DLSS does the title's FidelityFX upscaling, from the same inputs, at the same place |
| `VICTORY_DLSS_MODE` | - | `quality` | The render scale the title is set to: dlaa, quality, balanced, performance, ultraperformance |
| `VICTORY_DLSS_RR` | off | `1` | DLSS Ray Reconstruction |
| `VICTORY_STREAMLINE_DIR` | an SDK path | your folder | Where Streamline's DLLs are |
| `VICTORY_BCPACK_BC7_DICT` | off | `1` | Reads the BC7 dictionary the way the console's decoder does (fixes wrong pixels in some compressed textures) |
| `VICTORY_DSP_CONVOLUTION` | off | `1` | Convolution audio (phone calls and filtered dialogue) is rendered instead of silent |
| `VICTORY_WAVE64_REFUSED` | off | `1` | The volumetric compute programs NVIDIA's compiler refused run wave-wide (volumetrics and water light) |
| `VICTORY_COUNTED_SPLIT` | off | `1` | A 64-lane program counted in threads masks the lanes past its count on 32-lane hardware |
| `VICTORY_WAVE_PAIRS_SPILLED` | off | `1` | The paired 64-lane form also for the BVH builder's spilled programs |
| `VICTORY_TITLE_PLACE`, `VICTORY_PLACE` | unset | `0-11`, `12-23` | Processor ranges for the title's and our threads (`-Place`; 7900X3D only) |
</details>

<details>
<summary><b>Diagnostics (`-Diagnostics`)</b></summary>

| Switch | Default | Tested | What it does |
|---|---|---|---|
| `VICTORY_LOG` | warn | `info` | Log level. `info` prints the 5-second lines every figure in this README comes from |
| `VICTORY_CARD_BREAKDOWN` | off | `1` | What our own copies hold of the card, by kind |
| `VICTORY_PASS_TIMING` | off | `1` | The card's time per pass, from GPU timestamps |
| `VICTORY_MORE_COUNTERS` | off | `1` | Extra counters in the log, Ray Reconstruction's memory and budget warnings among them |
| `VICTORY_LOCK_SAMPLE` | 1 (on) | `1` | Times one call in N of the title-memory lock (wait against hold). On unless set to `0` |
| `VICTORY_D3D12_DRED` | - | `light` | D3D12 device-removed data, for diagnosing device losses (upstream sets it) |
</details>

## Tools and method

How the numbers in this README were made, so anyone can check them or carry the work on.

**Measuring**

- **The runtime's own log** (`VICTORY_LOG=info`): every 5 seconds, frames per second split into preparation
 and GPU wait; card use against the budget; texture blocks made, freed and by allocation path; the
 sweep's reasons for keeping each texture; lock wait against hold; small textures waiting to grow back.
 Every figure above comes from these lines, parsed by small scripts.
- **Per-pass GPU timing** (`VICTORY_PASS_TIMING=1`): the card's time by pass and between lists, every 10 s.
 It gives the card-time account under "Future development".
- **NVIDIA Nsight Systems**: CPU and GPU timelines and GPU metrics (an 11-29 capture showed the graphics
 engine 74 % active; its low "SM issue" figure is shader efficiency, not command count).
- **NVIDIA Nsight Graphics**: frame captures, to find the one shader behind a picture bug.
- **Windows Performance Recorder and Analyzer**: CPU sampling of our threads.
- **PresentMon**: frames shown per second, 95th and 99th percentile frame times, independent of our log.
- **`nvidia-smi`, logged every 2 seconds** during drives: the whole card's memory, so our own use can be
 told apart from other programs' and from Windows moving the budget.
- **D3D12 DRED**: what the card was doing when a device was lost.

**Testing**

- **A/B drives on the same build:** same save, same route, nothing building while the game runs. The
 frame-rate rows above compare one change at a time; the memory switches were driven together and still
 need one-at-a-time attribution. A change is kept only if the numbers and the picture both hold.
- **Two kinds of drive:** a pass drive (at least 8 minutes of normal driving through the dense city) to
 judge a build, and a stress drive (a firefight in the city) to see how it fails.
- **Budget judged on the median** of the last minute, because Windows' instant budget swings by about
 300 MB within a second; the instant figure is reported beside it.
- **A local closed-loop harness** (not in this repository): scripted runs compared with stored baselines,
 A/A noise floors, picture diffs, flash checks, bisecting between commits, and translation checks over a
 corpus of the title's shaders. Nothing from the title is kept in the repository.
- **Offline translator checks** over that shader corpus, for example that every ray-tracing program the
 ray guide touches keeps its RayQuery after optimization.
- **Before every commit:** `cargo test`, `cargo clippy` and `cargo xtask policy` (no game data in the tree).

**Help**

- Code, analysis and the write-ups were done with **Claude Code** (Anthropic) as a coding agent; every test
 drive was played and judged by a person.
- Fork review: other VIctory forks are checked regularly, and anything relevant is ported behind its own
 switch with the original author credited in the commit.

## Future development

Roughly in order, and provisional until tonight's drives are in. Each item lands behind its own switch, off
by default, and is kept only after A/B drives. A set is promoted to "tested" only after a pass drive, a
firefight drive and a 60-minute soak.

**Being tested tonight (12-01)**

- [ ] Ray room before textures (`VICTORY_RAYS_FIRST`), a faster guide build rate (`VICTORY_RAY_GUIDE_TRIANGLES`),
   the memory group above, and the per-call lock and refresh switches, in stacked drives, each compared
   with the one before.
- [ ] The firefight stress drive.

**Frame rate**

Card time in the last pass drive (build kf4, 12-01, per-pass timing averaged over every window): **38.2 ms
busy steady, 53.8 ms late**, against 6.2 / 12.3 ms of waiting for the host. So host-side work can buy at most
about 6 ms steady and 12 ms late; the rest is the card's own work.

- [ ] **Ray walks.** About 72 % of the late growth (+11 of +16 ms) is the guided ray walks. They track the
   guide's backlog of structures still to build. Tonight's drives test the guide's room and build rate.
- [ ] **Hardware ray tracing in place of the title's BVH builder** (an upstream hardware ray-tracing branch), as a
   parallel track. The walks plus the builder are about 7 ms steady and 22 ms late. It lifts the title's
   walk loops to RayQuery and replaces its builder, which also removes the 3 GiB page cap and the
   builder's memory. Offline on this tree's shader cache: 55 of 64 ray-tracing programs lift fully, 6
   partly, 2 not at all. Hardware queries are not assumed to win: another fork's inline queries ran slower
   than this guide. A go/no-go comparison at one spot comes first, then a choice between porting it here
   and moving this fork's work onto upstream.
- [ ] **Small passes and global barriers.** About 9 ms a frame of card time is in small passes, and the card
   issues about 700-750 global UAV barriers a frame (12-01). The barriers are load-bearing, so only a
   narrower form can help.
- [ ] **The global title-memory lock**, if its new counters still show waiting after tonight. A version that
   moves page copies outside the lock needs about 5-6 days with a stress test and is held until measured.
- [ ] **Incremental shader warms**: a translator change currently costs a full warm of about 27 minutes;
   keying the warm on each pipeline's emitted code should cut that to a few minutes.

**Picture and stability**

- [ ] **Ray data spilling to PC memory:** in the last pass drive 18 ray arenas (about 1.15 GB) were read over
   the bus late in the city, before the 3 GiB cap was reached.
- [ ] **A real per-texture read signal**, so slot eviction can free textures that are not on screen without
   greying ones that are. Designed, not built.
- [ ] **Allocate only the mip levels that are viewed** once the census confirms the share (estimated 1-2.5 GB).
- [ ] **The guide's pool**, only if hardware ray tracing is a no-go: a build budget per second instead of per
   frame, expiry of structures no top level names any more, and compaction.
- [ ] **Frame generation again**, once card use stays reliably under budget.

Contributions are welcome. Please put new behaviour behind a `VICTORY_*` switch that is off by default,
report A/B numbers from the same build, and credit what you port.

## Origin and licence

This is a fork of an open-source translation layer released under GPL-3.0-or-later, with changes ported from
other open-source forks under the same licence. See [LICENSE](LICENSE). Code, analysis and write-ups for this fork
were done with [Claude Code](https://claude.com/claude-code); every test drive was played and judged by a person.

## License

GPL-3.0-or-later, as VIctory. See [LICENSE](LICENSE); the one file that is not covered is named in
[docs/asset-policy.md](docs/asset-policy.md).
