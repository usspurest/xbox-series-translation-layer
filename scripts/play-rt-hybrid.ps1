# Starts the title with the settings of this fork's tested pass drive: Series X profile, 1440p output,
# DLSS Quality + Ray Reconstruction, ray tracing on the RT cores, the card-memory work on, frame generation off.
# Tested on an RTX 4080 SUPER 16 GB / Ryzen 9 7900X3D / 32 GB (README.md, "Run the tested setup").
#
#   scripts\play-rt-hybrid.ps1 -Exe <path of your own copy's executable> -Warm   # once after each build
#   scripts\play-rt-hybrid.ps1 -Exe <path> -StreamlineDir <Streamline SDK>\bin\x64
#
# -Warm            Translate every shader and build the recorded D3D12 pipelines with these exact switches, then exit.
# -StreamlineDir   Folder of NVIDIA Streamline's sl.interposer.dll, its plugins and the DLSS DLLs
#                  (VICTORY_STREAMLINE_DIR). Without Streamline the title's own upscaler is used, with a log warning.
# -DlssMode        dlaa, quality (tested), balanced, performance, ultraperformance.
# -NoRR            Ray Reconstruction off (a few fps faster, noisier ray-traced light).
# -FrameGen        DLSS Frame Generation on. Not part of the tested set: it costs about 3.5 real fps at this base
#                  rate and turns itself off when the card runs out of memory.
# -Place a-b,c-d   Pin the title's threads to a-b and ours to c-d. Tested as 0-11,12-23 on a 7900X3D (the title on
#                  the 96 MB-cache CCD). Leave it out on other CPUs.
# -Diagnostics     The measuring counters the pass drive also had on (card breakdown, per-pass GPU time, more
#                  counters, lock timing) and info-level logging. They add log lines; lock timing costs a little.
# -Build           target\release (default) or target\diag.
# -More            Extra overrides, applied last: -More @{ VICTORY_SMALL_HARD_STOP = '1' }
# Every VICTORY_* switch is off in the code unless set; README.md explains each one this fork adds.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Warm,
    [string]$StreamlineDir = '',
    [ValidateSet('dlaa', 'quality', 'balanced', 'performance', 'ultraperformance')][string]$DlssMode = 'quality',
    [switch]$NoRR,
    [switch]$FrameGen,
    [string]$Place = '',
    [switch]$Diagnostics,
    [ValidateSet('release', 'diag')][string]$Build = 'release',
    [hashtable]$More = @{}
)
$ErrorActionPreference = 'Stop'

$settings = [ordered]@{
    # Upstream's base set (README 'Settings' further down); scripts\play-nvidia.ps1's values except where this fork changed them
    VICTORY_RELAY                      = '2'
    VICTORY_CARD_STEPS                 = '0'
    VICTORY_TEXTURE_NO_WAIT            = '0'
    VICTORY_WIDE_BACK                  = '1'
    VICTORY_CARD_REHASH_RUNS           = '1'
    VICTORY_JOIN_COPIES                = '1'
    VICTORY_INDIRECT_WINDOW            = '1'
    VICTORY_RELAY_COPY                 = '1'
    VICTORY_INDIRECT_BATCH             = '2'
    VICTORY_MAP_THREADS                = '1'
    VICTORY_TITLE_PRIORITIES           = '0'
    VICTORY_AFFINITY                   = 'free'
    VICTORY_SHOW_AFTER                 = '1'
    VICTORY_D3D12_DRED                 = 'light'
    VICTORY_THIN                       = '1'
    VICTORY_JOIN_PARTS                 = '16'
    VICTORY_JOIN_LISTS                 = '96'
    VICTORY_UPLOAD_AHEAD               = '1'
    VICTORY_LAND_ASIDE                 = '1'
    VICTORY_LAND_SKIP                  = '1'
    VICTORY_LAND_THREADS               = '8'
    VICTORY_VIEW_THREADS               = '8'
    VICTORY_SKIP_WC_BACK               = '1'
    VICTORY_SKIP_WC_COMPARE            = '1'
    VICTORY_SMART_BARRIERS             = '1'
    VICTORY_DEDUP_BARRIERS             = '1'
    VICTORY_COPY_BESIDE                = '1'
    VICTORY_STORE_BESIDE               = '1'
    VICTORY_MAP_LOCK_FINE              = '1'
    VICTORY_PARTIAL_DELTA              = '1'
    VICTORY_BAKE_DELTA                 = '1'
    VICTORY_ASK_TEXTURES               = '1'
    VICTORY_REFRESH_ONCE               = '1'
    VICTORY_WINDOW_REUSE               = '1'
    VICTORY_LAZY_COPYBACK              = '0'
    VICTORY_UP_QUEUE                   = '1'
    VICTORY_DISK_CORES                 = 'adaptive'
    VICTORY_CARD_AWAKE                 = '0'
    VICTORY_WIDE_SPIN                  = '10'
    VICTORY_LANE_CORE                  = '0'
    VICTORY_UM_COALESCE_KB             = '0'
    VICTORY_PORT_JOURNAL               = '0'
    VICTORY_KEEP_PAGES                 = '0'
    VICTORY_PRECISE_PACE               = '1'
    VICTORY_PLANE_NOW                  = '1'
    VICTORY_LIST_ALIAS_EXACT           = '1'
    VICTORY_E5_TARGETS                 = 'r11g11b10'
    VICTORY_CARD_BUFFERS_MIN_KB        = '64'
    VICTORY_CARD_BUFFERS_MB            = '2048'
    VICTORY_FETCH_CHECK                = '1'
    VICTORY_SECTION_MB                 = '2'
    VICTORY_TEXTURE_STAGE_MB           = '768'
    VICTORY_TEXTURE_STAGE_MS           = '50'
    VICTORY_TEXTURE_CATCHUP            = '1'
    VICTORY_BAKE_TEXTURES_MS           = '1500'
    VICTORY_PIPELINE_WORKERS           = '6'
    VICTORY_PIPELINE_LOWEST            = '1'
    VICTORY_PIPELINE_WAIT_MS           = '500'
    VICTORY_PIPELINE_BOOK              = '1'
    VICTORY_AMBIENT                    = '0.75'
    VICTORY_AMBIENT_AIR                = '1.5'
    VICTORY_AMBIENT_MOST               = '2'
    VICTORY_AMBIENT_LEFTOVER           = '0'
    VICTORY_AMBIENT_SHADE              = '1.1,0.6'
    VICTORY_AMBIENT_REFLECT            = '0.65'
    VICTORY_AMBIENT_SETTLE             = '2000,20'
    VICTORY_AMBIENT_MARCH              = '3'
    VICTORY_AMBIENT_SPECULAR           = '0.8,0.1'
    VICTORY_AMBIENT_SPECULAR_ALPHA     = 'clamp'
    VICTORY_NAN_SCRUB                  = '1'
    VICTORY_NV_FLOAT                   = '7'
    VICTORY_SPLIT_LDS_COALESCE         = '1'
    VICTORY_LDS_WRITE_ONLY_OK          = '1'
    VICTORY_DYNAMIC_SLOTS              = '524288'
    VICTORY_COMPOSE                    = '1'
    VICTORY_NO_WATCHDOG                = '1'
    VICTORY_SAMPLERS_MADE              = '1'
    # Title and picture fixes
    VICTORY_X_HEAPS                    = '1'
    VICTORY_NATIVE_1440P               = '1'
    VICTORY_BCPACK_BC7_DICT            = '1'
    VICTORY_DSP_CONVOLUTION            = '1'
    VICTORY_WAVE64_REFUSED             = '1'
    VICTORY_COUNTED_SPLIT              = '1'
    VICTORY_WAVE_PAIRS_SPILLED         = '1'
    # Ray tracing on the RT cores (the ray guide and the title's BVH builder)
    VICTORY_SKIP_PIPELINES             = 'none'
    VICTORY_SKIP_SYNC                  = '0'
    VICTORY_BVH_BUILDER                = '1'
    VICTORY_BVH_MISS                   = '0'
    VICTORY_BVH_SOURCES                = '1'
    VICTORY_BVH_TRANSFORMS             = '1'
    VICTORY_ARENA_DIRTY                = '1'
    VICTORY_RAY_GUIDE                  = '4'
    VICTORY_RAY_GUIDE_MB               = '256'
    VICTORY_RAY_GUIDE_RING_MB          = '64'
    VICTORY_RAY_GUIDE_IDLE             = '1000000'
    VICTORY_RAY_GUIDE_TOP_WITH         = '1'
    VICTORY_UPLOAD_EXACT               = '1'
    VICTORY_RAY_ROOM_MB                = '3584'
    VICTORY_PROBE_RAYS                 = '96'
    VICTORY_PROBE_FRAMES               = '16'
    VICTORY_PROBE_CONFIDENCE           = '1'
    VICTORY_PROBE_ATLAS_FRAMES         = '128'
    # Frame rate: threads, submission, fills and copies
    VICTORY_FILL_GATE                  = '1'
    VICTORY_GATE_EARLY                 = '1'
    VICTORY_PROTECT_EXTENT             = '1'
    VICTORY_GUARD_OPEN                 = '1'
    VICTORY_BATCH_KEEP                 = '1'
    VICTORY_HELPER_PRIORITY            = '1'
    VICTORY_ALLOCATOR_TRIM             = '1'
    VICTORY_VIEW_CACHE                 = '1'
    VICTORY_FAST_CORES                 = '3'
    VICTORY_THIN_THREADS               = '8'
    VICTORY_SEND_THREAD                = '1'
    VICTORY_SUBMIT_FRAMES              = '2'
    VICTORY_PRESENT_QUEUE              = '1'
    VICTORY_TAG_NOW                    = '1'
    VICTORY_REFLEX_SLEEP               = '1'
    VICTORY_REFLEX_SKIP_SLEEP          = '1'
    VICTORY_LATE_WAIT_LISTS            = '512'
    VICTORY_CARD_RESULTS_MB            = '16'
    VICTORY_DESCRIPTOR_BATCH           = '1'
    VICTORY_ASK_QUIET                  = '8'
    VICTORY_ASK_QUIET_GAP              = '0'
    VICTORY_CARD_BATCH                 = '1'
    VICTORY_SKIP_WC_MIN_KB             = '64'
    VICTORY_TEXTURE_ASIDE              = '1'
    VICTORY_WINDOWS_BAR_MB             = '3072'
    VICTORY_REFRESH_COALESCE           = '1'
    VICTORY_HEAP_SKIP                  = '1'
    VICTORY_HEAP_SKIP_VERIFY           = '1'
    # Card memory: no textures left black, the budget kept
    VICTORY_CARD_ROOM_FOR_TARGETS_MB   = '1536'
    VICTORY_SMALL_WHEN_FULL            = '1'
    VICTORY_TEXTURE_KEEP_FREE_MB       = '768'
    VICTORY_CARD_KEEP_FREE_ALL         = '1'
    VICTORY_MUST_SMALL                 = '1'
    VICTORY_SMALL_IN_FREE              = '1'
    VICTORY_SMALL_IN_FREE_FLOOR_MB     = '8192'
    VICTORY_SMALL_RESERVE_MB           = '48'
    VICTORY_GROW_HOLD                  = '1'
    VICTORY_SMALL_HARD_STOP            = '2'
    VICTORY_STALE_TEXTURES             = 'heads'
    VICTORY_STALE_FLIP                 = '1'
    VICTORY_COLD_RECLAIM               = '1'
    VICTORY_SWEEP_LIVE                 = '1'
    VICTORY_SWEEP_CLOCK                = '1'
    VICTORY_SWEEP_URGENT               = '1'
    VICTORY_WINDOW_BYTES_EXACT         = '1'
}

$settings.VICTORY_DLSS = '1'
$settings.VICTORY_DLSS_MODE = $DlssMode
$settings.VICTORY_DLSS_RR = if ($NoRR) { '0' } else { '1' }
if ($FrameGen) { $settings.VICTORY_FRAMEGEN = '1' }
if ($StreamlineDir) { $settings.VICTORY_STREAMLINE_DIR = $StreamlineDir }
if ($Place) {
    $parts = $Place -split ','
    if ($parts.Count -ne 2) { Write-Host "-Place takes two ranges, <title>,<ours>: for example 0-11,12-23"; return }
    $settings.VICTORY_TITLE_PLACE = $parts[0].Trim()
    $settings.VICTORY_PLACE = $parts[1].Trim()
}
$settings.VICTORY_LOG = 'warn'
if ($Diagnostics) {
    $settings.VICTORY_LOG = 'info'
    $settings.VICTORY_CARD_BREAKDOWN = '1'
    $settings.VICTORY_PASS_TIMING = '1'
    $settings.VICTORY_MORE_COUNTERS = '1'
    $settings.VICTORY_LOCK_SAMPLE = '1'
}
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$victory = Join-Path $PSScriptRoot "..\target\$Build\victory.exe"
if (-not (Test-Path $victory)) {
    Write-Host "No $victory. Build it first: cargo build --release -p victory"
    return
}
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; return }

# Clear stale VICTORY_* variables, keeping the path settings.
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_D3D12_AGILITY'
Get-ChildItem Env:VICTORY_* | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }

$Exe = (Resolve-Path $Exe).Path
$gameDir = Split-Path $Exe
Push-Location (Join-Path $PSScriptRoot '..')   # victory.toml is looked for here
try {
    if ($Warm) {
        $shaderRpf = Join-Path $gameDir 'shaders.rpf'
        $target = if (Test-Path $shaderRpf) { $shaderRpf } else { $gameDir }
        Write-Host "Translating shaders from $target with these switches..."
        & $victory shaders $target
        Write-Host "Building the recorded D3D12 pipelines (victory warm --used)..."
        & $victory warm --used
        return
    }
    $fg = if ($FrameGen) { 'on' } else { 'off' }
    Write-Host "Series X, 1440p output, DLSS $DlssMode, RR $($settings.VICTORY_DLSS_RR), frame generation $fg, build=$Build"
    & $victory run $Exe --console series-x --execute
} finally {
    Pop-Location
}
