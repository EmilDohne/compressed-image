# CLAUDE.md — compressed_image project context

GPU image-compression library. Per-channel compression of natural images and
CGI/VFX imagery (including AOVs: depth, normals, position, IDs, beauty passes)
through a filter pipeline followed by nvcomp batch compressors (zstd, lz4,
deflate, gdeflate, snappy, cascaded). Primary constraint: **compression
speed** (nvcomp kernels are ~98% of runtime; filters ~1.6%). Everything must
be strictly lossless (bit-exact, including NaN payloads, ±Inf, −0.0,
denormals).

## Architecture

- **Filter plugins**: each filter is a separately compiled CUDA shared library
  (`libcompressed_<name>_plugin.so` / `.dll`), dynamically loaded via a
  singleton hook header (`filter::<name>::instance()`, `available()`,
  `forward()`, `backward()`), all sharing the signature
  `cudaError_t fn(const uint8_t*, uint8_t*, size_t length, size_t typesize, cudaStream_t)`.
- **Pipeline**: `apply_forward_pipeline<T>` / `apply_backward_pipeline<T>`
  ping-pong between output and a temp buffer; backward iterates the filter
  list in reverse. Filters that fail to load are skipped with a warning.
- **Chunks**: `compressed_chunk<T>` stores compressed blocks (~64 KB nvcomp
  blocks), per-block sizes, the `nvcomp_context`, **the filter list used**
  (so per-chunk filter choices need no decoder changes), and an optional
  `constant_value` short-circuit for fully constant chunks (bitwise compare,
  checked on host before upload).
- Defaults come from `compressor<T>::get_default_filters()`, overridable per
  call via the `_filters` argument.

## Current per-type default pipelines (empirically settled)

| Type      | Pipeline                     | Notes                                                                                               |
|-----------|------------------------------|-----------------------------------------------------------------------------------------------------|
| uint8     | `delta`                      | zigzag pointless without a shuffle stage; consider benchmarking `{}` (no filter) for mask-like data |
| uint16    | `delta(+zigzag) + shuffle`   | zigzag inside the delta kernel; confirmed cratio win                                                |
| uint32    | `xordelta + shuffle`         | switched from `delta + shuffle` based on measured stats (see findings)                              |
| f16 / f32 | `fmap + shuffle + bytedelta` | **+0.1–0.3 cratio over previous `xordelta + shuffle`**                                              |

## Key empirical findings (do not re-litigate without new data)

1. **Zigzag** (signed-residual → small-unsigned remap inside the delta kernel)
   helps 16-bit data clearly, but showed no gain on uint32. Reasons: (a) on
   uint32 the multiple identical sign-extension byte planes get LZ-deduped by
   zstd anyway; (b) much of the uint32 corpus is piecewise-constant (residuals
   exactly 0, no sign bytes to clean); (c) zigzag only pays when a
   position-sensitive stage (shuffle) follows the delta.
2. **uint32 corpus has three clusters** (from analysis stats):
   piecewise-constant (runs > 0.99 — IDs/masks), structured (entropy 2–6),
   and noisy-limited-range (~24 live bits, top byte ~constant, entropy 6–7.4).
   In **every** chunk, XOR residuals were far sparser than arithmetic ones
   (xor_mean 1.7–11 bits vs delta needing 22–28 bits) → values jump between
   widely-spaced levels sharing most bits → `xordelta` is the right family.
3. **Full-width subtractive delta fails on noisy floats due to borrow
   propagation**: low-mantissa Monte-Carlo noise injects carries into the
   clean exponent/high-mantissa bytes. f32 (2–3 noise bytes) always lost;
   f16 (≤1 noise byte) lost only on noisy channels. Fix: do the delta
   **per byte lane after shuffle** (= our `bytedelta`), which confines
   carries; lane-delta on a pure-noise lane is entropy-neutral
   (uniform − uniform mod 256 = uniform). This is why
   `fmap + shuffle + bytedelta` works.
4. **`fmap`** = monotonic IEEE-754 order map (negative → flip all bits,
   positive → set sign bit; exact inverse in backward). Bijection over all
   bit patterns → NaN/Inf/−0.0/denormals round-trip bit-exactly. Makes
   integer ordering match numeric ordering so deltas behave across sign and
   magnitude changes. Runs FIRST in the float pipeline. typesize 2/4/8;
   rejects 1.
5. **`bytedelta` semantics**: per-lane byte delta over **already-shuffled**
   data (`stream_len = length / typesize`, lane reset at `tid % stream_len == 0`).
   It does NOT include the transpose — must be preceded by `shuffle` in the
   forward list. No zigzag needed after it (nothing position-sensitive
   follows; zstd's entropy stage doesn't care which symbols are frequent).
6. **Second-order delta never beat first-order** on this corpus
   (noise amplification: each delta order ~doubles noise variance).
7. **Statistical filter selection was tried and removed** (didn't pay off in
   practice). Artifacts kept for reference: `analysis_kernels.cu` /
   `analysis.h` (single-pass stats kernel: SAD d1/d2, xor popcount, run
   count, 256-bin byte histogram) and `select.h` (pipeline pruning).
   Known flaw if revisited: the Laplace `bits_d1` estimate uses the **mean**
   |residual| and is wildly inflated by rare huge spikes (piecewise-constant
   data showed bits_d1 ≈ 16–22 despite 99.99% zero residuals). Fix would be
   accumulating Σ bit_length(zigzag(r)) via `__clz` instead of Σ|r|.
8. Diagnostic logging from multiple threads raced (interleaved lines) —
   buffer one record per line before writing.
9. **2D locality: horizontal per-row delta reset is a (small) uniform
   regression; vertical "up" prediction is the right lever.** Measured A/B
   (Blue_Lagoon + MonzaSP1, zstd_gpu, identical binaries via the
   `COMPRESSED_DISABLE_2D` env toggle): resetting the horizontal delta/XOR at
   each scanline start lost on **8/8** type×image cases by ~0.01–0.09%. Reason:
   the reset replaces one (spatially meaningless) wrap-around residual per row
   with a **full literal**, and on this corpus the wrap residual is still
   cheaper than an absolute value. So the roadmap's "reset delta at row starts
   = strict improvement" was **wrong on this data**. The next lever tried was
   *vertical* prediction (residual against the pixel directly above): forward
   one-thread-per-element (neighbour `-1` → `-width`, coalesced), backward a
   per-column prefix scan (first row of each chunk a literal so chunks stay
   independently decodable). It was prototyped behind the `row_stride` arg and
   then removed once measured.
   **Result: vertical also LOST, by more than row-reset — 8/8 cases, ~0.7–2.3%
   worse than 1D horizontal** (Blue_Lagoon/MonzaSP1, zstd_gpu; worst = Monza
   float −2.3%, half −1.5/1.7%, uint16/uint32 ~1%). Takeaway: **horizontal
   (left) correlation dominates vertical on this corpus**; predicting from the
   pixel above discards the strongest neighbour. So *neither* simple 2D
   predictor (row-reset, vertical) beats plain 1D horizontal. The only 2D
   approach that can win is one that **combines** left+above and selects
   locally (MED/LOCO-I) — it keeps the dominant horizontal term while
   recovering vertical edges (see finding #10). Consequently **1D horizontal is
   the default, and the row-reset and vertical kernels were removed** (only the
   `row_stride` filter-ABI arg remains, currently unused). Don't re-run
   row-reset or vertical-only expecting a win without new data/corpus.

10. **MED / LOCO-I (JPEG-LS) predictor: implemented, measured, not a win on
    this corpus.** Added as a real filter (`med` plugin, value-domain 2D median
    predictor over left/above/above-left, zigzag on 16-bit, parallel forward,
    anti-diagonal wavefront backward). A/B (zstd_gpu) replacing the per-type
    predictor: **uint16** = a wash (MonzaSP1 **+0.54%**, Blue_Lagoon −0.12%) —
    the clean 2D-vs-1D-delta test, MED only helps on structured/CGI content;
    **uint32** = clear **loss** (MonzaSP1 **−3.76%**) because subtractive
    residuals fight uint32's XOR-friendly structure (confirms finding #2 — keep
    `xordelta`). half/float untouched (control held byte-exact). Net: even the
    "good" 2D predictor gives at best marginal ratio here, and its wavefront
    backward makes decompression far costlier (≈ one kernel launch per
    anti-diagonal). **Defaults are delta/xordelta and the `med` plugin was
    removed** (not worth the maintenance for no benefit); this finding is kept
    so it isn't re-attempted blindly. Overall takeaway across findings #9–#10:
    **2D spatial prediction (row-reset, vertical, MED) does not beat 1D
    horizontal on this corpus** — the ratio headroom is elsewhere (roadmap #1
    cascaded-for-IDs, #2 bitshuffle, #3 cross-channel decorrelation). If MED is
    revisited, it's most promising on structured integer AOVs, and would need a
    cooperative-groups single-launch wavefront backward before the decode cost
    is acceptable.

## Perf / memory findings (A/B campaign, Sept 2026; do not re-litigate without new data)

Measured with paired A/B runs against a frozen baseline binary (`tools/ab_bench.py`, 5-minute budget per
comparison) on a stratified tile-mosaic corpus (`tools/make_bench_corpus.py`); full log in `benchmark/ab/REPORT.md`
(gitignored). Tuned on RTX 5080 / 32 threads / Windows 11: structural fixes hold anywhere, the constants may shift.

- **nvcomp scratch is codec- and architecture-specific.** zstd compress: ~420 MB *fixed* (barely grows with block
  count; 588 MB at 64 KB blocks). deflate/gdeflate: ~0.19 MB per 32 KB block; lz4: 32 KB per block; snappy/cascaded
  ~0. So: batch a whole band into one call (`compress_batch`) and size batches per codec (`batch_bytes()`), and bound
  the batches in flight per device with **lanes** (`run_lanes`, default 2) - unbounded parallel calls multiply scratch.
- **GPU engine (G-campaign, Sept 2026; gains vs the old engine at the same block/chunk, bit-exact):** zstd_gpu compress
  3.4 -> 5.1 GB/s, decompress to device 3.3 -> 19.5, to host 1.7 -> 3.3; lz4/snappy/deflate/gdeflate similar
  (compress ~2.5x, decompress to device 5-7x). What mattered, in order: (1) the backward filters were single-block
  scans (fixed, CUB device scans); (2) 2 lanes = one batch uploads/filters while the other's nvcomp kernels run;
  (3) pinned double-buffered staging with coalesced windows instead of pageable copies (the host thread staged every
  byte at ~8 GB/s); (4) compaction via the `gather` plugin (cub batched memcpy) - ~1000 per-block memcpys cost ~9 ms
  of host time per batch, and **`cudaMemcpyBatchAsync` was no faster** (driver still splits it); (5) batches: zstd/lz4
  128 MB, snappy/deflate/gdeflate 64 MB, cascaded 16 MB; decompression 64 MB. Cost: VRAM (zstd compress ~1-2.2 GB,
  decompress ~0.5-0.65 GB); knobs `COMPRESSED_GPU_LANES`, `COMPRESSED_GPU_{COMPRESS,DECOMPRESS}_BATCH_MB`,
  `COMPRESSED_GPU_STAGING_MB` are still env-tunable (marked `ponytail:`) until the VRAM budget is settled.
  **Ceilings now:** zstd compress is nvcomp-kernel bound (~3.7 GB/s per stream, no zstd compression options in
  nvcomp 5); decompress to host is host bound (~3.3-3.5 GB/s for every codec: PCIe + pinned->pageable copy + first-touch
  page faults on fresh output vectors).
- **Don't pin per read.** `cudaHostRegister` of the ring buffers cost 50-130 ms per read (more than the zstd kernels);
  pageable copies are faster overall. **Ring slots > 2 bought no speed** and cost >1 GB RAM/VRAM on large images.
- **blosc2 threading goes through `blosc2_set_threads_callback`** onto one process-wide, intentionally leaked pool.
  A context with its own threads (nthreads > 1) spawns/joins them per context (per-call contexts were up to 7x slower)
  and - if destroyed at DLL unload, e.g. a `thread_local` one in the Python extension - **hangs the process at exit**.
- **Reads are now OpenEXR-decode bound**: a compressed read costs about the same as a plain OIIO read + deinterleave
  (the library adds ~0-20 ms); the GPU is idle >80% of a read. Next lever: parallel `ImageInput` readers.
- **Device I/O** (`device_span`, `from_cuda` / `decompress_into` in Python): decompressing into device memory is ~40%
  faster than into host vectors; compressing from device memory only ~9% faster (the upload was never the cost).
- **google-benchmark `real_time` is already per iteration** - never divide by `Iterations(3)` again.
- Tests: the corpus round-trip gate (`COMPRESSED_BENCH_IMAGES`) must stay bit-exact; always also run the Python
  suite - it is the only place the library loads as a DLL (the exit hang only showed there).

## Deployment / build variants

- **Three PyPI projects from one tree**: `compressed-image` (cpu-only, all OSes),
  `compressed-image-cu12`, `compressed-image-cu13` (linux+windows). Same
  `compressed_image` import package. Selected by `COMPRESSED_IMAGE_GPU_VARIANT`
  (`cmake/setup_cuda.cmake`), rewritten into `pyproject.toml` + `SKBUILD_CMAKE_DEFINE`
  by `tools/wheel_variant.py`; `.github/workflows/cmake-wheels.yml` builds cpu on every
  push and all three on release / manual dispatch.
- **Nothing links against CUDA.** cudart, nvcomp and the filter plugins are all dlopen'd
  by name; nvcomp and the plugins statically link cudart. So a gpu wheel ships
  `cudart64_N.dll`/`libcudart.so.N` (taken from the build toolkit), `nvcomp64_5.dll`/
  `libnvcomp.so.5` and the plugins next to the extension and needs only an nvidia
  driver (cu12 ≥ 525, cu13 ≥ 580). The cpu variant needs no toolkit even to *build*:
  the runtime headers come from nvidia's redist (`cmake/fetch_cudart.cmake`, pinned
  13.x) and it never probes for gpu libraries at runtime.
- **The cudart probe is pinned to the compile-time major** (`cuda_hook.h`,
  `CUDART_VERSION / 1000`). Never widen it to "whatever is installed": `cudaDeviceProp`
  changed layout in 12 and 13 and CUDA 12 redirects `cudaGetDeviceProperties` to a
  `_v2` export by macro that string-based symbol lookup bypasses - a cross-major load
  silently corrupts memory instead of failing.
- Runtime files install to `COMPRESSED_IMAGE_RUNTIME_INSTALL_DIR` (= the extension's
  dir under scikit-build); `compressed_stage_gpu_runtime(<target>)` mirrors that into
  the build tree. Linux ships real files under the soname, never symlinks (a symlink in
  a wheel becomes a full copy).

## Build / test / benchmark (Windows dev box)

- Build (Ninja, release): `cmd /c "\"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat\" >nul && cmake --build bin-int/compressed-image/x64-release -- -k 0"`
  (the vswhere warning is harmless; the `docs` target fails on 3 pre-existing doxygen errors - ignore it). Re-run
  `cmake bin-int/compressed-image/x64-release` after adding a plugin.
- Unit tests: `bin-int/compressed-image/x64-release/test/compressed_image_test.exe`. Lossless gate (must stay
  bit-exact): same exe with `COMPRESSED_BENCH_IMAGES=<repo>/benchmark/images_small --test-case="*Corpus*,*IEEE*"`.
  Python: `python -m pytest python/test -q` (root conftest.py finds the staged build package); must exit cleanly.
- Benchmarks: `tools/ab_bench.py run NAME --filter RE --exe <frozen exe> --env KEY=VAL ...` then
  `compare BASE CAND`. Freeze binaries under `benchmark/ab/bin_*` (gitignored, with BUILT_FROM.txt). Bench env
  knobs: `COMPRESSED_BENCH_{BLOCK_SIZE,CHUNK_SIZE,CLEVEL}` (unset = per-codec defaults). Profiling:
  Nsight Systems 2026.1 (`nsys profile -t cuda,nvtx`, export sqlite) - nvidia-smi utilisation under-reports.
- Campaign state lives in `benchmark/ab/REPORT.md` (read its last sections first) and the auto-memory.

## Known issues / tech debt

- **bytedelta exports `int` overflow: FIXED.** The delta-family kernels now use
  `size_t` throughout for lane/length/position math.
- **bytedelta tail bytes**: forward processes all `length` bytes, backward
  reconstructs only `typesize * stream_len` — bytes beyond that (when
  `length % typesize != 0`) are never inverted. `fit_block_size` should
  prevent this; add an explicit `length % typesize != 0 → cudaErrorInvalidValue`
  guard in both exports.
- **Backward-scan occupancy: FIXED.** `bytedelta` / `delta` / `xordelta` backward
  are now cub single-pass device scans (bytedelta: scan-by-key per lane); they
  were 1-8 block loops and took more time than nvcomp's zstd decompression.
- Add a round-trip unit test pushing ±0.0, ±Inf, multiple NaN payloads,
  denormals, FLT_MAX/MIN through the full `fmap + shuffle + bytedelta` chain
  (memcmp). Failure mode would be silent corruption.

## Roadmap (priority order, ratio-per-effort)

1. **Route ID-like channels to the Cascaded codec** (zero new code — the
   `compression_options` variant already includes it). Cascaded
   (RLE+delta+bitpack) beats zstd on piecewise-constant uint32 (IDs, masks,
   coverage) and is much faster. Needs per-channel codec choice, e.g. by AOV
   name.
2. **bitshuffle filter** (drop-in, same plugin signature): bit-level
   transpose; isolates live/dead bits that byteshuffle mixes within boundary
   bytes; effectively free fpzip-style sign/exponent/mantissa separation for
   f16. Benchmark vs `shuffle` inside the float pipeline.
3. **Cross-channel decorrelation** (preprocessing stage before per-channel
   split): reversible RCT (lossless JPEG 2000) or YCoCg-R for RGB; simple
   inter-channel deltas for normals. Biggest win for RGB beauty / natural
   images; doesn't disturb tuned per-channel filters.
4. **2D prediction** (the big format project): scanline-stride (`row_stride`)
   is now plumbed through the filter API (see finding #9). Step 1 (reset delta
   at row starts) was tried and is a **regression** — removed. Step 2
   (up-delta / vertical) was tried and **lost** (finding #9). Step 3 (MED /
   LOCO-I, the `med` plugin) was implemented and tried and is **also not a win**
   here (finding #10: uint16 wash, uint32 loss). All three 2D tiers are now
   exhausted on this corpus — **1D horizontal is the default**. Ratio headroom
   is in #1/#2/#3 below, not 2D prediction. `row_stride` plumbing + the `med`
   filter are kept for opt-in / future structured-AOV use.
5. **If static pipelines stop sufficing**: per-AOV-name pipeline/codec table
   first; then sampled micro-trial (filter + compress ONE 64 KB block through
   the 2 candidate pipelines, pick the winner for the chunk — <1% overhead,
   measures the real objective including LZ effects, unlike the removed
   statistical estimators).

## Conventions for future changes

- New filters follow the plugin pattern: `<name>_kernels.cu` exporting
  `run_<name>_forward/backward` with the shared signature; hook header
  cloned from `bytedelta.h`; CMake target `compressed_<name>_plugin`
  (name must match the hook header's `s_plugin_name`).
- pip/format changes that alter what backward must do require versioning —
  `compressed_chunk` already stores the filter list, so *which* filters ran
  is covered; *how* a filter behaves (e.g. block-boundary resets) is not.
- Benchmark protocol: compare real compressed sizes per channel category
  (smooth AOVs / noisy beauty / IDs / natural), not entropy proxies; dedupe
  repeated chunks before aggregating; one variable at a time.