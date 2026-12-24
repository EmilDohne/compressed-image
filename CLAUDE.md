# CLAUDE.md — compressed_image project context

GPU image-compression library. Per-channel compression of natural images and
CGI/VFX imagery (including AOVs: depth, normals, position, IDs, beauty passes)
through a filter pipeline followed by nvcomp batch compressors (zstd, lz4,
deflate, gdeflate, snappy, cascaded). Primary constraint: **compression
speed** (nvcomp kernels are ~98% of runtime; filters ~1.6%). Everything must
be strictly lossless (bit-exact, including NaN payloads, ±Inf, −0.0,
denormals).

## Architecture

- **Filter plugins**: the filters are separately compiled CUDA shared libraries
  (`libcompressed_<library>_plugin.so` / `.dll`), loaded at runtime through one hook class
  (`cuda::filter::<name>::instance()`, `available()`, `forward()`, `backward()`, all in
  `cuda/plugins/filters.h`). Every entry point has the signature
  `cudaError_t run_<name>_{forward,backward}(const abi::filter_batch&)`. The structs that cross the
  boundary are in `cuda/plugins/abi.h`, which both sides include.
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

Sept 2026 filter campaign (finding #11); ratio change vs the previous default on the 2048 corpus, real nvcomp:

| Type   | Pipeline                              | zstd_gpu | lz4_gpu | snappy | deflate | gdeflate | previous default             |
|--------|---------------------------------------|---------:|--------:|-------:|--------:|---------:|------------------------------|
| uint8  | `delta + zigzag + bitshuffle`         |    +7.6% |    +65% |   +19% |    +32% |     +28% | `delta`                      |
| uint16 | `delta + signmag + bitshuffle`        |    +4.9% |    +30% |   +18% |   +9.0% |    +8.6% | `delta(+zigzag) + shuffle`   |
| uint32 | `delta + signmag + bitshuffle`        |    +7.6% |    +21% |   +16% |    +10% |     +10% | `xordelta + shuffle`         |
| f16    | `fmap + delta + zigzag + bitshuffle`  |    +4.2% |    +22% |   +11% |    +12% |     +11% | `fmap + shuffle + bytedelta` |
| f32    | `fmap + delta + signmag + bitshuffle` |    +6.3% |    +40% |   +22% |    +16% |     +14% | `fmap + shuffle + bytedelta` |

`delta` is now a pure two's-complement delta (its old built-in 16-bit zigzag is the explicit `zigzag` filter).
`shuffle`, `bytedelta`, `xordelta` are no longer in any default but remain available via `_filters`.

**zstd_gpu and snappy_gpu then go 2D (finding #12):** `delta` -> `med` and `hilbert` before `bitshuffle`, e.g. f16 =
`fmap + med + zigzag + hilbert + bitshuffle`. Gain on top of the table above: zstd f16 +6.2%, f32 +5.7%, u16 +6.2%,
u32 +6.4%, u8 +10.1%; snappy +6.9..8.4%.

**Every nvcomp codec then ends in `planepack` instead of `bitshuffle`, all on the 2D pipeline (finding #13):** e.g. f16 =
`fmap + med + zigzag + hilbert + planepack` (cascaded keeps its own). Real library bytes vs the finding #12 defaults,
1024 mosaics / 3 full frames: zstd_gpu +2.9..4.2% / +5.8..6.5%, lz4_gpu +42..65% / +70..96%, snappy_gpu +38..68% /
+38..60%, deflate_gpu +36..56% / +44..72%, gdeflate_gpu +44..70% / +52..85%; no category negative. Ratio measured
only; the compress/decompress timing gate (S3) is still open.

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

11. **bitshuffle after a sign-folded delta is the per-channel win (Sept 2026 filter campaign).** Method: numpy
    replicas of every filter + per-64 KB-block CPU zstd-3 as proxy (within 0.2-1.2% of nvcomp zstd sizes, rankings
    held), ~40 pipelines x 6 type views x 3 images, then the winners measured with real nvcomp (table above; lossless
    gate bit-exact). Lessons:
    - **`bitshuffle` = bit planes over the whole chunk** (plane k = bit k of every element). After delta + a sign
      fold, small residuals leave the high planes all-zero. It lost everywhere *without* the sign fold (and after
      xordelta / bytedelta).
    - **Sign fold choice matters: `signmag` (|r|<<1 | sign) vs `zigzag` (2|r|-1 for negatives).** Data converted from
      a narrower type (half read as float, quantised uint16/32) has trailing zero bits in every residual; zigzag
      turns them into copies of the sign plane (up to 14 identical incompressible planes on half->float), signmag
      keeps them zero. zigzag + bitshuffle was -26% on float and -10% on uint16; signmag +6.3% / +4.9%. On uint8
      zigzag wins (+7.6% vs -0.6%: -1 -> 1 costs one bit, signmag's -1 -> 3 two). Native f16: equal (zigzag kept).
    - **Chunk-wide planes vs per-64 KB-block planes**: chunk-wide wins with signmag; per-block only helped when
      zigzag's duplicated sign planes needed to sit in one LZ window (i.e. it was masking the zigzag problem).
    - Byte `shuffle` after the sign-folded delta was +2.9% (native float) to -2% (half->float): bitshuffle dominates.
    - `shuffle + bytedelta` beat `xordelta + shuffle` on uint32 by +2.1% (every category) - moot now.
    - **Remaining losers under bitshuffle: piecewise-constant channels** (cryptomatte IDs, alpha, cryptomatte
      preview: -20..-60% in ratio, but tiny in bytes). A per-chunk choice between the default and a byte-shuffle
      pipeline, decided by compressing one 64 KB input sample through both (roadmap #5), measured +1.3..2% on top of
      the new defaults in the proxy (oracle +1.7..2.5%).
    - **Cross-channel prediction is the largest remaining lever:** R-G, B-G in fmap space before the per-channel
      pipeline measured +13.4% overall on the RGB(XYZ) triples of the corpus (proxy): beauty/effectsResult +11-15%,
      reflection +37%, specular +73%, grey VRayAO +200%, Blue_Lagoon (float) +2.5%; it loses on bump normals (-15%)
      and GI (-9%), so choose per channel (+14.6% then). Needs a decode dependency between channels (roadmap #3).

12. **2D does win once the tail is bitshuffle: MED predictor + Hilbert-curve reorder (Sept 2026, supersedes the
    "2D is exhausted" conclusion of #9/#10, which were measured with the byte-shuffle tail).** Proxy lab (numpy
    replicas, per-64KB CPU zstd-3; matched real nvcomp within ~0.3% on the winners) over 3 images x 6 type views:
    - Tested and **lost**: Lorenzo W+N-NW (-0.8..-8%, doubles noise), W+NE-N, damped/partial gradients, CDF 5/3 and
      Haar wavelets 1-3 levels (-3..-50%), SZ3-style linear/cubic interpolation pyramids, JPEG-XL-style error-driven
      predictor selection (errsel), serpentine scan, Morton order (worse than Hilbert), row restarts (see below).
    - **avg(W,N)** is the best *noisy-beauty* predictor (noise gain 1.5 vs 2 for W) but wrecks piecewise-constant
      channels (cryptomatte, alpha: -15..-35%). A float blend of sub-predictors weighted by their causal errors
      (JPEG-XL WP flavour) is similar. **MED** is the only predictor positive on every category.
    - **Hilbert reorder** (64x64 tiles per band of 64 rows, Hilbert curve inside, remainder raster) of the residuals
      before bitshuffle: +2..4% alone, most of it LZ / bit-plane locality (reordering plain W-delta residuals gets
      ~85% of it); cryptomatte +20..57%. Tile 32/64/128 within 0.1%.
    - **MED + Hilbert** stacks: native half +6.5% (alpha +15, beauty +5.9, crypto preview +48, smooth AOV +8.2),
      native float +3.7%, every bench view +5.9..10.3%. Per-chunk choice among all candidates would add only
      +0.6..1.4% more; not done.
    - **Layout for parallel decode costs nothing:** MED strips of 128 columns whose first column predicts from N
      (warp wavefront per strip, no block barriers) is +0.2% *better* than unconstrained MED; 32-col strips -0.5%;
      restarting the vertical prediction every R rows loses badly (R=64 -1.3%, R=16 -12%) - don't.
    - **nvcomp codec caveat:** lz4 (either `data_type`) and deflate/gdeflate at `algorithm=1` (their default) *lose*
      3-11% with MED/Hilbert although CPU zlib-1 gains 4%. With deflate `algorithm=2` they gain (+5..10%) - and
      algorithm 2 alone is +12..24% over algorithm 1 on bitshuffled data (deflate f16 34.2 -> 28.6 MB with 2D). lz4
      `data_type=char` (nvcomp's default; we set T) is +4..16% on the 1D pipeline. Both are codec-mode decisions
      (speed), not taken yet.
    - **Decode cost** of MED: the per-chunk wavefront is latency-bound (~290 dependent steps; one chunk per launch
      left ~1 warp per SM): decode-to-device went 11 -> 22 ms on Monza half. Fixed by fanning the per-chunk backward
      filters of a batch over 8 streams per lane (`filter_streams`): now ~1D speed (Monza 13-15 vs 16 ms, Opel
      equal). Register prefetch of the residuals did nothing (not load-latency bound). Compress speed unchanged.
      Superseded Sept 29 by batched filter launches (one grid covers every strip of every chunk of a batch); the
      stream fan-out is gone.
    - Channels stay independent; chunks stay independent (row 0 of a chunk predicts from W, tiles never cross it).

13. **`planepack` (sparse bit planes) replaces `bitshuffle`; context modelling does not pay (Dec 2026, research2/
    context-model, lab `tools/research/lab_planepack.py`).** Format per
    chunk of n elements (g = n / 8 groups): one class byte per group (bit length of the OR of its 8 residuals), then for
    plane k one byte (bit k of the 8 elements) per group with class > k, then the n % 8 tail raw, zero-padded to the
    element size. Decode = class histogram per 256-group block, one exclusive scan, a ballot-ranked gather: no
    dependency chain. A chunk whose packed form would not be shorter is stored as is (`compressed_chunk::unpacked_bytes`
    == 0), so output never exceeds input; the packed length is variable, so the compressors run it around the nvcomp
    call (`pack_forward` / `unpack_backward` in filter.h, one length readback + sync per batch), not the ping-pong.
    - Real library bytes (1024 mosaics, vs bitshuffle defaults): zstd u8 +4.2, u16 +2.9, u32 +2.9, f16 +3.1, f32 +3.1%
      (lab replica within 0.5 pt); categories natural +0.4..1.9, beauty +2.0..3.5, smooth +3.0..5.2, IDs +41..107,
      alpha +35..61%. Full frames zstd +5.8..6.5% (Opel +13.2, Monza +2.3, Blue_Lagoon +0.6%): Monza's 40-row chunks
      skip Hilbert, and raster-order groups gain more (below). lz4 / snappy / deflate / gdeflate +36..70% overall: without an entropy stage (lz4, snappy) or with
      a weak one (deflate algorithm 1) the codec cannot squeeze bitshuffle's sparse all-zero plane runs; planepack
      removes them explicitly. With planepack the 2D stages also win for lz4 / deflate / gdeflate (+3.8..7.3% over 1D,
      every category positive), which reverses the finding #12 caveat.
    - Chunks under 64 rows (no Hilbert, raster groups of 8) gain more, not less: zstd +5.7..9.2% in raster order.
    - Block size barely matters for planepack (zstd 16 KB within -0.5..+0.3 pt of 64 KB), unlike bitshuffle (16 KB
      -2..-4%); the output averages 16-20% of the chunk (max 87%). Smaller blocks are a speed lever to test in S3.
    - Tested and **lost**: per-context bias correction in MED (u8 +3.6% only; u16 -6.7, u32 -19, f32 -2%: destroys the
      trailing-zero planes of quantised data), a causal JPEG-LS-like activity class (+0.6..2.9%, serial decode),
      per-class byte streams (-11% zstd, -39% ANS), an ndzip-style non-zero-plane bitmap per group (f16 +1.6% vs +3.3%),
      group sizes 4 / 16 / 32 (8 best). An ideal context-conditional arithmetic coder would give ~+9.7% on u8: out of
      reach with nvcomp's coders.

14. **Integer images read as float: per-chunk `q255` / `q65535` heads (Dec 2026, research4/qfloat, lab `r4/labq.py`).**
    OpenImageIO converts uint8 / uint16 to float as `v * float(1 / N)` (multiplication, not division: they differ on 126
    of 256 levels in float32; half results agree), so a JPEG / cryoET counting frame / camera RAW read as float holds levels
    k / N that are unevenly spaced as bits and the fmap'd MED residuals are large (photo f32 zstd_gpu 6.1 vs CPU zstd 7.3).
    `q<N>` (plugins/common/quant.cuh) is an involution that swaps level `table(k)` with the denormal pattern `k`
    (k = 1..N; half q65535 only k <= 255, so the code range stays below table(1)); it replaces `fmap` at the head, float32
    then folds with zigzag (no trailing zero bits: +7..21% over signmag in the lab). Chosen per host chunk like f2h:
    all 4096 sampled elements must be levels and one must be neither 0 nor 1 (masks keep fmap, which keeps CG half
    bytes identical); order f2h > q255 > q65535; per colour group, with cross keys 3 / 4 (child = q(q(c) - q(p))).
    Mixed batches run the differing elementwise stages per run of chunks (`cuda::apply_forward_pipelines`), the rest
    once; the per-chunk predictor choice (med / none / med2, one select launch) covers q and f2h chunks too, with the
    folds then run per run over its fold table. On top of q alone it gives (zstd_gpu, 1024 mosaics) cryo frame f32
    43 -> 75 / f16 22 -> 40 (none), framesum 10.1 -> 12.1 / 5.1 -> 6.1, raw_cfa 3.46 -> 4.16 (med2); photos keep med.
    Real library, 1024 mosaics, zstd_gpu ratio before -> after: float32 photo_jpg 6.09 -> 27.7, cryo frame 9.3 -> 43.2,
    framesum 2.19 -> 10.1, raw_cfa 2.17 -> 3.46; float16 photo 4.54 -> 14.2, frame 7.2 -> 22.4, framesum 1.53 -> 5.10
    (raw CFA as half is already lossy: unchanged). lz4 / snappy / deflate / gdeflate gain alike (-60..-83% bytes).
    CG, photo EXR, tilt and tomo floats: byte-identical (no chunk triggers).
    Rejected: a per-chunk sorted palette (same gain as q within 1%, but needs a stored palette and a GPU sort);
    exact-integer floats (no corpus data); a 64K-entry LUT permutation for half q65535 above 255 (no corpus gain:
    raw CFA as half collapses levels anyway). Not covered: floats made by division (numpy `a / 255`) - another table.

15. **Per-chunk GPU predictor choice: MED / none / `med2` (Dec 2026, research4/gpu-pred).** The default (or f2h / q)
    pipeline only, with a known width; explicit `_filters` are kept. `run_med_select_forward` samples every 16th
    row and scores each candidate by the bit length of the OR of each 8-element group's folded residuals (what planepack
    stores); an alternative must be >= 1/32 cheaper. `none` drops med and the fold, `med2` is MED over the 2x2 phase
    planes (Bayer CFA; backward = the same warp wavefront per phase plane). Estimate, choice and forward run in one
    launch (a two-launch version cost +2..6% compress); the choice is stored as the chunk's filter list, so the decoder is
    unchanged. zstd_gpu, 1024 mosaics: cryo frame u8 +83% (none), framesum u16 +28%, raw CFA u16 +20% (med2), CG and
    photos +-0.1%; other gpu codecs alike. Cost: nvcomp compresses the med2 output of CFA ~16% slower. A per-chunk
    zigzag/signmag choice (branch research4/gpu-pred-fold2) fixed 8-bit photos stored as half (+45%) before the q heads
    existed; on top of them it changes 0 bytes, so it is not merged.

16. **Per-chunk CPU pipeline choice (Dec 2026, research4/cpu-sel).** Each blosc2 chunk picks left delta + bit planes
    (filter id 160, as before), raw bit planes, MED, Bayer MED (stride 2) or byte shuffle from 8 x 1 KB samples:
    per-plane binary entropy for zstd, non-zero plane bytes per 8-value group for lz4 / lz4hc / blosclz (no entropy
    stage); blosclz never takes Bayer (-28%). MED runs outside blosc2 over the chunk with the row width from the
    channel, restarting the vertical prediction every 64 rows so strips decode in parallel. **Format:** raw / MED /
    Bayer chunks use the new user filter id 161 (predictor in filter-meta slot 3, width in slots 0-2) so older builds
    fail with BLOSC2_ERROR_FILTER_PIPELINE instead of silently running their left-delta inverse; delta and shuffle chunks
    keep their old headers and stay readable by older builds. vs the previous defaults (zstd, native types): cryo frame
    +84%, framesum +27%, photo_jpg +18%, sRGB photos +13%, CFA +15%, CG +3..5%; no category x codec loses. The serial MED
    inverse made decompress +25% slower; an SSE4.1 wavefront (one row per lane, lane k a step behind lane k-1, residuals
    transposed per tile) brought it to +6% (u8 MED inverse 28 -> 7 ms per 16 MB; CFA mosaics still +40%: Bayer u16
    fills 8 lanes). **Time-aware pick:** MED / Bayer must beat the other estimates by 10% (`s_predict_margin`), and
    zstd / lz4 take shuffle only by the old equal-neighbour rule (cost-based shuffle picks cost SHADOWS +75% compress for
    +4%): without it CG paid +24% compress / +21% decompress for +4% ratio; with it, all 46 mosaics vs the previous
    defaults: compress -11%, decompress +5%, ratio +11% (CG within ~5% both ways, CFA decode still +40%). The 2D residual
    buffer comes from a small process-wide cache (a fresh 1.25 MB buffer cost ~180 us of page faults per image).
    Colour prediction for CPU chunks: finding #17. **AVX2 inverse (research4/cpu-decode):** 32 / sizeof(U) rows per 256-bit wavefront (each half transposed
    by the SSE tile code), the skew's ragged edges masked inside the vector loop instead of scalar, the history in named
    locals (an array indexed by `j % Stride` kept the chain in memory), MED as min(lo + sat(hi - nw), hi) for 8/16-bit:
    1024x704 inverse single-threaded u8 MED 360 -> 265 us, u16 Bayer 405 -> 315, u16 MED 498 -> 360. decompress_host
    does not move (10 reps: CFA -0.4%, photo_jpg +4.7%, noise +-4%): a 1.44 MB CFA chunk at 32 threads is ~200 us =
    blosc2 ~75 + inverse ~75, the inverse dispatch-bound (11 strips of ~27 us take 75 us); a shared-counter
    `parallel_for` (caller + pool pull strips) showed no win either. The CFA gap to the pre-campaign build (0.42 -> 0.60
    ms per image) was the second pool dispatch after blosc2's threaded pass (waking the threads, not the inverse's
    work): `decompress_strips` now decodes each strip's blocks (`blosc2_getitem_ctx` on a per-thread serial context) and
    inverts it in one pool task. Bytes identical; decompress_host raw_cfa -26%, photo_jpg -24% (CFA vs the pre-campaign
    build +43% -> +6%, photo_jpg now -12%).
    **Shuffle for noisy float chunks under zstd (research4/ratio-fix):** the bit-plane pipelines lost to the previous
    release's shuffle + bytedelta on noisy CG passes (F91 GI / lighting / reflection -4..-8%: the full-width delta's
    carries spread low-mantissa noise over every plane, finding #3). zstd float chunks now also weigh shuffle + bytedelta
    by the order-0 entropy of each byte lane's deltas (x1.37 half / x1.42 float), only when under half the bits are live,
    no 2D predictor wins and the values are not 8 / 16-bit levels (photos as float lost up to 13%), and compress those
    chunks at blosc clevel 1 (same bytes, -27% compress). cg_aov half zstd 14.02 -> 14.61 (release 14.60), compress -27%,
    decode within noise. Not taken: shuffle on noisier chunks (SHADOWS, cryo-ET: +0.3..1% ratio for +40..90% compress,
    +10..50% decode); a byte-shuffle retry for bit-plane chunks blosclz stores raw (photo_lin16 blosclz +4.7%, compress
    +100%); a bitshuffle instead of raw fallback for chunks planepack does not shrink (gpu cryo tomo +0.4%, but u8 / u16
    noisy data -2.6..-4.8% on every gpu codec).

17. **CPU colour prediction (Dec 2026, research4/cpu-colour, lab `r4/h_lab.py`).** In each colour group (R, G, B / X, Y,
    Z by name) R and B (X, Z) chunks may store c - p against the same chunk of G (Y): ints wrap, floats subtract in the
    fmap domain and store fmap^-1(diff) so the per-chunk pipeline's own fmap sees the difference (then MED / bit planes
    as usual). Star only (a parent never has a parent). Chosen per chunk by `colour_pays`: left-delta and MED residual
    estimates of both sides (each its cheaper one, MED x `s_predict_margin`), differences must win by `s_colour_margin`
    1.15 (1.05 took photo_srgb +3% for +37% decode). **Format / safety:** the chunk header gets the identity user filter
    162 (`s_colour_filter_id`) in slot 3, so builds before it fail with BLOSC2_ERROR_FILTER_PIPELINE; a chunk blosc2 would
    store memcpyed or as a special value (filters skipped, so the marker would not fire) stays unpredicted. The link is
    in memory: `cpu_chunk` is now immutable shared bytes plus `parent` (a snapshot of the parent chunk's bytes, so the
    parent channel may replace its chunk later); `decompress_chunk` decodes the parent into scratch and adds it, and
    throws if marker and link disagree. `image::decompress_into` decodes children to differences in the same parallel
    wave as everything else and adds the parent outputs in a second pass (64K-element pieces), so G is decoded once;
    single-channel, iterator and region reads decode the parent again; region reads never partially decode such chunks.
    Only the read path and the host-span image constructor (untiled) predict; `set_chunk` / iterator write-backs store
    plain chunks. Real library bytes, 46 mosaics, native types, all 4 cpu codecs vs no colour: photo_jpg +106% (zstd
    3.10 -> 6.75), cg_multi +17%, cg_aov +11%, cg_comp +7%, photo_srgb / photo_exr / lin16 0; losses only on
    non-native views (F91 GI as uint16 lz4 -15%, tiny bytes). Lab: G as the star centre gets ~all of the best-parent gain;
    the lab's per-channel choice matches the library within 1 pt. Time (A/B/A vs bin_r4_final3, cpu codecs,
    46 mosaics, `benchmark/ab/bin_r4_cpucol2`): decompress_host photo_jpg +17% (the first version, decoding R and B after
    a barrier on G with G decoded again per child, was +97%), CG +6..19% (A/A noise up to +17% in that run), others
    within noise, all +5.6%; construct_image_mem photo_jpg -9%, CG +10..17%, photo_srgb +8% (the estimate on chunks that
    then stay plain), all +4.2%; read_compressed all +2.4%. Open: the compress cost of the estimate (a build with `colour_pays` always false is
    -10% construct on photo_srgb at equal bytes, although it samples only 8 x 1 KB per chunk: profile the per-element
    `map_value` / `plane_stats` work before anything else; fewer samples or an early stop lose the CG gain, skipping the
    plain side's MED pass when left delta already decides is byte-identical but not measurable, research4/colour-cost). Measured afterwards: `colour_pays` is 75 us per chunk for zstd, 44 for lz4, single-threaded,
    and ran serially between the children's parallel compressions; the child estimates now go to the shared pool before
    the parents compress (only used if the parent's chunking matches, else estimated in place), and each sample's mapped
    values are cached (one map per element and side instead of up to ten). Bytes identical (920/920); construct vs before:
    cg_comp -5%, cg_multi -7%, photo_srgb -0.5..-2% (in noise). With the estimate switched off entirely photo_srgb is now
    +1.6% (noise 1%), so the earlier -10% probe no longer applies. colour links for `set_chunk` / iterator write-backs (cpu `m_siblings`), the grey-AOV case (all-zero
    differences become a blosc2 special chunk and stay plain).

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
  decompress ~0.5-0.65 GB); lanes, batch and staging sizes are `cuda::gpu_settings` (`set_gpu_settings`, Python
  `cuda.set_gpu_settings`); only the benchmark exe still reads the `COMPRESSED_GPU_LANES`,
  `COMPRESSED_GPU_{COMPRESS,DECOMPRESS}_BATCH_MB`, `COMPRESSED_GPU_STAGING_MB` env vars (in MB, for `ab_bench --env`).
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
  **Corrected Sept 28 on full frames** (that statement came from the 1024 mosaics): wide, few-channel images were
  +500 ms over OIIO (Blue_Lagoon 8000x4500 RGBA float: 990 ms vs 460) for two reasons, both fixed in `image.h`:
  (1) a gpu band was one chunk row = 4 x 1 MB, so 141 batched compress calls each paying upload + launch + sync -
  bands now span several chunk rows up to `s_gpu_band_bytes` (32 MB) per call, chunks stay 1 MB (`band_chunk_rows`);
  (2) sub-band reads of 8 MB were 4 EXR zip blocks per `read_scanlines`, starving OpenEXR's parallel decode -
  `s_sub_band_bytes` is 32 MB. Full-frame reads: Blue float gpu codecs 990 -> ~360 ms (now *below* a plain OIIO read),
  half -47%, cpu lz4 -42%; Monza -8..-30%. Cost +30..80 MB host RAM. 16/16 MB got most of it; 64 MB bands no better.
  In-memory compress (`construct_image_mem`) was already nvcomp-kernel bound (Blue float zstd 576 MB in 127 ms) -
  unchanged. The ~1.2 GB "mem_max" on the first gpu benchmark of a process is the one-time CUDA context + nvcomp
  module load, not a per-read cost (a second identical read adds 0.1 MB).
- **Decompression to host (Sept 28, full frames).** Every codec capped at ~4.5 GB/s because the output
  `std::vector`s were zero-filled on one thread before decoding (2.46 GB: 260-285 ms; first touch alone scales to
  ~30-45 ms on 8+ threads). Now: host-span overloads (`image`/`channel::get_decompressed(std::span...)`) that
  batch gpu channels and decode cpu chunks in parallel straight into the output; the vector API fills in parallel
  and calls them; Python allocates uninitialized numpy arrays + releases the GIL (`decompress_into` takes numpy
  too); pinned download pre-faults the outputs while the batch's kernels run; constant-chunk fills run async.
  Result: decompress_host geomean -31% (cpu lz4/zstd -40%, gpu -30%). Buffers reused (`decompress_host_reuse`):
  cpu lz4 15.5 GB/s, gpu ~8.5 GB/s. **gpu decode to host is now kernel-launch bound**: ~6000 per-chunk filter
  launches per frame (5 filters x 1 MB chunks) keep both lane threads ~90% inside `cudaLaunchKernel` while the gpu
  idles half the pass; lanes/slot size don't matter, and moving the download to a helper thread gained nothing
  (reverted). Done Sept 29: one launch per filter per batch (next bullet). Also: `hilbert` needs >= 64 rows per chunk,
  so 1 MB chunks of wide images (Monza 6400 float = 40 rows) get no Hilbert ratio gain; such chunks now skip hilbert
  (and med without a width) entirely instead of copying them.
- **Scaling campaign + batched filter launches (Sept 29, `benchmark/ab/scaling/`, report artifact linked in the
  auto-memory).** 15 images (512-4096 mosaics + the 3 full frames, up to 11608x6997x44 = 14.3 GB float) x 5 types x 10
  codecs: compress and decompress-to-device scale linearly; GPU decompress-to-host loses a median 15% on the full
  frames (host-bound); CPU codecs beat every GPU entropy codec into host memory; zstd_gpu has the best ratio in every
  type. Nsight (NVTX build via `build_profile.py`): every GPU path host-bound, GPU idle 49-73%. **Tracing inflates
  per-call costs**: it showed launches as 30-57% of host time, untraced they were ~8% (the A/B below) - verify any
  Nsight share with an A/B before acting on it. Fix shipped: a segment table in the plugin ABI
  (`abi::device_segments`, `plugins/common/segments.cuh`): `compress_group` / `decompress_group`
  launch each filter once per batch (runs of consecutive chunks with one pipeline; a segmented scan covers everything
  between its first and last segment, so never group non-consecutive chunks). Bytes identical (unit test
  "Batched filter launches write the per-chunk bytes"; 0 size changes over 288 benchmarks). Paired A/B (A/A noise
  within +-6%): overall -12% time; compress from device -18..-25%, decompress to device -15..-23% (Opel full half
  28 -> 34 GB/s), compress from host -7..-11%, decompress to host -2..-13%. Remaining host cost on the host paths:
  pinned staging copies + constant checks.
- **Host-path levers (Sept 29, paired A/B/A per step, `benchmark/ab/REPORT.md`):** (1) the vector API skips constant
  chunks of zero bits (its outputs are value-initialised): decompress_host -9..-22%. (2) Page-locked host inputs /
  outputs bypass the staging copies (direct DMA, detected per buffer with `cudaPointerGetAttributes`): **pinned vs
  pageable decompress -34..-44% (zstd_gpu 16.2, lz4_gpu 17.9, cascaded 28.2 GB/s - the only case where GPU beats cpu
  lz4/zstd into host memory), compress -25..-33%**; how callers get pinned memory is still an open API decision.
  (3) Constant check = one memcmp of the chunk against itself shifted by one element: -3%. (4) Overlapping a band's
  last deinterleave with the next read: +0.3%, reverted - reads are CPU-bound on OpenEXR decode, and the existing
  `deinterleave` already runs at memory speed (micro-benchmarked). **Nsight CPU-sample shares are core time, not
  critical path** (the constant check was 35% of compress samples and gave 3%): A/B before trusting them.
- **Device I/O** (`device_span`, `from_cuda` / `decompress_into` in Python): decompressing into device memory is ~40%
  faster than into host vectors; compressing from device memory only ~9% faster (the upload was never the cost).
- **Chunk iteration (Sept 30, `iter_*` benchmarks now apply an alternating 2.2 gamma shift, frozen `bin_iter0..2`).**
  The gpu iterator made one nvcomp call per 1 MB chunk; nvcomp zstd is latency bound there (`lz_compression_kernel`
  2.4 ms for 16 blocks *and* for 128), so float zstd_gpu Monza full took 7.8 s. `channel_iterator` now decodes 32 MB
  windows of gpu chunks (one cpu chunk) in one batched call, prefetches the next window and writes the previous one
  back on `std::async` threads. Full frames: gpu 3.3-11.7x, cpu 1.1-1.9x. Batching alone was 3-8x on gpu, the async
  prefetch/writeback another 1.1-1.4x (gpu) and the whole cpu gain; cpu windows of 2 chunks were -8..-16% (fresh
  buffers), hence one. Letting single-batch calls take an idle lane (so prefetch and writeback overlap on the gpu)
  was within noise - reverted. Remaining gap: a `for (channel) for (chunk)` loop is still ~2.7x a batch round trip
  on many small channels, because each channel's last writeback cannot overlap the next channel's read.
- **planepack makes nvcomp lz4 literal-bound (Dec 2026, research4/speed).** Noisy data (cryo tomograms, SHADOWS) no
  longer has bitshuffle's all-zero plane runs, and `lz4CompressBatchKernel` is ~3x slower per byte on literals; small
  images have too few blocks to hide it. lz4_gpu now uses 16 KB blocks (mosaics compress -23%, decode -25%, bytes
  +0.14%) and a compress batch of 4096 blocks, at most 128 MB (`batch_bytes(block_size)`: lz4 scratch is per block,
  so 32 KB blocks keep 128 MB batches; a fixed 64 MB cost Blue float +24% at 32 KB). Rejected: zstd_gpu 16 KB (-30%
  compress but +0.3..0.9% bytes), lz4 `data_type=char` (+-1% bytes for +9% time). Small half zstd_gpu compressions are
  bimodal per process (1.6 vs 2.3 ms, host/driver side, cause unknown) - use several processes before trusting them.
- **google-benchmark `real_time` is already per iteration** - never divide by `Iterations(3)` again.
- Tests: the corpus round-trip gate (`COMPRESSED_BENCH_IMAGES`) must stay bit-exact; always also run the Python
  suite - it is the only place the library loads as a DLL (the exit hang only showed there).

## Deployment / build variants

- **Three PyPI projects from one tree**: `compressed-image` (cpu-only, all OSes),
  `compressed-image-cu12`, `compressed-image-cu13` (linux+windows). Same
  `compressed_image` import package. Selected by `COMPRESSED_IMAGE_GPU_VARIANT`
  (`cmake/setup_cuda.cmake`), rewritten into `pyproject.toml` + `SKBUILD_CMAKE_DEFINE`
  by `tools/wheel_variant.py`; `.github/workflows/cmake-wheels.yml` builds all three on
  every run (manual dispatch can pick a subset). PyPI's trusted publishers name that file: renaming it means
  updating all three projects on pypi.org.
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
  knobs: `COMPRESSED_BENCH_{BLOCK_SIZE,CHUNK_SIZE,CLEVEL}` (unset = per-codec defaults), `COMPRESSED_BENCH_ITERATIONS`
  (default 3; 1 with more repetitions on large images). The harness decodes each image/type once and shares it across
  benchmarks (setup was half the wall time on full frames). Scaling campaign: `benchmark/ab/scaling/run_scaling.py`
  (`--dry` = plan + estimate, ~40 min). Profiling:
  Nsight Systems 2026.1 (`nsys profile -t cuda,nvtx`, export sqlite) - nvidia-smi utilisation under-reports.
- Corpus beyond CG (Dec 2026): `tools/make_extra_corpus.py cryoet` (cryo-ET tilt / tomogram slices as float, movie
  frames u8, frame sums u16, membrane masks) and `raw` (camera RAW via rawpy: Bayer CFA u16, demosaiced sRGB u8 and
  linear u16), then `make_bench_corpus.py` mosaics. Benchmark only on an idle machine, one benchmark at a time.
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
- Round-trip unit tests: "GPU float pipelines preserve IEEE edge-case bit patterns" (default pipelines, every gpu
  codec) and "zigzag, signmag and bitshuffle round-trip every bit pattern" (incl. INT_MIN residuals, odd tails).

## Roadmap (priority order, ratio-per-effort)

1. **Route ID-like channels to the Cascaded codec** (zero new code — the
   `compression_options` variant already includes it). Cascaded
   (RLE+delta+bitpack) beats zstd on piecewise-constant uint32 (IDs, masks,
   coverage) and is much faster. Needs per-channel codec choice, e.g. by AOV
   name.
2. ~~bitshuffle filter~~ **DONE** (finding #11): now the last stage of every default pipeline.
3. **Cross-channel decorrelation** (preprocessing stage before per-channel
   split): measured +13-15% on RGB triples on top of the new defaults (finding #11) - now the biggest known
   lever. Simplest form: R-G, B-G in fmap space, chosen per channel; the grey-AOV case (R=G=B) alone is +200%.
   Needs channels of a group to be decoded together (the reference first).
4. ~~2D prediction~~ **DONE for every nvcomp codec** (finding #12 `med` + `hilbert`, finding #13 `planepack`). Open
   follow-ups: lz4 `data_type=char` with planepack (lab +3..13% more on u32/f32), smaller nvcomp blocks with planepack
   (speed), per-chunk choice between MED and avg(W,N) for noisy beauty (+0.6..1.4%).
5. **If static pipelines stop sufficing**: per-AOV-name pipeline/codec table
   first; then sampled micro-trial (filter + compress ONE 64 KB block through
   the 2 candidate pipelines, pick the winner for the chunk — <1% overhead,
   measures the real objective including LZ effects, unlike the removed
   statistical estimators).

## Conventions for future changes

- New filters follow the plugin pattern: `plugins/<name>/<name>_kernels.cu` exporting
  `run_<name>_forward/backward(const plugin::abi::filter_batch&)`, where every segment of the batch must be filtered
  exactly like a buffer of its own (`plugins/common/segments.cuh`, `launch.cuh`). An elementwise filter only needs a
  functor (`common/elementwise.cuh`), a delta to the left neighbour an operator (`common/neighbour_delta.cuh`).
  Register it in `cuda/plugins/filters.h` (the enum, `s_filters` and the alias), `plugins/CMakeLists.txt`
  (`compressed_add_cuda_plugin`) and `python/test/test_cuda.py`, and add it to the pipelines of the
  "Batched filter launches" test and to `test_filter_digests.cpp`.
- `.cu` files follow the same C++ guidelines as the rest (`C:\repos\claude-setup\guidelines\cpp.md`): `// ####`
  section separators, braces on every branch and loop, no one-line `if`, no C-style arrays (`cuda::std::array`
  for shared memory), `<cstdint>`.
- pip/format changes that alter what backward must do require versioning —
  `compressed_chunk` already stores the filter list, so *which* filters ran
  is covered; *how* a filter behaves (e.g. block-boundary resets) is not.
- Benchmark protocol: compare real compressed sizes per channel category
  (smooth AOVs / noisy beauty / IDs / natural), not entropy proxies; dedupe
  repeated chunks before aggregating; one variable at a time.