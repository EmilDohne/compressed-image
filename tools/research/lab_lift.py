"""Track 4 lab: lifting wavelets / HTJ2K vs the default zstd_gpu pipeline (proxy + real nvcomp tails).

numpy replicas of the gpu filters (plugins/*_kernels.cu), modular 5/3 + S-transform lifting, real nvcomp tails
through the nvidia-nvcomp python package (64 KiB blocks, as the library). Run in a venv with numpy, zstandard,
imagecodecs, openexr>=3.4, nvidia-nvcomp-cu13 and the staged compressed_image package on sys.path.

    python lab_lift.py selfcheck
    python lab_lift.py load            # real library zstd_gpu bytes + arrays, cached
    python lab_lift.py ceiling         # EXR HTJ2K / ZIP / PIZ / ZSTD, imagecodecs htj2k / jpeg2k / jpegls
    python lab_lift.py lab             # replica calibration, Mallat, fair lifting, tails, Golomb-Rice
    python lab_lift.py speed           # zstd vs ANS vs Bitcomp GB/s on the default's filtered bytes
    python lab_lift.py pyramid         # S-transform progressive vs stored box mips, fmap-LL error
"""
import json
import os
import sys
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np

REPO = os.environ.get("LAB_REPO", r"C:/repos/compressed-image")
IMAGES = os.path.join(REPO, "benchmark", "images_small")
FILES = ["Blue_Lagoon_1024x576", "MonzaSP1_DawnShot_V1_v002_ED_1024x512", "Opel_Mokka_Car_Basis_v01.0000_1024x640"]
CACHE = os.environ.get("LAB_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cache"))
VIEWS = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "f16": np.float16, "f32": np.float32}
UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32}
BLOCK = 65536


def category(image, name):
    if "Cryptomatte" in name:
        return "ids"
    if name == "A":
        return "alpha"
    if image.startswith("Blue"):
        return "natural"
    if name.split(".")[0] in ("Glare", "VRayAO", "VRayBumpNormals"):
        return "smooth"
    return "beauty"


# ##########################################################################
# Filter replicas (bit-exact to plugins/*_kernels.cu on unsigned views)
# ##########################################################################

def fmap(u):
    bits = u.dtype.itemsize * 8
    sign = u.dtype.type(1 << (bits - 1))
    return np.where(u & sign, ~u, u | sign).astype(u.dtype)


def med(u, strip=128):
    """MED residual, 128-col strips whose first column predicts from N, row 0 from W (strip-first row 0: 0)."""
    h, w = u.shape
    W = np.zeros_like(u)
    W[:, 1:] = u[:, :-1]
    N = np.zeros_like(u)
    N[1:] = u[:-1]
    NW = np.zeros_like(u)
    NW[1:, 1:] = u[:-1, :-1]
    lo = np.minimum(W, N)
    hi = np.maximum(W, N)
    pred = np.where(NW >= hi, lo, np.where(NW <= lo, hi, (W + N - NW).astype(u.dtype)))
    first = (np.arange(w) % strip == 0)[None, :]
    pred = np.where(first, N, pred)
    pred[0] = W[0]
    pred[0, first[0]] = 0
    return (u - pred).astype(u.dtype)


def zigzag(v):
    bits = v.dtype.itemsize * 8
    t = v.dtype.type
    return ((v << t(1)) ^ (t(0) - (v >> t(bits - 1)))).astype(v.dtype)


def signmag(v):
    bits = v.dtype.itemsize * 8
    t = v.dtype.type
    neg = v >> t(bits - 1)
    mag = np.where(neg == 1, t(0) - v, v).astype(v.dtype)
    return ((mag << t(1)) | neg).astype(v.dtype)


def fold(v, kind):
    """Per-type sign fold of the default pipeline: zigzag on 8-bit and native half, signmag otherwise."""
    return zigzag(v) if kind in ("u8", "f16") else signmag(v)


def _d2xy(n, d):
    x = np.zeros_like(d)
    y = np.zeros_like(d)
    s = 1
    while s < n:
        rx = 1 & (d // 2)
        ry = 1 & (d ^ rx)
        flip = (ry == 0) & (rx == 1)
        x = np.where(flip, s - 1 - x, x)
        y = np.where(flip, s - 1 - y, y)
        swap = ry == 0
        x, y = np.where(swap, y, x), np.where(swap, x, y)
        x = x + s * rx
        y = y + s * ry
        d = d // 4
        s *= 2
    return x, y


@lru_cache(maxsize=None)
def hilbert_index(h, w, tile=64):
    """Gather index: out[k] = in[idx[k]] (hilbert_position in hilbert_kernels.cu)."""
    n = h * w
    idx = np.arange(n, dtype=np.int64)
    if w < tile:
        return idx
    bands = h // tile
    tx = w // tile
    hx, hy = _d2xy(tile, np.arange(tile * tile, dtype=np.int64))
    rest_w = w % tile
    for b in range(bands):
        r0 = b * tile
        k0 = r0 * w
        parts = [((r0 + hy) * w + t * tile + hx) for t in range(tx)]
        if rest_w:
            rr = np.arange(tile * rest_w)
            parts.append((r0 + rr // rest_w) * w + tx * tile + rr % rest_w)
        idx[k0:k0 + tile * w] = np.concatenate(parts)
    return idx


def hilbert(u):
    h, w = u.shape
    if h < 64:
        return u.ravel()
    return u.ravel()[hilbert_index(h, w)]


def bitshuffle(v):
    """Chunk-wide bit planes, LSB plane first, 32-element groups packed little-endian; tail copied."""
    v = v.ravel()
    bits = v.dtype.itemsize * 8
    g = v.size // 32
    body = v[:g * 32].reshape(g, 32)
    planes = [np.packbits(((body >> v.dtype.type(k)) & 1).astype(np.uint8), axis=1, bitorder="little").ravel()
              for k in range(bits)]
    return np.concatenate(planes + [v[g * 32:].view(np.uint8)])


def byteshuffle(v):
    v = v.ravel()
    return np.ascontiguousarray(v.view(np.uint8).reshape(-1, v.dtype.itemsize).T).ravel()


def default_bytes(u, kind):
    """The zstd_gpu default pipeline on one chunk (2D unsigned view, fmap already applied for floats)."""
    return bitshuffle(hilbert(fold(med(u), kind)))


# ##########################################################################
# Lifting (modular at type width: exactly reversible, no widening)
# ##########################################################################

def _signed(x, bits):
    x = x.astype(np.int64)
    return np.where(x >= (1 << (bits - 1)), x - (1 << bits), x)


def lift53_1d(x, bits, axis, signed=False):
    """Reversible 5/3 along axis, symmetric extension, low = ceil(n/2), high = floor(n/2). int64 in, int64 out.
    signed: the input is a detail band (two's complement residuals), predict from its signed values."""
    x = np.moveaxis(x, axis, 0)
    if signed:
        x = _signed(x, bits)
    if x.shape[0] < 2:
        return np.moveaxis(x, 0, axis), np.moveaxis(x[:0], 0, axis)
    m = (1 << bits) - 1
    ev, od = x[0::2], x[1::2]
    ne, no = ev.shape[0], od.shape[0]
    ev_next = np.concatenate([ev[1:], ev[-1:]])[:no]
    d = (od - ((ev[:no] + ev_next) >> 1)) & m
    ds = _signed(d, bits)
    dprev = np.concatenate([ds[:1], ds])[:ne]
    dcur = np.concatenate([ds, ds[-1:]])[:ne]
    s = (ev + ((dprev + dcur + 2) >> 2)) & m
    return np.moveaxis(s, 0, axis), np.moveaxis(d, 0, axis)


def unlift53_1d(s, d, bits, axis, signed=False):
    s = np.moveaxis(s, axis, 0)
    d = np.moveaxis(d, axis, 0)
    if d.shape[0] == 0:
        return np.moveaxis(s, 0, axis)
    m = (1 << bits) - 1
    ne, no = s.shape[0], d.shape[0]
    ds = _signed(d, bits)
    dprev = np.concatenate([ds[:1], ds])[:ne]
    dcur = np.concatenate([ds, ds[-1:]])[:ne]
    ev = (s - ((dprev + dcur + 2) >> 2)) & m
    if signed:
        ev = _signed(ev, bits)
    ev_next = np.concatenate([ev[1:], ev[-1:]])[:no]
    od = (d + ((ev[:no] + ev_next) >> 1)) & m
    out = np.empty((ne + no,) + s.shape[1:], np.int64)
    out[0::2] = ev & m
    out[1::2] = od
    return np.moveaxis(out, 0, axis)


def liftS_1d(x, bits, axis, signed=False):
    """Reversible S-transform (integer Haar): d = odd - even, s = even + floor(d/2). Odd tail stays in s."""
    x = np.moveaxis(x, axis, 0)
    if signed:
        x = _signed(x, bits)
    n = x.shape[0]
    m = (1 << bits) - 1
    ev, od = x[0::2], x[1::2]
    k = od.shape[0]
    d = (od - ev[:k]) & m
    s = ev & m
    s[:k] = (ev[:k] + (_signed(d, bits) >> 1)) & m
    return np.moveaxis(s, 0, axis), np.moveaxis(d, 0, axis)


def unliftS_1d(s, d, bits, axis, signed=False):
    s = np.moveaxis(s, axis, 0)
    d = np.moveaxis(d, axis, 0)
    m = (1 << bits) - 1
    k = d.shape[0]
    ev = s.copy()
    ev[:k] = (s[:k] - (_signed(d, bits) >> 1)) & m
    od = (d + ev[:k]) & m
    out = np.empty((s.shape[0] + k,) + s.shape[1:], np.int64)
    out[0::2] = ev
    out[1::2] = od
    return np.moveaxis(out, 0, axis)


def dwt2(u, levels, kind="53"):
    """Returns (LL, [(HL, LH, HH) coarse -> fine]) as arrays of u.dtype."""
    bits = u.dtype.itemsize * 8
    f = lift53_1d if kind == "53" else liftS_1d
    ll = u.astype(np.int64)
    details = []
    for _ in range(levels):
        L, H = f(ll, bits, 1)
        LL, LH = f(L, bits, 0)
        HL, HH = f(H, bits, 0, signed=True)
        details.append((HL.astype(u.dtype), LH.astype(u.dtype), HH.astype(u.dtype)))
        ll = LL
    return ll.astype(u.dtype), details[::-1]


def idwt2(ll, details, kind="53"):
    bits = ll.dtype.itemsize * 8
    f = unlift53_1d if kind == "53" else unliftS_1d
    x = ll.astype(np.int64)
    for HL, LH, HH in details:
        L = f(x, LH.astype(np.int64), bits, 0)
        H = f(HL.astype(np.int64), HH.astype(np.int64), bits, 0, signed=True)
        x = f(L, H, bits, 1)
    return x.astype(ll.dtype)


def mallat(u, levels):
    """In-place (Mallat) layout of the 5/3 subbands in the chunk's own 2D array."""
    ll, det = dwt2(u, levels)
    out = ll
    for HL, LH, HH in det:
        top = np.concatenate([out, HL], axis=1)
        bot = np.concatenate([LH, HH], axis=1)
        out = np.concatenate([top, bot], axis=0)
    return out


def lift_levels(rows):
    return int(max(0, min(3, np.floor(np.log2(max(rows, 1) / 8)))))


def lifted_groups(u, kind, levels, wkind="53"):
    """Subband-major: [MED(LL) folded] then per level [HL|LH|HH] folded, coarse to fine; one array per group."""
    ll, det = dwt2(u, levels, wkind)
    groups = [fold(med(ll), kind).ravel()]
    for HL, LH, HH in det:
        groups.append(fold(np.concatenate([HL.ravel(), LH.ravel(), HH.ravel()]), kind))
    return groups


# ##########################################################################
# Tails
# ##########################################################################

_codecs = {}


def nv(alg, **kw):
    key = (alg, tuple(sorted(kw.items())))
    if key not in _codecs:
        from nvidia import nvcomp
        _codecs[key] = nvcomp.Codec(algorithm=alg, uncomp_chunk_size=BLOCK, **kw)
    return _codecs[key]


def nv_size(data, alg, **kw):
    from nvidia import nvcomp
    data = np.ascontiguousarray(data).view(np.uint8).ravel()
    if data.size == 0:
        return 0
    return nv(alg, **kw).encode(nvcomp.as_array(data)).buffer_size


TAILS = {
    "zstd": lambda b: nv_size(b, "Zstd"),
    "ans": lambda b: nv_size(b, "ANS"),
    "bitcomp0": lambda b: nv_size(b, "Bitcomp", algorithm_type=0),
    "bitcomp1": lambda b: nv_size(b, "Bitcomp", algorithm_type=1),
}


def cpu_zstd(b, level=3):
    import zstandard
    c = zstandard.ZstdCompressor(level=level)
    b = np.ascontiguousarray(b).view(np.uint8).ravel().tobytes()
    return sum(len(c.compress(b[i:i + BLOCK])) for i in range(0, len(b), BLOCK))


def rice_bits(v, block=64):
    """Block-adaptive Golomb-Rice cost (best k per 64 folded residuals + 4-bit k): an order-0 adaptive-coder bound."""
    v = v.ravel().astype(np.int64)
    pad = (-v.size) % block
    v = np.concatenate([v, np.zeros(pad, np.int64)]).reshape(-1, block)
    best = None
    for k in range(0, 17):
        c = ((v >> k) + 1 + k).sum(axis=1)
        best = c if best is None else np.minimum(best, c)
    return int(best.sum() + 4 * v.shape[0])


# ##########################################################################
# Data: real library bytes + arrays
# ##########################################################################

def _import_ci():
    sys.path.insert(0, os.path.join(REPO, "bin-int", "compressed-image", "x64-release", "python"))
    import compressed_image as ci
    return ci


def load():
    ci = _import_ci()
    os.makedirs(CACHE, exist_ok=True)
    meta = []
    for f in FILES:
        for view, dt in VIEWS.items():
            im = ci.Image.read(dt, os.path.join(IMAGES, f + ".exr"), codec=ci.Codec.zstd_gpu)
            names = im.get_channel_names()
            arrays = {}
            for i, name in enumerate(names):
                c = im[i]
                arrays[f"c{i}"] = c.get_decompressed()
                meta.append(dict(image=f, view=view, ch=i, name=name, cat=category(f, name),
                                 real=c.compressed_bytes(), raw=c.uncompressed_bytes(),
                                 chunks=[c.chunk_elems(k) for k in range(c.num_chunks())]))
            np.savez(os.path.join(CACHE, f"{f}_{view}.npz"), **arrays)
            print(f, view, len(names), sum(m["real"] for m in meta if m["image"] == f and m["view"] == view))
    json.dump(meta, open(os.path.join(CACHE, "meta.json"), "w"), indent=1)


def channels(view=None):
    meta = json.load(open(os.path.join(CACHE, "meta.json")))
    current = None
    for m in meta:
        if view and m["view"] != view:
            continue
        key = (m["image"], m["view"])
        if key != current:
            current = key
            npz = np.load(os.path.join(CACHE, f"{m['image']}_{m['view']}.npz"))
        a = npz[f"c{m['ch']}"]
        yield m, a.view(UINT[a.dtype.itemsize])


def chunks_of(m, u):
    """Library chunks: consecutive row ranges of the 2D unsigned view (fmap applied for floats)."""
    if m["view"] in ("f16", "f32"):
        u = fmap(u)
    w = u.shape[1]
    r = 0
    for elems in m["chunks"]:
        rows = elems // w
        c = u[r:r + rows]
        r += rows
        yield c, bool(np.all(c == c.flat[0]))


# ##########################################################################
# Experiments
# ##########################################################################

def table(rows, keys, base="default_zstd"):
    """rows: list of (view, cat, {variant: bytes}). Prints per view x category % bytes saved vs base (+ = smaller)."""
    agg = defaultdict(lambda: defaultdict(int))
    for view, cat, d in rows:
        for k, v in d.items():
            agg[(view, cat)][k] += v
            agg[(view, "ALL")][k] += v
    out = {}
    for (view, cat), d in sorted(agg.items()):
        line = {k: (d[base] / d[k] - 1) * 100 if d.get(k) else None for k in keys}
        out[f"{view}/{cat}"] = dict(bytes=dict(d), pct=line)
        print(f"{view:4s} {cat:8s} base={d[base]:>11,d} " +
              " ".join(f"{k}={line[k]:+6.1f}%" if line[k] is not None else f"{k}=   n/a" for k in keys))
    return out


def lab(views=("u8", "u16", "u32", "f16", "f32")):
    results = []
    for view in views:
        for m, u in channels(view):
            d = defaultdict(int)
            d["real"] = m["real"]
            for c, const in chunks_of(m, u):
                if const:
                    continue  # library stores constant chunks as one value
                kind = view
                b = default_bytes(c, kind)
                d["default_zstd"] += TAILS["zstd"](b)
                d["default_cpuzstd3"] += cpu_zstd(b)
                d["default_ans"] += TAILS["ans"](b)
                d["default_bitcomp0"] += TAILS["bitcomp0"](b)
                d["default_bitcomp1"] += TAILS["bitcomp1"](b)
                d["default_shuf_ans"] += TAILS["ans"](byteshuffle(hilbert(fold(med(c), kind))))
                d["raw_bitcomp0"] += TAILS["bitcomp0"](c)
                L = lift_levels(c.shape[0])
                d["mallat_zstd"] += TAILS["zstd"](bitshuffle(fold(mallat(c, L), kind)))
                for lv in (1, 2, 3):
                    g = lifted_groups(c, kind, min(lv, L))
                    d[f"lift{lv}_zstd"] += TAILS["zstd"](np.concatenate([bitshuffle(x) for x in g]))
                    d[f"lift{lv}_ans"] += TAILS["ans"](np.concatenate([byteshuffle(x) for x in g]))
                    if lv == 3:
                        d["lift3_bsans"] += TAILS["ans"](np.concatenate([bitshuffle(x) for x in g]))
                if view in ("u16", "f16"):
                    d["rice_med"] += rice_bits(fold(med(c), kind)) // 8
            results.append((view, m["cat"], dict(d)))
        print("done", view, flush=True)
    keys = ["real", "default_cpuzstd3", "default_ans", "default_shuf_ans", "default_bitcomp0", "default_bitcomp1",
            "raw_bitcomp0", "mallat_zstd", "lift1_zstd", "lift2_zstd", "lift3_zstd", "lift1_ans", "lift2_ans",
            "lift3_ans", "lift3_bsans", "rice_med"]
    out = table(results, keys)
    json.dump(dict(rows=results, table=out), open(os.path.join(CACHE, "lab.json"), "w"), indent=1)


def speed(view="f16", reps=7):
    """Back-to-back GPU encode/decode throughput of the default's filtered bytes, one big device buffer."""
    from nvidia import nvcomp
    import ctypes
    cudart = ctypes.CDLL(os.path.join(REPO, "benchmark", "ab", "bin_current", "cudart64_13.dll"))
    sync = cudart.cudaDeviceSynchronize  # primary context, shared with nvcomp's static runtime
    buf = []
    for m, u in channels(view):
        for c, const in chunks_of(m, u):
            if not const:
                buf.append(default_bytes(c, view))
    data = np.concatenate(buf)
    dev = nvcomp.as_array(data).cuda()
    print(f"{view}: {data.size / 1e6:.0f} MB of filtered default bytes")
    res = {}
    for name, alg, kw in [("zstd", "Zstd", {}), ("ans", "ANS", {}), ("bitcomp0", "Bitcomp", {"algorithm_type": 0}),
                          ("bitcomp1", "Bitcomp", {"algorithm_type": 1}), ("lz4", "LZ4", {})]:
        codec = nv(alg, **kw)
        enc = codec.encode(dev)
        back = np.asarray(codec.decode(enc).cpu()).view(np.uint8).ravel()
        assert np.array_equal(back, data), name
        te, td = [], []
        for _ in range(reps):
            t = time.perf_counter()
            sync()
            t = time.perf_counter()
            enc = codec.encode(dev)
            sync()
            te.append(time.perf_counter() - t)
            t = time.perf_counter()
            dec = codec.decode(enc)
            sync()
            td.append(time.perf_counter() - t)
        size = enc.buffer_size
        res[name] = dict(bytes=size, enc_gbs=[data.size / x / 1e9 for x in te], dec_gbs=[data.size / x / 1e9 for x in td])
        print(f"{name:9s} bytes={size:>11,d} ({size / res['zstd']['bytes'] * 100 - 100:+.1f}% vs zstd) "
              f"enc med {np.median(res[name]['enc_gbs']):6.2f} GB/s [{min(res[name]['enc_gbs']):.2f}-{max(res[name]['enc_gbs']):.2f}]  "
              f"dec med {np.median(res[name]['dec_gbs']):6.2f} GB/s [{min(res[name]['dec_gbs']):.2f}-{max(res[name]['dec_gbs']):.2f}]")
    json.dump(res, open(os.path.join(CACHE, f"speed_{view}.json"), "w"), indent=1)


# ##########################################################################
# Ceiling: EXR HTJ2K / ZIP / PIZ / ZSTD and imagecodecs J2K / HTJ2K / JPEG-LS (single channel, no RCT)
# ##########################################################################

def ceiling():
    import OpenEXR
    import imagecodecs
    tmp = os.path.join(CACHE, "_ceil.exr")
    exr = {"htj2k256": OpenEXR.HTJ2K256_COMPRESSION, "htj2k32": OpenEXR.HTJ2K32_COMPRESSION,
           "zip": OpenEXR.ZIP_COMPRESSION, "piz": OpenEXR.PIZ_COMPRESSION, "exrzstd": OpenEXR.ZSTD_COMPRESSION}
    results, bad = [], []
    for m, u in channels():
        view = m["view"]
        d = {"default_zstd": m["real"]}
        if view in ("f16", "f32", "u32"):
            arr = u.view({"f16": np.float16, "f32": np.float32, "u32": np.uint32}[view])
            for k, comp in exr.items():
                OpenEXR.File({"compression": comp, "type": OpenEXR.scanlineimage}, {"Z": arr}).write(tmp)
                back = OpenEXR.File(tmp).channels()["Z"].pixels
                if not np.array_equal(back.view(u.dtype), u):
                    bad.append((m["image"], view, m["name"], k))
                d[k] = os.path.getsize(tmp)
        if view in ("u8", "u16"):
            for k, enc, dec in [("ic_htj2k", lambda a: imagecodecs.htj2k_encode(a, reversible=True), imagecodecs.htj2k_decode),
                                ("ic_jpeg2k", lambda a: imagecodecs.jpeg2k_encode(a, level=0, reversible=True), imagecodecs.jpeg2k_decode),
                                ("ic_jpegls", lambda a: imagecodecs.jpegls_encode(a, level=0), imagecodecs.jpegls_decode)]:
                e = enc(np.ascontiguousarray(u))
                if not np.array_equal(dec(e), u):
                    bad.append((m["image"], view, m["name"], k))
                d[k] = len(e)
        results.append((view, m["cat"], d))
    print("lossless failures:", bad)
    keys = ["htj2k256", "htj2k32", "zip", "piz", "exrzstd", "ic_htj2k", "ic_jpeg2k", "ic_jpegls"]
    out = table(results, keys)
    json.dump(dict(rows=results, table=out, bad=bad), open(os.path.join(CACHE, "ceiling.json"), "w"), indent=1)


# ##########################################################################
# Pyramid (track 3): S-transform progressive chunk vs stored box mips; fmap-domain LL error for floats
# ##########################################################################

def box_mip(u):
    h, w = (u.shape[0] // 2) * 2, (u.shape[1] // 2) * 2
    x = u[:h, :w].astype(np.int64)
    return ((x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2]) >> 2).astype(u.dtype)


def default_image_zstd(u, kind, chunk_bytes=1 << 20):
    """Default pipeline + zstd over library-like 1 MiB row chunks of a whole 2D array (mips use this too)."""
    rows = max(1, chunk_bytes // (u.shape[1] * u.dtype.itemsize))
    total = 0
    for r in range(0, u.shape[0], rows):
        c = u[r:r + rows]
        if not np.all(c == c.flat[0]):
            total += TAILS["zstd"](default_bytes(c, kind))
    return total


def pyramid():
    rows = []
    for view in ("u8", "u16", "u32"):
        for m, u in channels(view):
            d = defaultdict(int)
            base = default_image_zstd(u, view)
            d["default"] = base
            # stored 2x box mip chain down to <= 64 px on the long side, each level the default pipeline
            x = u
            while max(x.shape) > 64 and min(x.shape) >= 2:
                x = box_mip(x)
                d["mips"] += default_image_zstd(x, view)
            # S-transform progressive chunk: per library chunk, 3 levels, MED on LL, per-level bitshuffle, zstd
            for c, const in chunks_of(m, u):
                if const:
                    continue
                g = lifted_groups(c, view, lift_levels(c.shape[0]), "S")
                d["s_prog"] += TAILS["zstd"](np.concatenate([bitshuffle(x) for x in g]))
            rows.append((view, m["cat"], dict(d)))
        print("done", view, flush=True)
    agg = defaultdict(lambda: defaultdict(int))
    for view, cat, d in rows:
        for k, v in d.items():
            agg[view][k] += v
            agg[(view, cat)][k] += v
    out = {}
    for key, d in agg.items():
        out[str(key)] = dict(s_prog_cost=(d["s_prog"] / d["default"] - 1) * 100, mip_cost=d["mips"] / d["default"] * 100)
        print(key, f"S-progressive +{out[str(key)]['s_prog_cost']:.1f}%  stored mips +{out[str(key)]['mip_cost']:.1f}%")
    # float semantics: LL of fmap'd bits (S-transform = floor averages) vs a float 2x2 box mean
    ferr = {}
    for view in ("f16", "f32"):
        tot = hi = tot_hc = hi_hc = 0
        for m, u in channels(view):
            fdt = np.float16 if view == "f16" else np.float32
            f = u.view(fdt).astype(np.float64)
            ll, _ = dwt2(fmap(u), 1, "S")
            llf = ifmap(ll).view(fdt).astype(np.float64)
            h, w = (u.shape[0] // 2) * 2, (u.shape[1] // 2) * 2
            q = f[:h, :w]
            blocks = np.stack([q[0::2, 0::2], q[1::2, 0::2], q[0::2, 1::2], q[1::2, 1::2]])
            box = blocks.mean(axis=0)
            llf = llf[:h // 2, :w // 2]
            ok = np.isfinite(box) & np.isfinite(llf) & (np.abs(box) > 1e-6)
            rel = np.abs(llf - box) / np.maximum(np.abs(box), 1e-30)
            amin, amax = np.abs(blocks).min(axis=0), np.abs(blocks).max(axis=0)
            hc = ok & ((amax > 2 * amin) | (np.sign(blocks).min(axis=0) != np.sign(blocks).max(axis=0)))
            tot += ok.sum()
            hi += (ok & (rel > 0.01)).sum()
            tot_hc += hc.sum()
            hi_hc += (hc & (rel > 0.01)).sum()
        ferr[view] = dict(all_pct=hi / tot * 100, high_contrast_pct=hi_hc / max(tot_hc, 1) * 100,
                          high_contrast_share=tot_hc / tot * 100)
        print(view, ferr[view])
    json.dump(dict(rows=rows, summary=out, float_ll=ferr), open(os.path.join(CACHE, "pyramid.json"), "w"), indent=1)


def ifmap(u):
    bits = u.dtype.itemsize * 8
    sign = u.dtype.type(1 << (bits - 1))
    return np.where(u & sign, u & ~sign, ~u).astype(u.dtype)


# ##########################################################################
# Self-check: every lifting variant round-trips full-range data with odd sizes bit-exactly
# ##########################################################################

def selfcheck():
    rng = np.random.default_rng(1)
    for dt in (np.uint8, np.uint16, np.uint32):
        info = np.iinfo(dt)
        for h, w in ((1, 1), (1, 7), (7, 1), (2, 3), (5, 9), (33, 17), (64, 130), (70, 65)):
            for fill in ("rand", "max", "min", "alt"):
                if fill == "rand":
                    u = rng.integers(0, int(info.max) + 1, size=(h, w), dtype=np.uint64).astype(dt)
                elif fill == "max":
                    u = np.full((h, w), info.max, dt)
                elif fill == "min":
                    u = np.zeros((h, w), dt)
                else:
                    u = np.where((np.indices((h, w)).sum(0) % 2) == 0, info.max, 0).astype(dt)
                for kind in ("53", "S"):
                    for lv in range(0, 4):
                        ll, det = dwt2(u, lv, kind)
                        back = idwt2(ll, det, kind)
                        assert back.dtype == u.dtype and np.array_equal(back, u), (dt, h, w, fill, kind, lv)
                        n = ll.size + sum(a.size + b.size + c.size for a, b, c in det)
                        assert n == u.size, (dt, h, w, kind, lv, n)
    f = rng.integers(0, 1 << 32, size=4096, dtype=np.uint64).astype(np.uint32)
    assert np.array_equal(ifmap(fmap(f)), f)
    # replica sanity: bitshuffle keeps length, hilbert is a permutation
    v = rng.integers(0, 1 << 16, size=(128, 200), dtype=np.uint64).astype(np.uint16)
    assert bitshuffle(v).size == v.nbytes
    assert np.array_equal(np.sort(hilbert(v)), np.sort(v.ravel()))
    assert np.array_equal(np.sort(hilbert_index(128, 200)), np.arange(128 * 200))
    print("selfcheck ok")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    args = sys.argv[2:]
    {"selfcheck": selfcheck, "load": load, "ceiling": ceiling, "lab": lambda: lab(tuple(args) or None or
     ("u8", "u16", "u32", "f16", "f32")), "speed": lambda: speed(*(args or ["f16"])), "pyramid": pyramid}[cmd]()
