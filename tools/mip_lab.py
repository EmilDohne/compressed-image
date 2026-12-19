"""Mip-pyramid lab (research/mip-pyramid): numpy oracle for reduce2x, the per-channel reduction classifier, and a
stored-size experiment with the real codecs.

    python tools/mip_lab.py selftest                   # geometry (P12), region-vs-full consistency (P2 algorithm)
    python tools/mip_lab.py classify FILE...           # P11
    python tools/mip_lab.py sizes OUT.jsonl FILE...    # P3 / P9 (needs compressed_image importable)
    python tools/mip_lab.py oracle OUTDIR              # bit patterns for the C++ determinism test

Spec (one 2x2 step, clamp-to-edge so odd edges reuse the last row / column):
    float box   s = (a*.25f + b*.25f) + (c*.25f + d*.25f) in float32, no FMA; NaN -> 0x7FC00000
    half box    the float formula on the widened values, back to half round-to-nearest-even; NaN -> 0x7E00
    uint box    (a + b + c + d + 2) >> 2 in a wider integer
    nearest     a (top-left)
Level k = k successive steps; size ceil(w / 2^k) x ceil(h / 2^k) (OpenEXR ROUND_UP).
"""

from __future__ import annotations

import json
import re
import sys
import time

import numpy as np

_CANON_NAN = {np.dtype(np.float32): np.uint32(0x7FC00000), np.dtype(np.float16): np.uint16(0x7E00)}
_ID_NAMES = {"id", "objectid", "materialid", "particleid", "instanceid"}
_DEPTH_NAMES = {"z", "zback"}  # whole channel name (OpenEXR reserved)
_DEPTH_LAYERS = {"z", "depth", "zdepth"}  # layer name: depth.Z, depth.R; never the X/Y/Z suffix of a vector AOV


# ####################################################################################################################
# reduce
# ####################################################################################################################

def reduce2x(x: np.ndarray, method: str) -> np.ndarray:
    """One 2x2 step of a (h, w) array."""
    h, w = x.shape
    x = np.pad(x, ((0, h & 1), (0, w & 1)), mode="edge")
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    if method == "nearest":
        return np.ascontiguousarray(a)
    if x.dtype.kind == "u":
        wide = np.uint64
        return ((a.astype(wide) + b + c + d + 2) >> 2).astype(x.dtype)
    q = np.float32(0.25)
    a, b, c, d = (v.astype(np.float32) for v in (a, b, c, d))
    with np.errstate(all="ignore"):
        s = (a * q + b * q) + (c * q + d * q)
    s = s.astype(x.dtype)
    bits = s.view(np.uint32 if x.dtype == np.float32 else np.uint16)
    bits[np.isnan(s)] = _CANON_NAN[x.dtype]
    return s


def level_size(n: int, k: int) -> int:
    return -(-n // (1 << k))


def num_levels(w: int, h: int, stop: int = 256) -> int:
    """Smallest k with max(w_k, h_k) <= stop."""
    k = 0
    while max(level_size(w, k), level_size(h, k)) > stop:
        k += 1
    return k


def stored_shifts(w: int, h: int, mode: str) -> list[int]:
    kmax = num_levels(w, h)
    if mode == "full":
        return list(range(1, kmax + 1))
    return list(range(2, kmax + 1, 2))  # coarsest stored level <= 512 when kmax is odd


def pyramid(x: np.ndarray, method: str, kmax: int) -> list[np.ndarray]:
    """[level 0, level 1, ..., level kmax], each from the previous one."""
    out = [x]
    for _ in range(kmax):
        out.append(reduce2x(out[-1], method))
    return out


def scaled_read(levels: dict[int, np.ndarray], base_wh, rx, ry, rw, rh, shift, method):
    """What the library serves: region (base pixels) at 2^shift from the finest stored level <= shift."""
    w, h = base_wh
    j = max(k for k in levels if k <= shift)
    ox0, oy0 = rx >> shift, ry >> shift
    ox1 = min(level_size(rx + rw, shift), level_size(w, shift))
    oy1 = min(level_size(ry + rh, shift), level_size(h, shift))
    d = shift - j
    jx0, jy0 = ox0 << d, oy0 << d
    jx1 = min(ox1 << d, level_size(w, j))
    jy1 = min(oy1 << d, level_size(h, j))
    buf = levels[j][jy0:jy1, jx0:jx1]
    for _ in range(d):
        buf = reduce2x(buf, method)
    return buf, (ox0, oy0, ox1, oy1)


# ####################################################################################################################
# classify
# ####################################################################################################################

def classify(names: list[str], attribs: dict[str, str], uint_channels: set[str] = frozenset()) -> dict[str, str]:
    """reduction per channel: metadata, then standard names, then everything else box."""
    crypto = [v for k, v in attribs.items() if re.fullmatch(r"cryptomatte/[^/]+/name", k)]
    id_re = re.compile(r"(%s)[01]?" % "|".join(_ID_NAMES))
    out = {}
    for n in names:
        parts = n.lower().split(".")
        if any(re.fullmatch(re.escape(c) + r"\d\d\..*", n) for c in crypto):
            out[n] = "nearest"  # cryptomatte ID / coverage ranks: one shared top-left pixel
        elif any(n.startswith(c + ".") for c in crypto):
            out[n] = "box"  # cryptomatte preview colours
        elif n in uint_channels or any(id_re.fullmatch(p) for p in parts) or n.lower() in _DEPTH_NAMES \
                or any(p in _DEPTH_LAYERS for p in parts[:-1]):
            out[n] = "nearest"
        else:
            out[n] = "box"
    return out


def classify_file(path: str) -> dict[str, str]:
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(path)
    spec = inp.spec()
    inp.close()
    names = list(spec.channelnames)
    attribs = {a.name: str(a.value) for a in spec.extra_attribs}
    uints = {n for k, n in enumerate(names) if str(spec.channelformat(k)) == "uint"}
    return classify(names, attribs, uints)


def category(path: str, name: str, method: str) -> str:
    if "Blue_Lagoon" in path:
        return "natural"
    if method == "nearest":
        return "ids"
    if name == "A" or name.split(".")[0] in ("VRayAO", "VRayBumpNormals", "VRayCryptomatte"):
        return "smooth"
    return "beauty"


# ####################################################################################################################
# commands
# ####################################################################################################################

def selftest() -> None:
    rng = np.random.default_rng(1)
    # P12: ceil sizes == OpenEXR ROUND_UP levelSize, every base pixel in exactly one level pixel
    def exr_round_up(n, k):
        b = 1 << k
        s = n // b
        if s * b < n:
            s += 1
        return max(s, 1)
    for n in list(range(1, 71)) + [11608, 6997, 15, 17]:
        for k in range(0, 15):
            assert level_size(n, k) == exr_round_up(n, k), (n, k)
            idx = np.arange(n) >> k
            assert idx.max() == level_size(n, k) - 1 and len(np.unique(idx)) == level_size(n, k)
    # P2 (algorithm): a region read from any stored level == the crop of the full cascade, every type
    special = np.array([0, -0.0, np.inf, -np.inf, np.finfo(np.float32).max, np.finfo(np.float32).tiny / 3,
                        np.nan], dtype=np.float32)
    for dt in (np.uint8, np.uint16, np.uint32, np.float16, np.float32):
        for (w, h) in ((1, 1), (15, 17), (70, 33), (129, 257)):
            if np.dtype(dt).kind == "u":
                x = rng.integers(0, np.iinfo(dt).max, size=(h, w), dtype=dt, endpoint=True)
            else:
                x = rng.standard_normal((h, w)).astype(dt)
                mask = rng.random((h, w)) < 0.05
                x[mask] = rng.choice(special, mask.sum()).astype(dt)
                if dt == np.float32:  # NaNs with varied payloads
                    bits = x.view(np.uint32)
                    m = rng.random((h, w)) < 0.02
                    bits[m] = 0x7F800001 + rng.integers(0, 0x3FFFFF, m.sum(), dtype=np.uint32)
            for method in ("box", "nearest"):
                kmax = 7
                full = pyramid(x, method, kmax)
                for stored in ({0}, {0, 2, 4, 6}, {0, 1, 2, 3, 4, 5, 6, 7}):
                    levels = {k: full[k] for k in stored}
                    for _ in range(20):
                        rx, ry = rng.integers(0, w), rng.integers(0, h)
                        rw, rh = rng.integers(1, w - rx + 1), rng.integers(1, h - ry + 1)
                        s = int(rng.integers(0, kmax + 1))
                        got, (ox0, oy0, ox1, oy1) = scaled_read(levels, (w, h), rx, ry, rw, rh, s, method)
                        ref = full[s][oy0:oy1, ox0:ox1]
                        assert got.tobytes() == ref.tobytes(), (dt, w, h, method, stored, rx, ry, rw, rh, s)
                if np.dtype(dt).kind == "f" and method == "box":
                    nan = np.isnan(full[1])
                    canon = _CANON_NAN[np.dtype(dt)]
                    assert (full[1].view(canon.dtype)[nan] == canon).all()
    print("selftest ok")


def oracle(outdir: str) -> None:
    """Input/output bit patterns for the C++ test: one file per (type, method, shape)."""
    import os
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(7)
    f32_special = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x00000001,
                            0x807FFFFF, 0x00400000, 0x7FC00000, 0xFFC00001, 0x7F800001, 0x7FBFFFFF, 0x3F800000],
                           dtype=np.uint32)
    f16_special = np.array([0x0000, 0x8000, 0x7C00, 0xFC00, 0x7BFF, 0xFBFF, 0x0001, 0x83FF, 0x7E00, 0xFE01, 0x7C01,
                            0x3C00], dtype=np.uint16)
    for dt in (np.uint8, np.uint16, np.uint32, np.float16, np.float32):
        for (w, h) in ((1, 1), (2, 1), (15, 17), (64, 64), (101, 37), (33, 9)):
            if (w, h) == (33, 9) and np.dtype(dt).kind == "f":  # all denormal (+-): where FMA contraction differs
                ut = np.uint32 if dt == np.float32 else np.uint16
                mant = 0x7FFFFF if dt == np.float32 else 0x3FF
                sign = 0x80000000 if dt == np.float32 else 0x8000
                bits = rng.integers(1, mant, size=(h, w), dtype=ut, endpoint=True)
                bits |= np.where(rng.random((h, w)) < 0.5, sign, 0).astype(ut)
                x = bits.view(dt)
            elif np.dtype(dt).kind == "u":
                x = rng.integers(0, np.iinfo(dt).max, size=(h, w), dtype=dt, endpoint=True)
            else:
                ut = np.uint32 if dt == np.float32 else np.uint16
                x = (rng.standard_normal((h, w)) * 1e3).astype(dt)
                sp = f32_special if dt == np.float32 else f16_special
                m = rng.random((h, w)) < 0.3
                x.view(ut)[m] = rng.choice(sp, m.sum())
                m = rng.random((h, w)) < 0.1  # random bit patterns: denormals, NaN payloads, everything
                x.view(ut)[m] = rng.integers(0, np.iinfo(ut).max, m.sum(), dtype=ut, endpoint=True)
            for method in ("box", "nearest"):
                y = reduce2x(x, method)
                name = f"{np.dtype(dt).name}_{method}_{w}x{h}"
                with open(os.path.join(outdir, name + ".bin"), "wb") as f:
                    f.write(x.tobytes())
                    f.write(y.tobytes())
    print("oracle written to", outdir)


def classify_cmd(paths: list[str]) -> None:
    for p in paths:
        c = classify_file(p)
        near = [n for n, m in c.items() if m == "nearest"]
        print(f"{p}: {len(near)} nearest / {len(c)}: {near}")


def read_channels(ci, path: str):
    """Yield (name, h x w array in the file's type, reduction) per channel, reading one channel type at a time."""
    dtypes = ci.Image.dtypes_from_file(path)
    for dt in dict.fromkeys(dtypes):
        idx = [k for k, d in enumerate(dtypes) if d == dt]
        img = ci.Image.read(dt, path, channel_indices=idx)
        meta = {k: str(v) for k, v in img.get_metadata().items()}
        names = img.get_channel_names()
        uints = {n for n in names if np.dtype(dt).kind == "u"}
        cls = classify(names, meta, uints)
        for n in names:
            yield n, img.channel(n).get_decompressed(), cls[n]


def sizes(out: str, paths: list[str]) -> None:
    import compressed_image as ci
    codecs = {"zstd_gpu": ci.Codec.zstd_gpu, "zstd": ci.Codec.zstd}
    with open(out, "a") as f:
        for p in paths:
            for name, x, method in read_channels(ci, p):
                h, w = x.shape
                kmax = num_levels(w, h)
                t = time.perf_counter()
                levels = pyramid(x, method, kmax)
                t_reduce = time.perf_counter() - t
                for cname, codec in codecs.items():
                    per = []
                    for k, lv in enumerate(levels):
                        lh, lw = lv.shape
                        ch = ci.Channel(lv, lw, lh, codec=codec)
                        per.append({"k": k, "w": lw, "h": lh, "bytes": ch.compressed_bytes(),
                                    "raw": ch.uncompressed_bytes()})
                    rec = {"file": p, "channel": name, "dtype": str(x.dtype), "method": method,
                           "category": category(p, name, method), "codec": cname, "levels": per,
                           "reduce_s": t_reduce}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                print(p.split("/")[-1].split("\\")[-1], name, method, "done", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest":
        selftest()
    elif cmd == "classify":
        classify_cmd(sys.argv[2:])
    elif cmd == "sizes":
        sizes(sys.argv[2], sys.argv[3:])
    elif cmd == "oracle":
        oracle(sys.argv[2])
