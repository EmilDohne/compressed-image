"""planepack (sparse bitshuffle) S1 lab: real nvcomp tails, block sizes, 1D/2D pipelines, raster (<64 rows) geometry.
usage: python lab_planepack.py u8,u16,u32,f16,f32 ; env LAB_CACHE, LAB_LIFT_DIR (lab_lift.py of research/lifting-htj2k)
planepack(h, G=8): cls[g] = bit length of the OR of each group of 8 values; then for plane k = 0..T-1 one byte (bit k of
the group's 8 values, LSB first) per group with cls > k, in group order; then the N % 8 tail elements raw."""
import json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.environ["LAB_LIFT_DIR"])
import lab_lift as L


def bitlen(v):
    out = np.zeros(v.shape, np.uint8)
    for k in range(v.dtype.itemsize * 8):
        out += (v >> v.dtype.type(k)) != 0
    return out


def planepack(h):
    h = h.ravel()
    bits = h.dtype.itemsize * 8
    g = h.size // 8
    body = h[:g * 8].reshape(g, 8)
    cls = bitlen(np.bitwise_or.reduce(body, axis=1)) if g else np.zeros(0, np.uint8)
    parts = [cls]
    for k in range(bits):
        sel = body[cls > k]
        parts.append(np.packbits(((sel >> h.dtype.type(k)) & 1).astype(np.uint8), axis=1, bitorder="little").ravel())
    parts.append(h[g * 8:].view(np.uint8))
    return np.concatenate(parts)


def unplanepack(s, n, dt):
    """reference decoder (n elements of dtype dt)"""
    bits = np.dtype(dt).itemsize * 8
    g = n // 8
    cls = s[:g]
    pos = g
    body = np.zeros((g, 8), dt)
    for k in range(bits):
        sel = np.nonzero(cls > k)[0]
        b = np.unpackbits(s[pos:pos + sel.size].reshape(-1, 1), axis=1, bitorder="little").astype(dt)
        body[sel] |= b << dt(k)
        pos += sel.size
    tail = s[pos:].view(dt)
    return np.concatenate([body.ravel(), tail])


_codecs = {}


def nvsize(data, alg, block, **kw):
    from nvidia import nvcomp
    data = np.ascontiguousarray(data).view(np.uint8).ravel()
    if data.size == 0:
        return 0
    key = (alg, block, tuple(sorted(kw.items())))
    if key not in _codecs:
        _codecs[key] = nvcomp.Codec(algorithm=alg, uncomp_chunk_size=block, **kw)
    return _codecs[key].encode(nvcomp.as_array(data)).buffer_size


LZ4_TYPE = {"u8": "|u1", "u16": "<u2", "f16": "<i2", "u32": "<u4", "f32": "<u4"}


def delta1d(c):
    v = c.ravel()
    r = v.copy()
    r[1:] = v[1:] - v[:-1]
    return r


def pad(b, ts):
    return np.concatenate([b, np.zeros((-b.size) % ts, np.uint8)])


def run(views):
    for view in views:
        rows = []
        tot = defaultdict(int)
        ts = np.dtype(L.VIEWS[view]).itemsize
        for m, u in L.channels(view):
            d = defaultdict(int)
            for c, const in L.chunks_of(m, u):
                if const:
                    continue
                r2 = L.fold(L.med(c), view)
                h2 = L.hilbert(r2)
                h1 = L.fold(delta1d(c), view)
                hr = r2.ravel()                        # raster order: what a < 64-row chunk gets
                cases = {"2d": h2, "1d": h1, "raster": hr}
                bs = {k: L.bitshuffle(v) for k, v in cases.items()}
                pp = {k: planepack(v) for k, v in cases.items()}
                if c.size < 4096:                     # cheap round-trip check on small chunks only
                    assert np.array_equal(unplanepack(pp["2d"], h2.size, h2.dtype), h2)
                tot["raw"] += h2.size * ts
                tot["pp"] += pp["2d"].size
                tot["pp_max"] = max(tot["pp_max"], int(1000 * pp["2d"].size / (h2.size * ts)))
                for blk in (16384, 32768, 65536):
                    k = blk // 1024
                    d[f"zstd{k}_bs"] += nvsize(bs["2d"], "Zstd", blk)
                    d[f"zstd{k}_pp"] += nvsize(pp["2d"], "Zstd", blk)
                d["default_zstd"] = d["zstd64_bs"]
                d["rast_zstd64_bs"] += nvsize(bs["raster"], "Zstd", 65536)
                d["rast_zstd64_pp"] += nvsize(pp["raster"], "Zstd", 65536)
                d["rast_zstd16_pp"] += nvsize(pp["raster"], "Zstd", 16384)
                for blk in (16384, 32768):
                    k = blk // 1024
                    d[f"snappy{k}_bs"] += nvsize(bs["2d"], "Snappy", blk)
                    d[f"snappy{k}_pp"] += nvsize(pp["2d"], "Snappy", blk)
                    d[f"lz4{k}_bs"] += nvsize(bs["1d"], "LZ4", blk, data_type=LZ4_TYPE[view])
                    d[f"lz4{k}_pp"] += nvsize(pad(pp["1d"], ts), "LZ4", blk, data_type=LZ4_TYPE[view])
                    d[f"lz4{k}_ppc"] += nvsize(pp["1d"], "LZ4", blk, data_type="|u1")
                    d[f"deflate{k}_bs"] += nvsize(bs["1d"], "Deflate", blk)
                    d[f"deflate{k}_pp"] += nvsize(pp["1d"], "Deflate", blk)
                    d[f"gdeflate{k}_bs"] += nvsize(bs["1d"], "GDeflate", blk)
                    d[f"gdeflate{k}_pp"] += nvsize(pp["1d"], "GDeflate", blk)
            rows.append((view, m["cat"], dict(d)))
        out = {}
        # each codec family against its own default (bitshuffle at the library's default block)
        for base, keys in (("zstd64_bs", ["zstd16_bs", "zstd32_bs", "zstd16_pp", "zstd32_pp", "zstd64_pp"]),
                           ("rast_zstd64_bs", ["rast_zstd64_pp", "rast_zstd16_pp"]),
                           ("snappy32_bs", ["snappy16_pp", "snappy32_pp"]),
                           ("lz432_bs", ["lz416_pp", "lz432_pp", "lz432_ppc"]),
                           ("deflate32_bs", ["deflate16_pp", "deflate32_pp"]),
                           ("gdeflate32_bs", ["gdeflate16_pp", "gdeflate32_pp"])):
            print(f"--- base {base}")
            out[base] = L.table(rows, keys, base=base)
        fill = dict(mean=tot["pp"] / tot["raw"], max_chunk=tot["pp_max"] / 1000)
        print("FILL", view, fill, flush=True)
        json.dump(dict(tables=out, fill=fill), open(os.path.join(os.path.dirname(__file__), "planepack_results", f"s1_{view}.json"), "w"), indent=1)


def selfcheck():
    rng = np.random.default_rng(1)
    for dt in (np.uint8, np.uint16, np.uint32):
        for n in (0, 1, 7, 8, 9, 63, 64, 1000):
            for v in (rng.integers(0, np.iinfo(dt).max, n, dtype=dt, endpoint=True), np.full(n, np.iinfo(dt).max, dt),
                      np.zeros(n, dt)):
                s = planepack(v)
                assert np.array_equal(unplanepack(s, n, dt), v)
                assert s.size <= n * np.dtype(dt).itemsize + n // 8
    print("selfcheck ok")


if __name__ == "__main__":
    os.makedirs(os.path.join(os.path.dirname(__file__), "planepack_results"), exist_ok=True)
    if sys.argv[1] == "selfcheck":
        selfcheck()
    else:
        run(sys.argv[1].split(","))
