"""Context-model proxy lab (research2/context-model). Reuses lab_lift replicas + real nvcomp zstd tail.
usage: python lab_ctx.py <views comma> ; env LAB_CACHE, LAB_LIFT_DIR"""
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

def planes(v, n):
    """first n bit planes (LSB first) of v (size multiple of 8)"""
    if v.size == 0 or n == 0:
        return np.zeros(0, np.uint8)
    return np.concatenate([np.packbits(((v >> v.dtype.type(k)) & 1).astype(np.uint8), bitorder="little") for k in range(n)])

def split_side(h, G, merge=None, trunc=True):
    """forward-adaptive: class per group of G (Hilbert order) = bit length of the group max; one stream per class"""
    bits = h.dtype.itemsize * 8
    g = h.size // G
    body = h[:g * G].reshape(g, G)
    cls = bitlen(body.max(axis=1))
    if merge:  # round class up to a multiple of merge
        cls = (np.minimum(((cls.astype(np.int32) + merge - 1) // merge) * merge, bits)).astype(np.uint8)
    parts = [cls]
    for c in range(1, bits + 1):
        e = body[cls == c].ravel()
        parts.append(planes(e, c if trunc else bits))
    parts.append(h[g * G:].view(np.uint8))
    return np.concatenate(parts)

def bytelanes(e, c):
    nb = (c + 7) // 8
    return np.ascontiguousarray(e.view(np.uint8).reshape(-1, e.dtype.itemsize)[:, :nb].T).ravel()

def side_classes(h, G):
    g = h.size // G
    body = h[:g * G].reshape(g, G)
    return body, bitlen(body.max(axis=1)), h[g * G:].view(np.uint8)

def split_side_byte(h, G):
    body, cls, tail = side_classes(h, G)
    return np.concatenate([cls] + [bytelanes(body[cls == c].ravel(), c) for c in range(1, h.dtype.itemsize * 8 + 1)] + [tail])

def split_side_oracle(h, G, z):
    """per class stream: the smaller of bit planes / byte lanes, each stream compressed on its own"""
    body, cls, tail = side_classes(h, G)
    n = z(np.concatenate([cls, tail])) + (h.dtype.itemsize * 8 + 7) // 8
    for c in range(1, h.dtype.itemsize * 8 + 1):
        e = body[cls == c].ravel()
        if e.size:
            n += min(z(planes(e, c)), z(bytelanes(e, c)))
    return n

def causal_ctx(r2, row_only):
    e = bitlen(r2)
    c = np.zeros_like(e)
    if not row_only:
        c[:, 1:] = np.maximum(c[:, 1:], e[:, :-1])
    c[1:] = np.maximum(c[1:], e[:-1])
    c[1:, 1:] = np.maximum(c[1:, 1:], e[:-1, :-1])
    c[1:, :-1] = np.maximum(c[1:, :-1], e[:-1, 1:])
    return L.hilbert(c)

def split_causal_byte(h, ch):
    return np.concatenate([np.ascontiguousarray(h[ch == k].view(np.uint8).reshape(-1, h.dtype.itemsize).T).ravel() for k in np.unique(ch)])

def split_causal(r2, h, kind):
    """ideal causal context: class = max bit length of the W, N, NW, NE folded residuals; no side info; serial decode"""
    e = bitlen(r2)
    c = np.zeros_like(e)
    c[:, 1:] = np.maximum(c[:, 1:], e[:, :-1])
    c[1:] = np.maximum(c[1:], e[:-1])
    c[1:, 1:] = np.maximum(c[1:, 1:], e[:-1, :-1])
    c[1:, :-1] = np.maximum(c[1:, :-1], e[:-1, 1:])
    ch = L.hilbert(c)
    parts = []
    for k in np.unique(ch):
        v = h[ch == k]
        parts.append(L.bitshuffle(v))
    return np.concatenate(parts), ch

def entropy_bytes(sym, ctx=None):
    def H(x):
        _, n = np.unique(x, return_counts=True)
        p = n / n.sum()
        return float(-(n * np.log2(p)).sum())
    if ctx is None:
        return H(sym) / 8
    return sum(H(sym[ctx == k]) for k in np.unique(ctx)) / 8

def bias_med(c, kind, stat="mean", third=None, levels=3):
    """MED + static per-context bias (contexts from quantised N-NW, W-NW [, third]; chunk-quantile thresholds, two-pass)"""
    r = L.med(c)
    bits = c.dtype.itemsize * 8
    st = {8: np.int8, 16: np.int16, 32: np.int32}[bits]
    def sh(dy, dx):
        o = np.zeros_like(c)
        h, w = c.shape
        o[dy:, max(dx, 0):w + min(dx, 0)] = c[:h - dy, max(-dx, 0):w - max(dx, 0)]
        return o
    N, W, NW = sh(1, 0), sh(0, 1), sh(1, 1)
    qs = {3: [0.5, 0.75, 0.9], 1: [0.5]}[levels]
    nl = 2 * (levels + 1) + 1
    def q(g):
        g = g.view(st).astype(np.int64)
        a = np.abs(g)
        nz = a[a > 0]
        th = np.quantile(nz, qs) if nz.size else np.arange(1, levels + 1)
        lvl = (a > 0).astype(np.int64) + sum((a > t) for t in th)
        return np.sign(g) * lvl + levels + 1
    ctx = q((N - NW).astype(c.dtype)) * nl + q((W - NW).astype(c.dtype))
    nctx = nl * nl
    if third == "NE":
        ctx = ctx * nl + q((sh(1, -1) - N).astype(c.dtype)); nctx *= nl
    if third == "WW":
        ctx = ctx * nl + q((W - sh(0, 2)).astype(c.dtype)); nctx *= nl
    rs = r.view(st).astype(np.int64)
    allor = int(np.bitwise_or.reduce(r.ravel())) if r.size else 0
    tz = (allor & -allor).bit_length() - 1 if allor else 0
    out = rs.copy()
    for k in np.unique(ctx):
        m = ctx == k
        v = rs[m]
        b = int(np.round((v.mean() if stat == "mean" else np.median(v)) / (1 << tz))) << tz
        out[m] -= b
    return out.astype(st).view(c.dtype), (nctx + 2 * levels) * (bits // 8)

def run(views):
    rows = []
    for view in views:
        for m, u in L.channels(view):
            d = defaultdict(float)
            d["real"] = m["real"]
            for c, const in L.chunks_of(m, u):
                if const:
                    continue
                z = L.TAILS["zstd"]
                r2 = L.fold(L.med(c), view)
                h = L.hilbert(r2)
                d["default_zstd"] += z(L.bitshuffle(h))
                for G in (4, 8, 16, 32):
                    d[f"side{G}"] += z(split_side(h, G))
                d["sideb8"] += z(split_side_byte(h, 8))
                d["causal"] += z(split_causal(r2, h, view)[0])
                ch = causal_ctx(r2, False)
                for name, kw in [("bias", {}), ("bmed", dict(stat="median")), ("bmedNE", dict(stat="median", third="NE")),
                                 ("bmedWW", dict(stat="median", third="WW")), ("bmed25", dict(stat="median", levels=1))]:
                    rb, side = bias_med(c, view, **kw)
                    hb = L.hilbert(L.fold(rb, view))
                    d[name] += z(L.bitshuffle(hb)) + side
                    d[name + "_s8"] += z(split_side(hb, 8)) + side
                    if name == "bmed":
                        d["bmed_s16"] += z(split_side(hb, 16)) + side
                if view == "u8":
                    d["H0"] += entropy_bytes(h)
                    d["Hctx"] += entropy_bytes(h, ch)
            rows.append((view, m["cat"], {k: int(v) for k, v in d.items()}))
        print("done", view, flush=True)
        keys = ["side4","side8","side16","side32","sideb8","causal","bias","bias_s8","bmed","bmed_s8","bmed_s16","bmedNE","bmedNE_s8","bmedWW","bmedWW_s8","bmed25","bmed25_s8","Hctx"]
        out = L.table([r for r in rows if r[0] == view], keys)
        json.dump(dict(rows=rows, table=out), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"ctx_{view}.json"), "w"), indent=1)

if __name__ == "__main__":
    run(sys.argv[1].split(","))
