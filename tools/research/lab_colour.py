"""Colour-track proxy: cross-channel transforms in the fmap integer domain, default zstd_gpu pipeline, real nvcomp zstd."""
import json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, r"C:/repos/compressed-image/.claude/worktrees/wf_657743bd-b1a-12/tools/research")
os.environ.setdefault("LAB_CACHE", r"C:/Users/emild/AppData/Local/Temp/claude/s/341936735945/scratchpad/cache")
import lab_lift as L

def sar1(x):
    s = x.view(np.dtype(f"int{x.dtype.itemsize*8}"))
    return (s >> 1).view(x.dtype)
def sar2(x):
    s = x.view(np.dtype(f"int{x.dtype.itemsize*8}"))
    return (s >> 2).view(x.dtype)

def blen(v):
    v = v.astype(np.uint64); n = np.zeros(v.shape, np.int64)
    for s in (32, 16, 8, 4, 2, 1):
        m = v >= (np.uint64(1) << np.uint64(s)); n += m * s; v = np.where(m, v >> np.uint64(s), v)
    return n + (v > 0)

def measure(x, kind, resid=False):
    """bytes (0 for constant), est_full (sum bitlen of folded MED residual), est_cheap (W-delta on every 16th row)."""
    if np.all(x == x.flat[0]):
        return [0, 0, 0]
    r = x if resid else L.med(x)
    f = L.fold(r, kind)
    size = L.nv_size(L.bitshuffle(L.hilbert(f)), "Zstd")
    est = int(blen(f).sum())
    rows = x[::16]
    d = (rows[:, 1:] - rows[:, :-1]).astype(x.dtype)
    cheap = int(blen(L.fold(d, kind)).sum())
    return [size, est, cheap]

def run(view):
    by = defaultdict(dict)
    for m, u in L.channels(view):
        base, _, suf = m["name"].rpartition(".")
        by[(m["image"], base)][suf] = (m, u)
    rows = []
    for (image, base), d in by.items():
        for trip in ("RGB", "XYZ"):
            if not all(s in d for s in trip):
                continue
            ms = [d[s][0] for s in trip]
            chunks = [list(L.chunks_of(d[s][0], d[s][1])) for s in trip]
            for k in range(len(chunks[0])):
                c = [chunks[i][k][0] for i in range(3)]
                if all(chunks[i][k][1] for i in range(3)):
                    continue
                o = {}
                for i in range(3):
                    o[f"raw{i}"] = measure(c[i], view)
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    o[f"sub{i}{j}"] = measure((c[i] - c[j]).astype(c[i].dtype), view)
                    o[f"xor{i}{j}"] = measure(c[i] ^ c[j], view)
                    o[f"rsub{i}{j}"] = measure((L.med(c[i]) - L.med(c[j])).astype(c[i].dtype), view, resid=True)
                for g in range(3):  # centre channel g, others a, b
                    a, b = [x for x in range(3) if x != g]
                    co = (c[a] - c[b]).astype(c[a].dtype)
                    t = (c[b] + sar1(co)).astype(co.dtype)
                    cg = (c[g] - t).astype(co.dtype)
                    y = (t + sar1(cg)).astype(co.dtype)
                    o[f"ycocg_cg{g}"] = measure(cg, view)
                    o[f"ycocg_y{g}"] = measure(y, view)
                    cb = (c[b] - c[g]).astype(co.dtype); cr = (c[a] - c[g]).astype(co.dtype)
                    o[f"rct_y{g}"] = measure((c[g] + sar2((cb + cr).astype(co.dtype))).astype(co.dtype), view)
                    avg = (c[a] + sar1((c[b] - c[a]).astype(co.dtype))).astype(co.dtype)
                    o[f"avg{g}"] = measure((c[g] - avg).astype(co.dtype), view)
                rows.append(dict(image=image, layer=base or "(root)", trip=trip, chunk=k, cat=ms[0]["cat"], view=view, o=o))
            print(view, image[:8], base, trip, flush=True)
    return rows

if __name__ == "__main__":
    out = []
    for v in sys.argv[1:]:
        out += run(v)
        json.dump(out, open(f"colour_{'_'.join(sys.argv[1:])}.json", "w"))
