"""round 3: plane-major layouts in original group order; nonzero-plane bitmap variant; fill"""
import json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.environ["LAB_LIFT_DIR"])
import lab_lift as L
from lab_ctx import bitlen, side_classes
from lab2 import split_pm

def group_planes(body):
    """(groups, bits, G/8) plane bytes per group"""
    bits = body.dtype.itemsize * 8
    return np.stack([np.packbits(((body >> body.dtype.type(k)) & 1).astype(np.uint8), axis=1, bitorder="little") for k in range(bits)], axis=1)

def pm_orig(h, G, mode):
    body, cls, tail = side_classes(h, G)
    bits = h.dtype.itemsize * 8
    gp = group_planes(body)                      # g, bits, G/8
    if mode == "cls":
        keep = np.arange(bits)[None, :] < cls[:, None]
        head = cls
    else:                                        # bitmap of non-zero plane words
        keep = gp.any(axis=2)
        head = np.packbits(keep, axis=1, bitorder="little").ravel()
    parts = [head] + [gp[keep[:, k], k].ravel() for k in range(bits)] + [tail]
    return np.concatenate(parts)

def run(views):
    for view in views:
        rows = []
        tot = defaultdict(int)
        for m, u in L.channels(view):
            d = defaultdict(float)
            for c, const in L.chunks_of(m, u):
                if const:
                    continue
                z = L.TAILS["zstd"]
                h = L.hilbert(L.fold(L.med(c), view))
                d["default_zstd"] += z(L.bitshuffle(h))
                d["pm_sorted8"] += z(split_pm(h, 8))
                for G in (8, 16, 32):
                    s = pm_orig(h, G, "cls"); d[f"pm_orig{G}"] += z(s); tot[f"cls{G}"] += s.size
                    s = pm_orig(h, G, "bm"); d[f"bm{G}"] += z(s); tot[f"bm{G}"] += s.size
                tot["raw"] += h.size * h.dtype.itemsize
            rows.append((view, m["cat"], {k: int(v) for k, v in d.items()}))
        keys = ["pm_sorted8", "pm_orig8", "pm_orig16", "pm_orig32", "bm8", "bm16", "bm32"]
        out = L.table(rows, keys)
        print("FILL", view, {k: round(v / tot["raw"], 4) for k, v in tot.items()}, flush=True)
        json.dump(dict(table=out, fill=dict(tot)), open(f"r3_{view}.json", "w"), indent=1)

if __name__ == "__main__":
    run(sys.argv[1].split(","))
