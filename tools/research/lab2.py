"""round 2: layout variants of the side-info class split + fit statistics"""
import json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.environ["LAB_LIFT_DIR"])
import lab_lift as L
from lab_ctx import bitlen, planes, split_side, side_classes

def split_pm(h, G):
    """plane-major: plane k of every class > k together"""
    body, cls, tail = side_classes(h, G)
    bits = h.dtype.itemsize * 8
    order = np.argsort(cls, kind="stable")
    sb, sc = body[order], cls[order]
    parts = [cls]
    for k in range(bits):
        e = sb[sc > k].ravel()
        if e.size:
            parts.append(np.packbits(((e >> h.dtype.type(k)) & 1).astype(np.uint8), bitorder="little"))
    parts.append(tail)
    return np.concatenate(parts)

def blocks(r2, bh, bw):
    h, w = r2.shape
    hh, ww = h // bh * bh, w // bw * bw
    core = r2[:hh, :ww].reshape(hh // bh, bh, ww // bw, bw).transpose(0, 2, 1, 3).reshape(-1)
    return np.concatenate([core, r2[:hh, ww:].ravel(), r2[hh:].ravel()])

def run(views):
    for view in views:
        rows = []
        fill = defaultdict(list)
        for m, u in L.channels(view):
            d = defaultdict(float)
            for c, const in L.chunks_of(m, u):
                if const:
                    continue
                z = L.TAILS["zstd"]
                r2 = L.fold(L.med(c), view)
                h = L.hilbert(r2)
                d["default_zstd"] += z(L.bitshuffle(h))
                s = split_side(h, 8)
                d["side8"] += z(s)
                fill[m["cat"]].append((s.size, h.size * h.dtype.itemsize))
                pad = np.zeros(max(0, h.size * h.dtype.itemsize - s.size), np.uint8)
                d["side8_pad"] += z(np.concatenate([s, pad]))
                d["side8_pm"] += z(split_pm(h, 8))
                d["raster1x8"] += z(split_side(r2.ravel(), 8))
                d["raster2x4"] += z(split_side(blocks(r2, 2, 4), 8))
                d["raster4x4"] += z(split_side(blocks(r2, 4, 4), 16))
                d["nohilbert"] += z(L.bitshuffle(r2.ravel()))
            rows.append((view, m["cat"], {k: int(v) for k, v in d.items()}))
        keys = ["side8", "side8_pad", "side8_pm", "raster1x8", "raster2x4", "raster4x4", "nohilbert"]
        out = L.table(rows, keys)
        fs = {k: dict(mean=sum(a for a, _ in v) / sum(b for _, b in v), max=max(a / b for a, b in v), over=sum(a > b for a, b in v), n=len(v)) for k, v in fill.items()}
        allv = [x for v in fill.values() for x in v]
        fs["ALL"] = dict(mean=sum(a for a, _ in allv) / sum(b for _, b in allv), max=max(a / b for a, b in allv), over=sum(a > b for a, b in allv), n=len(allv))
        print("FILL", view, json.dumps(fs), flush=True)
        json.dump(dict(table=out, fill=fs), open(f"r2_{view}.json", "w"), indent=1)

if __name__ == "__main__":
    run(sys.argv[1].split(","))
