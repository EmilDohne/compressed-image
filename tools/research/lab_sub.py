"""Sub-image lab: hilbert reorder shapes and the MED row-0 restart cost, per chunk with real nvcomp tails.

Central slabs of every channel of the three full frames; chunks of R rows (the library's 1 MB gpu chunks, or the
auto-tile heights), each through the default 2D pipeline (fmap, MED, sign fold, reorder, bitshuffle) and nvcomp zstd /
snappy at 64 KiB blocks (lab_lift.nv_size). Reorders: "cur" (64x64 tiles, the old hilbert), "gtile" (the new hilbert:
gilbert per tile, last tile/band absorbing the remainder), "gwhole" (one gilbert over the chunk), "pow2" (largest
power-of-two Hilbert tile that fits the rows). Restart: MED of the chunk alone (row 0 from W, as the library) vs the
MED of the whole slab sliced per chunk (row 0 predicted from the row above, i.e. no restart).

    python lab_sub.py opel f32 [names]     -> lab_sub_opel_f32.json
"""
import json
import os
import sys
import time
from functools import lru_cache

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab_lift as L

IMAGES = os.path.join(L.REPO, "benchmark", "images")
MB = 1 << 20
TILE_ROWS = {"opel": 64, "monza": 128, "blue": 512}  # auto-tile heights of the tiles prototype (f32)
CFG = {
    "monza": ("MonzaSP1_DawnShot_V1_v002_ED", 1280),
    "opel": ("Opel_Mokka_Car_Basis_v01.0000", 1408),
    "blue": ("Blue_Lagoon", 1024),
}


def sgn(x):
    return (x > 0) - (x < 0)


@lru_cache(maxsize=None)
def gilbert_xy(w, h):
    """Cerveny's gilbert2d as (x, y) arrays."""
    out = []

    def gen(x, y, ax, ay, bx, by):
        w = abs(ax + ay)
        h = abs(bx + by)
        dax, day, dbx, dby = sgn(ax), sgn(ay), sgn(bx), sgn(by)
        if h == 1:
            for _ in range(w):
                out.append((x, y))
                x += dax
                y += day
            return
        if w == 1:
            for _ in range(h):
                out.append((x, y))
                x += dbx
                y += dby
            return
        ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
        w2 = abs(ax2 + ay2)
        h2 = abs(bx2 + by2)
        if 2 * w > 3 * h:
            if (w2 % 2) and (w > 2):
                ax2 += dax
                ay2 += day
            gen(x, y, ax2, ay2, bx, by)
            gen(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
        else:
            if (h2 % 2) and (h > 2):
                bx2 += dbx
                by2 += dby
            gen(x, y, bx2, by2, ax2, ay2)
            gen(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
            gen(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2))

    sys.setrecursionlimit(100000)
    if w >= h:
        gen(0, 0, w, 0, 0, h)
    else:
        gen(0, 0, 0, h, w, 0)
    a = np.array(out, dtype=np.int64)
    return a[:, 0], a[:, 1]


def spans(n, t=64):
    """Cut n into pieces of t, the last absorbing the remainder; n < t -> one piece."""
    if n < t:
        return [(0, n)]
    k = n // t
    return [(i * t, t) for i in range(k - 1)] + [((k - 1) * t, n - (k - 1) * t)]


@lru_cache(maxsize=None)
def idx_tiles(h, w):
    parts = []
    for r0, hb in spans(h):
        for c0, wt in spans(w):
            x, y = gilbert_xy(wt, hb)
            parts.append((r0 + y) * w + c0 + x)
    return np.concatenate(parts)


@lru_cache(maxsize=None)
def idx_whole(h, w):
    x, y = gilbert_xy(w, h)
    return y * w + x


@lru_cache(maxsize=None)
def idx_pow2(h, w):
    p = 1 << (min(h, 64).bit_length() - 1)
    return L.hilbert_index(h, w, tile=p) if p >= 4 else np.arange(h * w)


REORDER = {
    "cur": lambda v: L.hilbert(v),
    "gtile": lambda v: v.ravel()[idx_tiles(*v.shape)],
    "gwhole": lambda v: v.ravel()[idx_whole(*v.shape)],
    "pow2": lambda v: v.ravel()[idx_pow2(*v.shape)],
}
TAILS = {"zstd": "Zstd", "snappy": "Snappy"}


def sizes(res, kind, reorder):
    b = L.bitshuffle(REORDER[reorder](L.fold(res, kind)))
    return {t: L.nv_size(b, alg) for t, alg in TAILS.items()}


def run(which, kind, names=None):
    import compressed_image as ci  # the staged package of the build under test, on sys.path / PYTHONPATH

    image, rows_slab = CFG[which]
    im = ci.Image.read(L.VIEWS[kind], os.path.join(IMAGES, image + ".exr"), channel_names=names, codec=ci.Codec.lz4)
    results = []
    for i, name in enumerate(im.get_channel_names()):
        a = im[i].get_decompressed()
        H, W = a.shape
        y0 = (H - rows_slab) // 2
        u = L.fmap(np.ascontiguousarray(a[y0:y0 + rows_slab]).view(L.UINT[a.dtype.itemsize]))
        del a
        R = max(1, MB // (W * u.dtype.itemsize))
        RT = TILE_ROWS[which]
        full_med = L.med(u)  # no restart: every chunk's row 0 sees the row above
        row = dict(image=image, name=name, cat=L.category(image, name), kind=kind, W=W, R=R, RT=RT, raw=u.nbytes)
        acc = {}

        def add(key, s):
            for t, v in s.items():
                acc[f"{key}_{t}"] = acc.get(f"{key}_{t}", 0) + v

        for rows, tag, reorders in ((R, "band", ("cur", "gtile", "gwhole", "pow2")), (RT, "tile", ("gtile",))):
            used = (rows_slab // rows) * rows
            for r in range(0, used, rows):
                c = u[r:r + rows]
                if np.all(c == c.flat[0]):
                    continue  # constant chunks never reach the codec
                res = L.med(c)
                nr = full_med[r:r + rows]
                for k in reorders:
                    add(f"{tag}_{k}", sizes(res, kind, k))
                for k in ("cur", "gtile") if tag == "band" else ("gtile",):
                    add(f"{tag}_norestart_{k}", sizes(nr, kind, k))
        row.update(acc)
        results.append(row)
        print(f"{image[:5]} {kind} {name[:28]:28} {row['cat']:7} R={R:3} " + " ".join(
            f"{k}={v / MB:.2f}" for k, v in acc.items() if k.endswith("zstd")), flush=True)
    return results


if __name__ == "__main__":
    which = sys.argv[1]
    kind = sys.argv[2] if len(sys.argv) > 2 else "f32"
    names = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    t = time.time()
    res = run(which, kind, names)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"lab_sub_{which}_{kind}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("s", round(time.time() - t, 1))
