"""planepack follow-up: do lz4 / deflate / gdeflate prefer the 2D (med + hilbert) or the 1D (delta) residuals once
planepack is the tail? usage: python lab_planepack_2d.py u16,f16"""
import os, sys
from collections import defaultdict
import numpy as np
from lab_planepack import L, planepack, nvsize, delta1d, pad, LZ4_TYPE


def run(views):
    for view in views:
        rows = []
        ts = np.dtype(L.VIEWS[view]).itemsize
        for m, u in L.channels(view):
            d = defaultdict(int)
            for c, const in L.chunks_of(m, u):
                if const:
                    continue
                pp = {"2d": planepack(L.hilbert(L.fold(L.med(c), view))), "1d": planepack(L.fold(delta1d(c), view))}
                for k, v in pp.items():
                    d[f"lz4_{k}"] += nvsize(pad(v, ts), "LZ4", 32768, data_type=LZ4_TYPE[view])
                    d[f"deflate_{k}"] += nvsize(v, "Deflate", 32768)
                    d[f"gdeflate_{k}"] += nvsize(v, "GDeflate", 32768)
            rows.append((view, m["cat"], dict(d)))
        for codec in ("lz4", "deflate", "gdeflate"):
            print(f"--- {codec}: 2D vs 1D, both with planepack")
            L.table(rows, [f"{codec}_2d"], base=f"{codec}_1d")


if __name__ == "__main__":
    run(sys.argv[1].split(","))
