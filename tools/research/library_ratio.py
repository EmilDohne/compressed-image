"""Real library compressed bytes per channel (gpu codecs x types), for A/B of default pipelines between two builds.

    python library_ratio.py measure BUILD_DIR OUT.json IMAGE.exr [IMAGE.exr ...] [--codecs zstd_gpu,lz4_gpu] [--types ...]
    python library_ratio.py compare BASE.json CAND.json

BUILD_DIR is a cmake build tree whose python/ holds the staged compressed_image package. Sizes are deterministic,
so this needs no quiet machine. Categories as in lab_lift.category (smooth AOV / noisy beauty / IDs / alpha / natural).
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

TYPES = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "f16": np.float16, "f32": np.float32}
CODECS = ["zstd_gpu", "lz4_gpu", "snappy_gpu", "deflate_gpu", "gdeflate_gpu"]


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


def measure(args):
    sys.path.insert(0, os.path.join(args.build, "python"))
    import compressed_image as ci
    rows = []
    for path in args.images:
        image = os.path.splitext(os.path.basename(path))[0]
        for t in args.types.split(","):
            for codec in args.codecs.split(","):
                im = ci.Image.read(TYPES[t], path, codec=getattr(ci.Codec, codec))
                names = im.get_channel_names()
                for i, name in enumerate(names):
                    c = im[i]
                    rows.append(dict(image=image, type=t, codec=codec, ch=name, cat=category(image, name),
                                     bytes=c.compressed_bytes(), raw=c.uncompressed_bytes()))
                print(image, t, codec, sum(r["bytes"] for r in rows if (r["image"], r["type"], r["codec"]) == (image, t, codec)),
                      flush=True)
                del im
    json.dump(rows, open(args.out, "w"), indent=0)


def compare(args):
    base = {(r["image"], r["type"], r["codec"], r["ch"]): r for r in json.load(open(args.base))}
    cand = {(r["image"], r["type"], r["codec"], r["ch"]): r for r in json.load(open(args.cand))}
    agg = defaultdict(lambda: [0, 0])
    for k, r in cand.items():
        if k not in base:
            continue
        for key in ((r["type"], r["codec"], r["cat"]), (r["type"], r["codec"], "ALL")):
            agg[key][0] += base[k]["bytes"]
            agg[key][1] += r["bytes"]
    cats = ["ALL", "beauty", "natural", "smooth", "ids", "alpha"]
    print("ratio gain of CAND over BASE (base bytes / cand bytes - 1), per type x codec x category\n")
    print("| type | codec | base MB | cand MB | " + " | ".join(cats) + " |")
    print("|---|---|---:|---:|" + "---:|" * len(cats))
    for t in TYPES:
        for codec in CODECS:
            if (t, codec, "ALL") not in agg:
                continue
            b, c = agg[(t, codec, "ALL")]
            cells = []
            for cat in cats:
                if (t, codec, cat) in agg:
                    bb, cc = agg[(t, codec, cat)]
                    cells.append(f"{(bb / cc - 1) * 100:+.1f}%" if cc else "n/a")
                else:
                    cells.append("")
            print(f"| {t} | {codec} | {b / 1e6:.2f} | {c / 1e6:.2f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("build")
    m.add_argument("out")
    m.add_argument("images", nargs="+")
    m.add_argument("--codecs", default=",".join(CODECS))
    m.add_argument("--types", default=",".join(TYPES))
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("cand")
    a = p.parse_args()
    measure(a) if a.cmd == "measure" else compare(a)
