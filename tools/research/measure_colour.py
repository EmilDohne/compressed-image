"""Library bytes with cross-channel prediction on vs off, per channel category (sizes only; deterministic).

usage: python measure_colour.py OUT.json IMAGE.exr [IMAGE.exr ...] [--codecs zstd_gpu,lz4_gpu] [--views f16,f32]
Run with the staged build package on the path (COMPRESSED_IMAGE_PY=<build>/python).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.environ.get("COMPRESSED_IMAGE_PY", os.path.join(os.path.dirname(__file__), "..", "..", "bin-int",
                                                                       "r2-release", "python")))
import compressed_image as ci  # noqa: E402

VIEWS = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "f16": np.float16, "f32": np.float32}


def category(image, name):
    layer = name.rpartition(".")[0]
    if "Cryptomatte" in name:
        return "ids"
    if name == "A" or name.endswith(".A"):
        return "alpha"
    if layer == "VRayBumpNormals":
        return "normals"
    if layer == "VRayAO":
        return "grey"
    if os.path.basename(image).startswith("Blue"):
        return "natural"
    if layer == "Glare":
        return "smooth"
    return "beauty"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    codecs = opts.get("codecs", "zstd_gpu").split(",")
    views = opts.get("views", ",".join(VIEWS)).split(",")
    out, images = args[0], args[1:]
    rows = []
    for image in images:
        for view in views:
            for codec in codecs:
                sizes = {}
                for on in (False, True):
                    im = ci.Image.read(VIEWS[view], image, codec=getattr(ci.Codec, codec), cross_channel=on)
                    sizes[on] = [im[i].compressed_bytes() for i in range(len(im.get_channel_names()))]
                    names = im.get_channel_names()
                    del im
                for i, name in enumerate(names):
                    rows.append(dict(image=os.path.basename(image), view=view, codec=codec, name=name,
                                     cat=category(image, name), off=sizes[False][i], on=sizes[True][i]))
                off, on = sum(sizes[False]), sum(sizes[True])
                print(f"{os.path.basename(image)[:12]:12s} {view:4s} {codec:9s} off={off:>12,} on={on:>12,} "
                      f"ratio gain {off / on * 100 - 100:+.2f}%", flush=True)
    json.dump(rows, open(out, "w"), indent=0)
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        for key in ((r["codec"], r["view"], r["cat"]), (r["codec"], r["view"], "ALL")):
            agg[key][0] += r["off"]
            agg[key][1] += r["on"]
    for key, (off, on) in sorted(agg.items()):
        print(f"{key[0]:9s} {key[1]:4s} {key[2]:8s} off={off:>12,} on={on:>12,} gain {off / on * 100 - 100:+.2f}%")


if __name__ == "__main__":
    main()
