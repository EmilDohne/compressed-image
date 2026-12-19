"""Library bytes with no cross-channel prediction, colour only (cross_channel) and colour + cross-layer prediction
(predict_layers), per channel category (sizes only; deterministic).

usage: python measure_layers.py OUT.json IMAGE.exr [IMAGE.exr ...] [--codecs zstd_gpu,lz4_gpu] [--views f16,f32]
Run with the staged build package on the path (COMPRESSED_IMAGE_PY=<build>/python).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.environ.get("COMPRESSED_IMAGE_PY", os.path.join(os.path.dirname(__file__), "..", "..", "bin-int",
                                                                       "r3-release", "python")))
import compressed_image as ci  # noqa: E402

MODES = {"none": dict(cross_channel=False), "colour": dict(cross_channel=True),
         "layers": dict(cross_channel=True, predict_layers=True)}
VIEWS = {"u8": np.uint8, "u16": np.uint16, "u32": np.uint32, "f16": np.float16, "f32": np.float32}


def gain(old, new):
    return f"{old / new * 100 - 100:+6.2f}%"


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
    if layer == "VRayGlobalIllumination":
        return "gi"
    if layer == "":
        return "beauty"
    return "passes"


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
                for mode, kwargs in MODES.items():
                    im = ci.Image.read(VIEWS[view], image, codec=getattr(ci.Codec, codec), **kwargs)
                    sizes[mode] = [im[i].compressed_bytes() for i in range(len(im.get_channel_names()))]
                    names = im.get_channel_names()
                    del im
                for i, name in enumerate(names):
                    rows.append(dict(image=os.path.basename(image), view=view, codec=codec, name=name,
                                     cat=category(image, name), **{m: sizes[m][i] for m in MODES}))
                tot = {m: sum(sizes[m]) for m in MODES}
                print(f"{os.path.basename(image)[:12]:12s} {view:4s} {codec:9s} none={tot['none']:>12,} "
                      f"colour={tot['colour']:>12,} layers={tot['layers']:>12,} colour {gain(tot['none'], tot['colour'])} "
                      f"layers {gain(tot['none'], tot['layers'])} layers/colour {gain(tot['colour'], tot['layers'])}",
                      flush=True)
    json.dump(rows, open(out, "w"), indent=0)
    agg = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for key in ((r["codec"], r["view"], r["cat"]), (r["codec"], r["view"], "ALL")):
            for m in MODES:
                agg[key][m] += r[m]
    for key, t in sorted(agg.items()):
        print(f"{key[0]:9s} {key[1]:4s} {key[2]:8s} none={t['none']:>12,} colour={t['colour']:>12,} "
              f"layers={t['layers']:>12,} colour {gain(t['none'], t['colour'])} layers {gain(t['none'], t['layers'])} "
              f"layers/colour {gain(t['colour'], t['layers'])}")

if __name__ == "__main__":
    main()
