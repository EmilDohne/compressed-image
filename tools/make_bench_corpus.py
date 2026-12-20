"""Build a small, representative benchmark corpus from the full-size images.

Each output is a *stratified mosaic*: the source is split into a grid (at least --grid columns) and one TxT tile is
cut from the centre of every cell, then the tiles are stitched in grid order. Pixels are copied bit-exactly (no resampling, which would
average away render noise and blend ID values), and every region of the frame contributes - including the empty /
zero borders that a single centre crop would drop and that matter a lot for compression of CGI.

--verify streams the full source in bands and checks that per-channel zero and constant-tile fractions of each
mosaic stay close to the full frame, and that the written file round-trips bit-exactly.

    python tools/make_bench_corpus.py [--src benchmark/images] [--dst benchmark/images_small]
                                      [--sizes 512 1024 2048] [--grid 16] [--min-tile 64] [--compression none] [--verify]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

EXTENSIONS = {".exr", ".tif", ".tiff", ".png", ".jpg", ".hdr"}
STAT_TILE = 64          # constant-tile granularity used as a proxy for constant chunks
TOLERANCE_PP = 5.0      # max allowed drift in percentage points


def open_input(path):
    inp = oiio.ImageInput.open(str(path))
    if not inp:
        sys.exit(f"cannot open {path}: {oiio.geterror()}")
    return inp


_tiled_cache = {}


def read_rows(inp, spec, y0, y1):
    """Rows [y0, y1) of subimage 0 as float32 (C, rows, width). Half/uint -> float is exact."""
    if spec.tile_width:  # tiled files: read_scanlines fails, so read the whole frame once
        key = (id(inp), spec.width, spec.height, spec.nchannels)
        if key not in _tiled_cache:
            _tiled_cache.clear()
            _tiled_cache[key] = inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)
        pixels = _tiled_cache[key][y0:y1]
        return np.ascontiguousarray(pixels.reshape(y1 - y0, spec.width, spec.nchannels).transpose(2, 0, 1))
    pixels = inp.read_scanlines(0, 0, spec.y + y0, spec.y + y1, 0, 0, spec.nchannels, oiio.FLOAT)
    if pixels is None:
        sys.exit(f"read failed: {inp.geterror()}")
    return np.ascontiguousarray(pixels.reshape(y1 - y0, spec.width, spec.nchannels).transpose(2, 0, 1))


def grid(spec, width, tile):
    cols = max(1, width // tile)
    rows = max(1, round(cols * spec.height / spec.width))
    return cols, rows


def build_mosaic(inp, spec, width, tile):
    cols, rows = grid(spec, width, tile)
    cell_w, cell_h = spec.width / cols, spec.height / rows
    out = np.empty((spec.nchannels, rows * tile, cols * tile), dtype=np.float32)
    origins = []
    for gy in range(rows):
        y0 = int(gy * cell_h + (cell_h - tile) / 2)
        band = read_rows(inp, spec, y0, y0 + tile)
        for gx in range(cols):
            x0 = int(gx * cell_w + (cell_w - tile) / 2)
            out[:, gy * tile:(gy + 1) * tile, gx * tile:(gx + 1) * tile] = band[:, :, x0:x0 + tile]
            origins.append((x0, y0))
    return out, origins


class Stats:
    """Per-channel exact-zero pixel count and constant STAT_TILE^2 tile count, accumulated band by band."""

    def __init__(self, nchannels):
        self.zero = np.zeros(nchannels)
        self.pixels = 0
        self.const_tiles = np.zeros(nchannels)
        self.tiles = 0

    def add(self, band):  # band: (C, STAT_TILE rows or fewer, W) float32
        c, h, w = band.shape
        self.zero += (band == 0).reshape(c, -1).sum(axis=1)
        self.pixels += h * w
        if h == STAT_TILE and w >= STAT_TILE:
            bits = band[:, :, : w - w % STAT_TILE].view(np.uint32).reshape(c, STAT_TILE, -1, STAT_TILE)
            self.const_tiles += (bits.max(axis=(1, 3)) == bits.min(axis=(1, 3))).sum(axis=1)
            self.tiles += bits.shape[2]

    def result(self):
        return {
            "zero_pct": (100 * self.zero / max(1, self.pixels)).tolist(),
            "const_tile_pct": (100 * self.const_tiles / max(1, self.tiles)).tolist(),
        }


def stats_of_array(arr):
    s = Stats(arr.shape[0])
    for y in range(0, arr.shape[1], STAT_TILE):
        s.add(arr[:, y:y + STAT_TILE, :])
    return s.result()


def stats_of_source(path, cache_dir):
    """Full-frame stats, streamed in bands (the full frame can be >10 GB as float). Cached next to the corpus."""
    cache = cache_dir / f".{path.stem}.stats.json"
    if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime:
        return json.loads(cache.read_text())
    inp = open_input(path)
    spec = inp.spec()
    s = Stats(spec.nchannels)
    for y in range(0, spec.height, STAT_TILE):
        s.add(read_rows(inp, spec, y, min(spec.height, y + STAT_TILE)))
        print(f"\r  source stats {path.name}: {100 * y // spec.height:3d}%", end="", flush=True)
    print()
    inp.close()
    result = s.result()
    cache.write_text(json.dumps(result))
    return result


def write_mosaic(path, src_spec, mosaic, compression):
    c, h, w = mosaic.shape
    spec = oiio.ImageSpec(src_spec)  # keeps channel names, per-channel formats and all metadata
    spec.width, spec.height = w, h
    spec.x = spec.y = spec.full_x = spec.full_y = 0
    spec.full_width, spec.full_height = w, h
    spec.tile_width = spec.tile_height = 0
    spec.attribute("compression", compression)
    out = oiio.ImageOutput.create(str(path))
    if not out or not out.open(str(path), spec):
        sys.exit(f"cannot write {path}: {oiio.geterror()}")
    out.write_image(np.ascontiguousarray(mosaic.transpose(1, 2, 0)))
    out.close()


def verify_file(path, mosaic):
    inp = open_input(path)
    spec = inp.spec()
    back = read_rows(inp, spec, 0, spec.height)
    inp.close()
    # Compare bit patterns; half NaN payloads survive half->float->half, so this is exact.
    return np.array_equal(back.view(np.uint32), mosaic.view(np.uint32))


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=root / "benchmark" / "images")
    ap.add_argument("--dst", type=Path, default=root / "benchmark" / "images_small")
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    # Tile size trades sample count (representative zero/constant fractions) against seams (one spatially
    # meaningless residual per tile edge). At least `grid` columns per output keeps the fractions close to the
    # full frame; `min_tile` bounds the seam density.
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--min-tile", type=int, default=64)
    ap.add_argument("--compression", default="none")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    manifest, failures, total_bytes = [], 0, 0
    for src in sorted(p for p in args.src.iterdir() if p.suffix.lower() in EXTENSIONS):
        inp = open_input(src)
        spec = inp.spec()
        names = list(spec.channelnames)
        formats = [str(f) for f in spec.channelformats] or [str(spec.format)] * spec.nchannels
        src_stats = stats_of_source(src, args.dst) if args.verify else None

        for width in args.sizes:
            if width > spec.width:
                continue
            tile = max(args.min_tile, width // args.grid)
            if tile > spec.height / grid(spec, width, tile)[1]:
                continue  # tiles would overhang their grid cells, i.e. read outside the frame (6144 of 6400x3000)
            mosaic, _ = build_mosaic(inp, spec, width, tile)
            suffix = ".tif" if src.suffix.lower() in {".jpg", ".jpeg"} else src.suffix  # no lossy re-encode
            out_path = args.dst / f"{src.stem}_{mosaic.shape[2]}x{mosaic.shape[1]}{suffix}"
            write_mosaic(out_path, spec, mosaic, args.compression)
            total_bytes += out_path.stat().st_size
            entry = {"file": out_path.name, "source": src.name, "width": mosaic.shape[2], "height": mosaic.shape[1],
                     "tile": tile, "channels": dict(zip(names, formats)), "bytes": out_path.stat().st_size}

            if args.verify:
                entry["bit_exact"] = verify_file(out_path, mosaic)
                m_stats = stats_of_array(mosaic)
                drift = []
                for i, name in enumerate(names):
                    dz = m_stats["zero_pct"][i] - src_stats["zero_pct"][i]
                    dc = m_stats["const_tile_pct"][i] - src_stats["const_tile_pct"][i]
                    if abs(dz) > TOLERANCE_PP or abs(dc) > TOLERANCE_PP:
                        drift.append(f"{name}: zero {src_stats['zero_pct'][i]:.1f}->{m_stats['zero_pct'][i]:.1f}%, "
                                     f"const-tiles {src_stats['const_tile_pct'][i]:.1f}->{m_stats['const_tile_pct'][i]:.1f}%")
                entry["stats_drift"] = drift
                entry["mean_zero_pct"] = [round(float(np.mean(src_stats["zero_pct"])), 2),
                                          round(float(np.mean(m_stats["zero_pct"])), 2)]
                entry["mean_const_tile_pct"] = [round(float(np.mean(src_stats["const_tile_pct"])), 2),
                                                round(float(np.mean(m_stats["const_tile_pct"])), 2)]
                # Drift is expected at small sizes (few tiles) and only warned about; a pixel mismatch is fatal.
                failures += not entry["bit_exact"]

            manifest.append(entry)
            status = ""
            if args.verify:
                status = (f" exact={entry['bit_exact']} zero%(src/mosaic)={entry['mean_zero_pct']} "
                          f"const%={entry['mean_const_tile_pct']} drifted={len(entry['stats_drift'])}")
            print(f"{out_path.name}: {len(names)} ch, {entry['bytes'] / 2**20:.1f} MiB{status}")
            for line in entry.get("stats_drift", []):
                print(f"    warning: drift > {TOLERANCE_PP}pp  {line}")
        inp.close()

    (args.dst / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"total {total_bytes / 2**20:.1f} MiB in {args.dst}")
    if failures:
        sys.exit(f"{failures} file(s) are not bit-exact copies of their source tiles")


if __name__ == "__main__":
    main()
