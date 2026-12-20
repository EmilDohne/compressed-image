"""Add images the benchmark harness cannot read directly to the corpus, bit-exact, as files OIIO reads.

cryoet: high-res slices of a CZII cryoET dataset (e.g. EMPIAR/CZ portal deposition 10520) laid out as
        <run>/TiltSeries/100/<run>.zarr, <run>/Reconstructions/VoxelSpacing*/Tomograms/100/<run>.zarr,
        <run>/Frames/*.tif and the membrane segmentation zarr. Per run it writes
          cryoet_<run>_tilt_<angle>.exr         float32 tilt image (motion-corrected sum, 5760 x 4096)
          cryoet_<run>_tomo_xy.exr / _tomo_xz.exr  float32 centre slices of the filtered tomogram
          cryoet_<run>_frame.tif                 uint8 single raw counting frame (11520 x 8192, sparse)
          cryoet_<run>_framesum.tif              uint16 sum of the movie's frames
          cryoet_<run>_membrane.tif              uint8 centre slice of the membrane segmentation mask
raw:    camera RAW (.CR2 etc., needs rawpy) -> <name>_cfa.tif: the visible Bayer mosaic as uint16, one channel;
        <name>_srgb.tif: demosaiced 8-bit sRGB (camera white balance); <name>_lin16.tif: demosaiced 16-bit linear RGB.

    python tools/make_extra_corpus.py cryoet --src G:/fideus/open_data/10520 --runs pt709_ts_002 pt740_ts_002
    python tools/make_extra_corpus.py raw [--src benchmark/images]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import OpenImageIO as oiio


def write(path, pixels, fmt, names, compression):
    """pixels: (height, width) or (height, width, channels); written as is, no conversion."""
    # A trailing channel axis even for one channel: the pip OpenImageIO binding crashes writing large 2D arrays.
    # Native byte order too: it rejects zarr's explicit '<f4' as the wrong size.
    pixels = np.ascontiguousarray(pixels if pixels.ndim == 3 else pixels[:, :, None])
    pixels = pixels.astype(pixels.dtype.type, copy=True)
    channels = pixels.shape[2]
    spec = oiio.ImageSpec(pixels.shape[1], pixels.shape[0], channels, fmt)
    spec.channelnames = names
    spec.attribute("compression", compression)
    out = oiio.ImageOutput.create(str(path))
    if not out or not out.open(str(path), spec) or not out.write_image(pixels) or not out.close():
        raise SystemExit(f"cannot write {path}: {oiio.geterror()}")
    back = oiio.ImageInput.open(str(path))
    if not np.array_equal(back.read_image(fmt).reshape(pixels.shape), pixels):
        raise SystemExit(f"{path} does not round-trip")
    back.close()
    print(f"{path.name}: {pixels.shape} {pixels.dtype} min {pixels.min()} max {pixels.max()}")


def cryoet(args):
    import tifffile
    import zarr

    for run in args.runs:
        root = Path(args.src) / run
        tilt = zarr.open(str(root / "TiltSeries/100" / f"{run}.zarr" / "0"), mode="r")
        angles = [float(a) for a in (root / "TiltSeries/100" / f"{run}.rawtlt").read_text().split()]
        for i in sorted({int(np.argmin(np.abs(angles))), int(np.argmax(np.abs(angles)))}):
            write(args.dst / f"cryoet_{run}_tilt_{angles[i]:+.0f}.exr", tilt[i], oiio.FLOAT, ["Y"], "zip")

        tomo_dir = sorted((root / "Reconstructions").glob("VoxelSpacing*/Tomograms/100"))[0]
        tomo = zarr.open(str(tomo_dir / f"{run}.zarr" / "0"), mode="r")
        z, y, _ = tomo.shape
        write(args.dst / f"cryoet_{run}_tomo_xy.exr", tomo[z // 2], oiio.FLOAT, ["Y"], "zip")
        write(args.dst / f"cryoet_{run}_tomo_xz.exr", tomo[:, y // 2, :], oiio.FLOAT, ["Y"], "zip")

        frames = sorted(glob.glob(str(root / "Frames" / "*.tif")))
        with tifffile.TiffFile(frames[len(frames) // 2]) as movie:
            write(args.dst / f"cryoet_{run}_frame.tif", movie.pages[0].asarray(), oiio.UINT8, ["Y"], "zip")
            total = np.zeros(movie.pages[0].shape, np.uint16)
            for page in movie.pages:
                total += page.asarray()
            write(args.dst / f"cryoet_{run}_framesum.tif", total, oiio.UINT16, ["Y"], "zip")

        masks = sorted(root.glob("Reconstructions/*/Annotations/*/membrane*_segmentationmask.zarr"))
        if masks:
            mask = zarr.open(str(masks[0] / "0"), mode="r")
            write(args.dst / f"cryoet_{run}_membrane.tif", mask[mask.shape[0] // 2].astype(np.uint8), oiio.UINT8,
                  ["Y"], "zip")


def raw(args):
    import rawpy

    for path in sorted(p for p in Path(args.src).iterdir() if p.suffix.lower() in {".cr2", ".nef", ".arw", ".dng"}):
        with rawpy.imread(str(path)) as image:
            write(args.dst / f"{path.stem}_cfa.tif", image.raw_image_visible.copy(), oiio.UINT16, ["Y"], "zip")
            rgb = ["R", "G", "B"]
            # Demosaiced (AHD), camera white balance: 8-bit sRGB as a camera JPEG holds it without the lossy step,
            # and 16-bit linear as photo / VFX pipelines take it.
            srgb = image.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=True)
            write(args.dst / f"{path.stem}_srgb.tif", srgb, oiio.UINT8, rgb, "zip")
            lin = image.postprocess(use_camera_wb=True, output_bps=16, gamma=(1, 1), no_auto_bright=True)
            write(args.dst / f"{path.stem}_lin16.tif", lin, oiio.UINT16, rgb, "zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cryoet")
    c.add_argument("--src", required=True)
    c.add_argument("--runs", nargs="+", required=True)
    r = sub.add_parser("raw")
    r.add_argument("--src", default="benchmark/images")
    for p in (c, r):
        p.add_argument("--dst", type=Path, default=Path("benchmark/images"))
    args = parser.parse_args()
    {"cryoet": cryoet, "raw": raw}[args.cmd](args)


if __name__ == "__main__":
    main()
