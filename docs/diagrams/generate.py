"""
Draws the diagrams of the documentation into docs/images/diagrams.

    python docs/diagrams/generate.py [name ...]

The values in the diagrams of the filters are computed with filters.py. The ones showing pixels use the render in
examples/read_with_postprocess. This needs numpy, pillow, zstandard and the python bindings, which are taken from the
newest local build if they are not installed.
"""

import importlib.util
import pathlib
import sys

import numpy as np

import filters
from svg import MARGIN, Figure

ROOT = pathlib.Path(__file__).parents[2]
RENDER = ROOT / "examples" / "read_with_postprocess" / "images" / "multilayer_1920x1080.exr"

FIGURES = {}


def figure(draw):
    FIGURES[draw.__name__] = draw
    return draw


def read_render(dtype):
    """The R, G and B channels of the render."""
    try:
        import compressed_image
    except ModuleNotFoundError:
        spec = importlib.util.spec_from_file_location("dev_path", ROOT / "python" / "dev_path.py")
        dev_path = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dev_path)
        sys.path.insert(0, str(dev_path.find_build_package_dir(str(ROOT))))
        import compressed_image

    return compressed_image.Image.read(dtype, RENDER, channel_names=["R", "G", "B"]).get_decompressed()


# ##########################################################################
# Filters
# ##########################################################################

@figure
def pipelines():
    columns = [("fmap", "order floats"), ("med", "predict"), ("sign fold", "fold the sign"), ("hilbert", "reorder"),
               ("planepack", "pack bits"), ("codec", "compress")]
    rows = [("uint8, int8", [None, "med", "zigzag"]), ("uint16, int16", [None, "med", "signmag"]),
            ("uint32, int32", [None, "med", "signmag"]), ("float16", ["fmap", "med", "zigzag"]),
            ("float32, float64", ["fmap", "med", "signmag"])]
    fig = Figure("pipelines", 326, "The filters a gpu codec runs by default",
                 "A chunk passes through them from left to right. Decompressing runs them backwards.",
                 "Default filters by type. Integers: med, a sign fold, hilbert and planepack. Floating point values run "
                 "fmap first. The sign fold is zigzag for 8-bit integers and float16, and signmag for all others.")
    left, step, width = 150, 106, 98
    for i, (_, role) in enumerate(columns):
        fig.text(left + i * step + width / 2, 88, role, size=12, color="mute", anchor="middle")
    for r, (name, stages) in enumerate(rows):
        y = 100 + r * 38
        fig.text(MARGIN, y + 20, name)
        for i, stage in enumerate(stages + ["hilbert", "planepack", "codec"]):
            x = left + i * step
            if stage is None:
                fig.tile(x, y, 30, width=width, empty=True)
                continue
            fig.tile(x, y, 30, 0.0 if stage == "codec" else 0.22, width=width)
            fig.text(x + width / 2, y + 20, stage, anchor="middle", color="mute" if stage == "codec" else "ink")
    fig.caption("cascaded_gpu runs without filters, as it has a delta and bit packing of its own.")
    fig.save()


@figure
def bit_planes():
    from PIL import Image

    size = 144
    top, left = 340, 1372
    channel = read_render(np.uint8)[1]
    crop = channel[top:top + size, left:left + size].copy()
    before = crop.reshape(-1)
    after = filters.zigzag(filters.med(before, size))

    fig = Figure("bit_planes", 366, "Prediction empties the high bits",
                 "A crop of the example render, and which of its pixels have each bit set (blue).",
                 "The eight bit planes of a crop, before and after med and zigzag. Afterwards the high planes are "
                 "almost empty.")
    thumb, plane, gap, first = 104, 72, 6, 158
    for k in range(8):
        fig.text(first + k * (plane + gap) + plane / 2, 84, f"bit {7 - k}", size=12, color="mute", anchor="middle")
    for r, (name, values) in enumerate((("As it is", before), ("After med and zigzag", after))):
        y = 92 + r * 122
        shown = values if r == 0 else np.minimum(values.astype(int) * 8, 255).astype(np.uint8)
        fig.image(MARGIN, y, plane, plane, Image.fromarray(shown.reshape(size, size)))
        for line, part in enumerate(["As it is"] if r == 0 else ["After med", "and zigzag"]):
            fig.text(MARGIN, y + plane + 17 + line * 15, part, size=12)
        needed = filters.classes(filters.hilbert(values, size))
        for k in range(8):
            bit = 7 - k
            x = first + k * (plane + gap)
            fig.rect(x, y, plane, plane, radius=2)
            mask = Image.fromarray(((values.reshape(size, size) >> bit) & 1).astype(np.uint8), "P")
            mask.putpalette([255, 255, 255, 0x2A, 0x78, 0xD6])
            mask.info["transparency"] = 0
            fig.image(x, y, plane, plane, mask)
            share = np.mean(needed > bit)
            fig.text(x + plane / 2, y + plane + 17, f"{share:.0%}", size=12, anchor="middle")
    fig.caption("Percentages: groups of 8 pixels for which planepack stores the plane. The lower crop is shown 8 times "
                "brighter.")
    fig.save()


@figure
def fmap():
    fig = Figure("fmap", 316, "fmap puts floating point values in order",
                 "The bits of a float16 read as an integer, for the values from -2 to 2.",
                 "Two plots of the integer for each value. The plain bits jump at 0 and fall for negative values. After "
                 "fmap the integer rises steadily with the value.")
    bits = np.arange(0x10000, dtype=np.uint32).astype(np.uint16)
    values = bits.view(np.float16)
    plot_width, plot_height, top = 300, 172, 92
    for panel, (title, integers) in enumerate((("The plain bits", bits), ("After fmap", filters.fmap(bits)))):
        left = 74 + panel * 392
        fig.text(left, 80, title, bold=True)
        for level in (0, 32768, 65535):
            y = top + plot_height * (1 - level / 65535)
            fig.line(left, y, left + plot_width, y)
            fig.text(left - 8, y + 4, f"{level:,}", size=12, color="mute", anchor="end")
        for tick in range(-2, 3):
            fig.text(left + (tick + 2) / 4 * plot_width, top + plot_height + 18, tick, size=12, color="mute",
                     anchor="middle")
        for sign in (0, 0x8000):
            half = np.arange(sign, sign + 0x4001, 64)
            fig.polyline([(left + (float(values[b]) + 2) / 4 * plot_width,
                           top + plot_height * (1 - int(integers[b]) / 65535)) for b in half])
    fig.caption("Neighboring values become neighboring integers, so their difference is small. Every bit pattern is "
                "restored exactly.")
    fig.save()


@figure
def med():
    fig = Figure("med", 292, "med predicts a pixel from three neighbors",
                 "Only the difference to the prediction is stored. The rule adapts to edges.",
                 "The pixel is predicted from the ones on its left, above and above on the left. In a smooth area the "
                 "slope is continued, at an edge the neighbor on the same side of the edge is used.")
    size, step = 22, 25
    for row in range(6):
        for col in range(7):
            x, y = MARGIN + col * step, 82 + row * step
            coded = row < 3 or (row == 3 and col < 3)
            used = (row, col) in ((2, 2), (2, 3), (3, 2))
            fig.tile(x, y, size, 0.55 if used else 0.0, empty=not coded)
    for name, row, col in (("NW", 2, 2), ("N", 2, 3), ("W", 3, 2)):
        fig.text(MARGIN + col * step + size / 2, 82 + row * step + 15, name, size=11, anchor="middle", bold=True)
    fig.outline(MARGIN + 3 * step, 82 + 3 * step, size, size)

    cases = [("Smooth area", (42, 50, 36), 45, "W + N - NW"), ("Edge above", (10, 10, 80), 81, "the larger one, W"),
             ("Edge on the left", (10, 80, 10), 79, "the larger one, N")]
    for i, (name, (nw, n, w), actual, rule) in enumerate(cases):
        x = 236 + i * 190
        block = np.array([[nw, n], [w, actual]], dtype=np.uint8)
        prediction = int(filters.med_prediction(block.reshape(-1), 2)[3])
        fig.text(x, 94, name, bold=True)
        for (row, col), value in np.ndenumerate(block):
            fig.tile(x + col * 48, 106 + row * 40, 36, 0.12 + 0.5 * int(value) / 90, width=44)
            fig.text(x + col * 48 + 22, 106 + row * 40 + 23, value, anchor="middle")
        fig.outline(x + 48, 146, 44, 36)
        fig.text(x, 206, rule, size=12, color="mute")
        fig.text(x, 226, f"predicted {prediction}")
        fig.text(x, 246, f"stored {actual - prediction}", bold=True, color="hot")
    fig.caption("Blue: the neighbors used. Outlined: the pixel being stored. Empty: not decompressed yet.")
    fig.save()


@figure
def med2():
    fig = Figure("med2", 288, "med2 skips to the next pixel of the same color",
                 "A camera sensor records one color per pixel, so the direct neighbors show another color.",
                 "On a mosaic of red, green and blue pixels med uses direct neighbors, which have other colors. med2 "
                 "uses those two pixels away, which have the same color.")
    size, step = 26, 29
    for panel, (name, note, distance) in enumerate((("med", "Neighbors of other colors", 1),
                                                     ("med2", "Neighbors of the same color", 2))):
        left = MARGIN + panel * 390
        fig.text(left, 86, name, bold=True)
        fig.text(left + 48, 86, note, color="mute")
        used = {(4, 5 - distance), (4 - distance, 5), (4 - distance, 5 - distance)}
        for row in range(6):
            for col in range(11):
                x, y = left + col * step, 98 + row * step
                coded = row < 4 or (row == 4 and col < 5)
                fig.tile(x, y, size, 0.55 if (row, col) in used else 0.0, empty=not coded)
                letter = ("RG", "GB")[row % 2][col % 2]
                fig.text(x + size / 2, y + 18, letter, size=12, anchor="middle",
                         color="ink" if (row, col) in used | {(4, 5)} else "mute", bold=(row, col) in used)
        fig.outline(left + 5 * step, 98 + 4 * step, size, size)
    fig.save()


@figure
def sign_folds():
    fig = Figure("sign_folds", 366, "zigzag and signmag move the sign out of the way",
                 "Differences as 8 bits, highest bit first. Blue bits are set.",
                 "The bits of positive and negative differences. In two's complement the high bits of negative values "
                 "are set. zigzag and signmag clear them. For multiples of 16 signmag also keeps the low bits clear.")
    size, step = 15, 17
    lefts = [94, 330, 566]
    for x, name in zip(lefts, ("two's complement", "zigzag", "signmag")):
        fig.text(x, 84, name, bold=True)
    y = 98
    for title, group in (("Small differences", [1, -1, 2, -3]),
                         ("Multiples of 16, as in data converted from a smaller type", [16, -16, 32, -48])):
        fig.text(MARGIN, y + 12, title, size=12, color="mute")
        y += 22
        plain = np.array(group, dtype=np.int8).view(np.uint8)
        columns = [plain, filters.zigzag(plain), filters.signmag(plain)]
        for r, value in enumerate(group):
            fig.text(MARGIN + 34, y + 13, value, anchor="end")
            for x, stored in zip(lefts, columns):
                for k in range(8):
                    fig.tile(x + k * step, y, size, 0.9 if int(stored[r]) >> (7 - k) & 1 else 0.0)
                fig.text(x + 8 * step + 8, y + 13, int(stored[r]), size=12, color="mute")
            y += step + 3
        for x, stored in zip(lefts, columns):
            used = int(np.bitwise_or.reduce(stored)).bit_count()
            fig.text(x, y + 14, f"{used} bits in use", size=12, bold=True)
        y += 32
    fig.save()


@figure
def hilbert():
    fig = Figure("hilbert", 330, "hilbert keeps neighbors together",
                 "The order in which the pixels of a tile are stored.",
                 "Pixels in row order and along a Hilbert curve. Eight pixels in a row span the whole width, along the "
                 "curve they form a compact block.")
    size, step = 22, 24
    orders = (("Row by row", [(c, r) for r in range(8) for c in range(8)]),
              ("Along the curve", filters.hilbert_curve(8, 8)))
    for panel, (name, order) in enumerate(orders):
        left = MARGIN + panel * 232
        fig.text(left, 84, name, bold=True)
        for i, (col, row) in enumerate(order):
            fig.tile(left + col * step, 96 + row * step, size, 0.45 if 16 <= i < 24 else 0.0)
        centres = [(left + c * step + size / 2, 96 + r * step + size / 2) for c, r in order]
        if panel == 0:
            for r in range(8):
                fig.polyline(centres[r * 8:r * 8 + 8], "mute", 1.5)
        else:
            fig.polyline(centres, "mute", 1.5)
    groups = [np.array(order[16:24]) for _, order in orders]
    spans = [g.max(axis=0) - g.min(axis=0) + 1 for g in groups]
    fig.lines(MARGIN + 474, 112, ["Blue: one group of 8 pixels,", "which planepack stores together."])
    fig.lines(MARGIN + 474, 166, [f"In rows it is {spans[0][0]} pixels wide.",
                                  f"Along the curve it covers {spans[1][0]} x {spans[1][1]} pixels,",
                                  "which are more alike."])
    fig.caption("Drawn with a tile of 8 x 8 pixels. The filter uses tiles of 64 x 64.")
    fig.save()


@figure
def planepack():
    fig = Figure("planepack", 366, "planepack stores only the bits that are used",
                 "The values are stored bit by bit, in groups of 8.",
                 "A group of 8 values that need 3 bits stores 3 bytes instead of 8. Other groups need more or fewer.")
    group = np.array([3, 0, 5, 1, 2, 4, 0, 1], dtype=np.uint8)
    size, step, top = 22, 24, 122
    needed = int(filters.classes(group)[0])
    fig.text(74, 88, "One group", bold=True)
    for e, value in enumerate(group):
        fig.text(74 + e * step + size / 2, top - 8, value, size=12, anchor="middle")
    for k in range(8):
        y = top + (7 - k) * step
        fig.text(66, y + 16, f"bit {k}", size=12, color="mute", anchor="end")
        for e, value in enumerate(group):
            fig.tile(74 + e * step, y, size, 0.9 if int(value) >> k & 1 else 0.0, empty=k >= needed)
    fig.text(74 + 8 * step + 6, top + 6 * step + 16, f"{needed} bytes", size=12, bold=True)
    fig.text(74 + 8 * step + 6, top + 2 * step + 16, "left out", size=12, color="mute")

    # Groups of the render with differences of all sizes.
    width = 1920
    chunk = read_render(np.uint8)[1][:270].reshape(-1).copy()
    classes = filters.classes(filters.hilbert(filters.zigzag(filters.med(chunk, width)), width))
    count = 14
    spread = [len(set(classes[i:i + count].tolist())) for i in range(classes.size - count)]
    shown = classes[int(np.argmax(spread)):][:count]
    left = 440
    fig.text(left, 88, f"{count} groups of the example render", bold=True)
    for g, c in enumerate(shown):
        for k in range(8):
            fig.tile(left + g * step, top + (7 - k) * step, size, 0.55, empty=k >= c)
        fig.text(left + g * step + size / 2, top - 8, int(c), size=12, anchor="middle")
    fig.text(left - 8, top - 8, "bits", size=12, color="mute", anchor="end")
    stored = count + int(shown.sum())
    fig.text(left, top + 8 * step + 14,
             f"{count * 8} bytes become {stored}: {count} for the bit counts and {int(shown.sum())} for the bits",
             size=12)
    fig.caption("A byte per group holds its number of bits. The bytes of each bit are stored one after the other for "
                "the whole chunk.")
    fig.save()


@figure
def converted_floats():
    fig = Figure("converted_floats", 306, "Floats that were converted from a smaller type",
                 "Bits needed for the step from one possible value to the next, on average.",
                 "With fmap a single step of the original type needs many bits. q255, q65535 and f2h reduce it to one.")
    with np.errstate(all="ignore"):
        halves = np.arange(0x0400, 0x3C01, dtype=np.uint16).view(np.float16).astype(np.float32)
    levels8 = np.arange(1, 256, dtype=np.float32) * (np.float32(1) / np.float32(255))
    levels16 = np.arange(1, 65536, dtype=np.float32) * (np.float32(1) / np.float32(65535))
    rows = [("uint8 read as float16", levels8.astype(np.float16), "q255"), ("uint8 read as float32", levels8, "q255"),
            ("uint16 read as float32", levels16, "q65535"), ("float16 read as float32", halves, "f2h")]
    left, scale = 270, 22
    for r, (name, values, head) in enumerate(rows):
        y = 78 + r * 50
        fig.text(MARGIN, y + 23, name)
        for i, filter_name in enumerate(("fmap", head)):
            steps = filters.delta(getattr(filters, filter_name)(filters.bits_of(values)))[1:]
            mean = np.mean([int(s).bit_length() for s in steps[:: max(1, steps.size // 4096)]])
            by = y + i * 19
            fig.bar(left, by, mean * scale, color="hot" if i else "bar")
            unit = "bit" if round(mean, 1) == 1 else "bits"
            fig.text(left + mean * scale + 8, by + 12, f"{mean:.1f} {unit}".replace(".0", ""), size=12, bold=bool(i))
            fig.text(left - 10, by + 12, filter_name, size=12, color="mute", anchor="end")
    fig.caption("Blue: the filter that is used if all sampled values of the chunk fit.")
    fig.save()


@figure
def neighbor_deltas():
    fig = Figure("neighbor_deltas", 270, "delta and xordelta store the change to the left neighbor",
                 "16-bit IDs in hexadecimal. A stronger blue means more bits are set.",
                 "delta subtracts the neighbor on the left, which sets many bits if the value falls. xordelta only "
                 "sets the bits that changed.")
    values = np.array([0x0110, 0x0100, 0x0110, 0x0500, 0x0500, 0x0400], dtype=np.uint16)
    for r, (name, row) in enumerate((("Values", values), ("delta", filters.delta(values)),
                                     ("xordelta", filters.xordelta(values)))):
        y = 78 + r * 50
        fig.text(MARGIN, y + 23, name, bold=r > 0)
        for i, value in enumerate(row):
            count = int(value).bit_count()
            fig.tile(110 + i * 84, y, 36, 0.0 if r == 0 else count / 14, width=78)
            fig.text(110 + i * 84 + 39, y + 23, f"{int(value):04X}", anchor="middle", mono=True)
        if r > 0:
            total = sum(int(v).bit_count() for v in row[1:])
            fig.text(110 + 6 * 84 + 8, y + 23, f"{total} bits set", size=12, color="mute")
    fig.caption("The first value is stored as it is and not counted.")
    fig.save()


@figure
def shuffles():
    fig = Figure("shuffles", 304, "shuffle groups the bytes, bytedelta takes their differences",
                 "Four uint32 values, 1000, 1003, 1001 and 1010, with their bytes in hexadecimal.",
                 "shuffle stores the first byte of all values, then the second and so on. bytedelta then stores the "
                 "difference to the byte before it within each of these groups.")
    values = np.array([1000, 1003, 1001, 1010], dtype=np.uint32)
    shuffled = filters.shuffle(values)
    rows = [("Values", values, [str(v) for v in values]),
            ("shuffle", shuffled, [f"byte {i} of all" for i in range(4)]),
            ("bytedelta", filters.bytedelta(shuffled), None)]
    size, step = 34, 37
    y = 92
    for r, (name, data, labels) in enumerate(rows):
        fig.text(MARGIN, y + 22, name, bold=r > 0)
        for i, byte in enumerate(data.view(np.uint8)):
            x = 110 + i * step + (i // 4) * 14
            fig.tile(x, y, size, 0.5 if byte else 0.0)
            fig.text(x + size / 2, y + 22, f"{byte:02X}", size=12, anchor="middle", mono=True)
        for i, label in enumerate(labels or []):
            fig.text(110 + i * (4 * step + 14) + 2 * step - 2, y - 7, label, size=12, color="mute", anchor="middle")
        y += 66
    fig.caption("Blue: bytes that are not zero. bitshuffle does the same as shuffle with the bits instead of the bytes.")
    fig.save()


@figure
def filter_stages():
    import zstandard

    compressor = zstandard.ZstdCompressor(level=3)

    def compressed(data):
        data = data.view(np.uint8)
        return sum(min(len(compressor.compress(data[i:i + 32768].tobytes())), 32768)
                   for i in range(0, data.size, 32768))

    stages = ["fmap", "med", "zigzag", "hilbert", "planepack"]
    sizes = np.zeros(len(stages) + 1)
    original = 0
    for channel in read_render(np.float16):
        width = channel.shape[1]
        values = filters.bits_of(channel).reshape(-1)
        step = (1 << 20) // values.itemsize // width * width
        for start in range(0, values.size, step):
            chunk = values[start:start + step].copy()
            original += chunk.nbytes
            sizes[0] += compressed(chunk)
            for i, stage in enumerate(stages):
                chunk = getattr(filters, stage)(chunk, width)
                sizes[i + 1] += compressed(chunk)
    fig = Figure("filter_stages", 266, "What the filters add up to",
                 "Size of the example render after zstd, as a share of the original. Shorter is better.",
                 "; ".join(f"{name} {size / original:.1%}" for name, size in zip(["zstd only"] + stages, sizes)))
    for i, name in enumerate(["zstd only"] + [f"+ {stage}" for stage in stages]):
        y = 76 + i * 25
        share = sizes[i] / original
        last = i == len(stages)
        fig.text(MARGIN, y + 12, name)
        fig.bar(130, y, share * 1300, color="hot" if last else "bar")
        fig.text(130 + share * 1300 + 8, y + 12, f"{share:.1%}", size=12, bold=last)
    fig.caption("The R, G and B channels as float16, computed on the cpu with zstd level 3 in blocks of 32 KB.")
    fig.save()


# ##########################################################################
# Compressing and decompressing
# ##########################################################################

@figure
def layout():
    fig = Figure("layout", 300, "How an image is split up",
                 "Each channel is split into chunks, and each chunk into blocks.",
                 "An image consists of channels, a channel of chunks and a chunk of blocks.")
    top = 100
    for i, name in enumerate("RGB"):
        x, y = MARGIN + 44 - i * 22, top + i * 22
        fig.rect(x, y, 130, 96, fill="bg", stroke="bar", radius=4)
        fig.rect(x, y, 130, 96, fill="hot" if i == 2 else "line", opacity=0.22 if i == 2 else 0.6, radius=4)
        fig.text(x + 10, y + 18, name, bold=True)
    fig.text(MARGIN, 88, "Image", bold=True)
    fig.arrow(206, 172, 242, 172)
    fig.text(262, 88, "Channel", bold=True)
    for i in range(6):
        fig.tile(262, top + i * 24, 21, 0.5 if i == 2 else 0.12, width=170)
    fig.arrow(446, 172, 482, 172)
    fig.text(502, 88, "Chunk", bold=True)
    for i in range(32):
        fig.tile(502 + i % 8 * 34, top + i // 8 * 36, 32, 0.5 if i == 12 else 0.12)
    fig.lines(MARGIN, 270, ["One per name, e.g. R"], size=12, color="mute")
    fig.lines(262, 270, ["You read and modify chunks"], size=12, color="mute")
    fig.lines(502, 270, ["Blocks are compressed in parallel"], size=12, color="mute")
    fig.save()


@figure
def cpu_codecs():
    # All 50 channels of the render as float16 (207 MB), created with Image(...) and the default level. The times are
    # the median of 10 runs on an Intel i7-1255U.
    results = [("blosclz", 13.97, 83), ("lz4", 12.81, 55), ("lz4hc", 12.30, 424), ("zstd", 11.32, 170)]
    fig = Figure("cpu_codecs", 208, "The cpu codecs on the example render",
                 "All 50 channels, which are 207 MB uncompressed. Shorter is better.",
                 "; ".join(f"{name}: {size:.1f} MB in {time} ms" for name, size, time in results))
    fig.text(110, 82, "Compressed size", size=12, color="mute")
    fig.text(470, 82, "Time to compress", size=12, color="mute")
    for i, (name, size, time) in enumerate(results):
        y = 92 + i * 25
        fig.text(MARGIN, y + 12, name)
        fig.bar(110, y, size * 18)
        fig.text(110 + size * 18 + 8, y + 12, f"{size:.1f} MB", size=12, bold=True)
        fig.bar(470, y, time * 0.55)
        fig.text(470 + time * 0.55 + 8, y + 12, f"{time} ms", size=12, bold=True)
    fig.save()


@figure
def color_prediction():
    row, first = 436, 1420
    red, green, blue = (channel[row, first:first + 9].astype(int) for channel in read_render(np.uint8))
    fig = Figure("color_prediction", 328, "cross_channel stores colors as differences",
                 "Nine neighboring pixels of the example render as uint8.",
                 "The channels R and B are stored as their difference to G, which needs smaller numbers.")
    for panel, rows in enumerate(((("R", red), ("G", green), ("B", blue)),
                                  (("R - G", red - green), ("G", green), ("B - G", blue - green)))):
        y0 = 82 + panel * 110
        fig.text(MARGIN, y0 + 18, "Pixels" if panel == 0 else "Stored", bold=True)
        for r, (name, values) in enumerate(rows):
            y = y0 + r * 33
            fig.text(166, y + 20, name, anchor="end")
            for i, value in enumerate(values):
                fig.tile(180 + i * 64, y, 29, 0.08 + 0.62 * min(1.0, abs(value) / 120), width=60)
                fig.text(180 + i * 64 + 30, y + 20, value, anchor="middle", size=12)
    fig.caption("Every chunk is only predicted if that is estimated to be smaller.")
    fig.save()


@figure
def read_modes():
    fig = Figure("read_modes", 282, "What each kind of read decompresses",
                 "Blue chunks are decompressed, gray ones are left alone.",
                 "Reading the image decompresses all chunks, a channel those of one channel, a region those that "
                 "overlap it, a chunk only itself, and a scale those of a stored level.")
    modes = [("Everything", "get_decompressed()"), ("One channel", 'image["R"]'), ("A region", "region="),
             ("A chunk", "get_chunk()"), ("A scale", "scale=4")]
    for m, (name, call) in enumerate(modes):
        left = MARGIN + m * 156
        fig.text(left, 88, name, bold=True)
        fig.text(left, 236, call, size=12, color="mute", mono=True)
        width = 62 if m == 4 else 94
        for c in range(3):
            x, y = left + 32 - c * 16, 100 + c * 16
            fig.rect(x - 2, y - 2, width + 4, 84, fill="bg", radius=3)
            for row in range(8):
                hot = (m == 0 or (m == 1 and c == 2) or (m == 2 and row in (3, 4))
                       or (m == 3 and c == 2 and row == 5))
                fig.tile(x, y + row * 10, 9, 0.6 if hot else 0.0, width=width)
            if m == 2 and c == 2:
                fig.outline(x + 36, y + 33, 34, 13)
        for c in range(3 if m == 4 else 0):
            x, y = left + 116 - c * 6, 168 + c * 6
            fig.rect(x - 2, y - 2, 22, 28, fill="bg", radius=3)
            fig.tile(x, y, 24, 0.6, width=18)
    fig.caption("The scale is read from a stored level. A region of a level only decompresses the chunks it overlaps.")
    fig.save()


@figure
def tiles():
    fig = Figure("tiles", 300, "Tiles make reading a region cheaper",
                 "The same image split into 32 chunks of the same size. The outlined region is read.",
                 "With whole scanlines 12 of 32 chunks are decompressed for the region, with tiles 4 of 32.")
    width, height, x0, y0, side = 360, 160, 100, 50, 60
    for panel, (name, tile_width, tile_height) in enumerate((("Whole scanlines", 320, 5), ("Tiles", 40, 40))):
        left = MARGIN + panel * 400
        fig.text(left, 86, name, bold=True)
        touched = 0
        for y in range(0, height, tile_height):
            for x in range(0, 320, tile_width):
                hit = x < x0 + side and x + tile_width > x0 and y < y0 + side and y + tile_height > y0
                touched += hit
                fig.tile(left + x * width / 320, 98 + y, tile_height - 1, 0.55 if hit else 0.0,
                         width=tile_width * width / 320 - 1)
        fig.outline(left + x0 * width / 320, 98 + y0, side * width / 320, side)
        fig.text(left, 98 + height + 20, f"{touched} of 32 chunks are decompressed", size=12)
    fig.save()


@figure
def levels():
    width, height = 8192, 4096
    fig = Figure("levels", 356, "Levels are smaller copies for zooming out",
                 f"The copies stored for an image of {width} x {height} pixels.",
                 "Sparse levels store every second power of two, full levels every one, down to at most 256 pixels.")
    for r, (name, step) in enumerate((("Levels.sparse", 2), ("Levels.full", 1))):
        y = 80 + r * 132
        shifts = []
        shift = step
        top = 0
        while max((width - 1 >> top) + 1, (height - 1 >> top) + 1) > 256:
            top += 1
        while shift <= top:
            shifts.append(shift)
            shift += step
        extra = sum(4.0 ** -s for s in shifts)
        fig.text(MARGIN, y + 14, name, bold=True)
        fig.text(MARGIN, y + 34, f"{extra:.0%} more pixels", size=12, color="mute")
        fig.tile(160, y, 100, 0.0, width=200)
        fig.text(170, y + 20, f"{width} x {height}", size=12)
        x = 376
        for s in shifts:
            w, h = 200 / 2 ** s, 100 / 2 ** s
            fig.tile(x, y, h, 0.6, width=w)
            fig.text(x, y + max(h, 12) + 16, f"scale {2 ** s}", size=12, color="mute")
            x += max(w, 56) + 14
    fig.caption("Reading at a scale without its level is computed from the next larger one.")
    fig.save()


# ##########################################################################
# GPU
# ##########################################################################

@figure
def gpu_memory():
    fig = Figure("gpu_memory", 356, "Compressed chunks stay in gpu memory",
                 "The path of the pixels through a gpu codec. Blue steps run on the gpu.",
                 "Pixels are copied to the gpu, filtered and compressed there. The compressed chunks stay in gpu "
                 "memory until they are decompressed into host or gpu memory.")
    fig.rect(MARGIN, 76, 156, 238, fill=None, stroke="bar", radius=8)
    fig.text(MARGIN + 12, 98, "Host memory", size=12, color="mute")
    fig.rect(232, 76, 548, 238, fill=None, stroke="bar", radius=8)
    fig.text(244, 98, "GPU memory", size=12, color="mute")
    fig.box(MARGIN + 16, 116, 124, 54, "Pixels", "NumPy, a file")
    fig.box(MARGIN + 16, 236, 124, 54, "Pixels", "NumPy array")
    fig.box(262, 116, 110, 54, "Filters", hot=True)
    fig.box(408, 116, 110, 54, "nvcomp", "compress", hot=True)
    fig.box(262, 236, 110, 54, "Filters", "backwards", hot=True)
    fig.box(408, 236, 110, 54, "nvcomp", "decompress", hot=True)
    fig.box(572, 166, 180, 74, "Compressed chunks", "the image you keep")
    fig.arrow(160, 143, 258, 143)
    fig.arrow(376, 143, 404, 143)
    fig.polyline([(518, 143), (662, 143)], "mute", 1.5)
    fig.arrow(662, 143, 662, 162)
    fig.polyline([(662, 240), (662, 263)], "mute", 1.5)
    fig.arrow(662, 263, 522, 263)
    fig.arrow(404, 263, 376, 263)
    fig.arrow(258, 263, 164, 263)
    fig.text(208, 134, "copy", size=12, color="mute", anchor="middle")
    fig.text(208, 254, "copy", size=12, color="mute", anchor="middle")
    fig.caption("Arrays that are in gpu memory already, like those of CuPy or PyTorch, skip both copies.")
    fig.save()


@figure
def gpu_copies():
    fig = Figure("gpu_copies", 282, "Where your array lives decides how it is copied",
                 "The way to the gpu. Decompressing takes the same way back.",
                 "Normal host memory is copied to a staging buffer first. Page-locked memory is transferred directly. "
                 "Arrays on the gpu need no transfer.")
    fig.line(560, 74, 560, 250, "bar")
    fig.text(552, 84, "host", size=12, color="mute", anchor="end")
    fig.text(568, 84, "gpu", size=12, color="mute")
    rows = [("Normal memory", "NumPy, std::vector"), ("Page-locked memory", "cudaMallocHost"),
            ("GPU memory", "CuPy, PyTorch")]
    for r, (name, example) in enumerate(rows):
        y = 94 + r * 54
        fig.text(MARGIN, y + 16, name, bold=True)
        fig.text(MARGIN, y + 33, example, size=12, color="mute")
        fig.box(620, y, 150, 40, "Filters", hot=True)
        if r == 0:
            fig.box(190, y, 110, 40, "Your array")
            fig.box(370, y, 150, 40, "Staging buffer")
            fig.arrow(304, y + 20, 366, y + 20)
            fig.arrow(524, y + 20, 616, y + 20)
        elif r == 1:
            fig.box(370, y, 150, 40, "Your array")
            fig.arrow(524, y + 20, 616, y + 20)
        else:
            fig.rect(570, y, 38, 40, radius=6)
            fig.text(589, y + 25, "array", size=11, anchor="middle")
            fig.arrow(610, y + 20, 619, y + 20)
    fig.save()


@figure
def gpu_fallback():
    fig = Figure("gpu_fallback", 372, "What happens without a usable gpu",
                 "All of these have to hold for a gpu codec to run on the gpu. Otherwise its cpu codec is used.",
                 "The gpu is used if the package has gpu support, the libraries load, the driver is new enough and "
                 "there is a device. Otherwise zstd_gpu, deflate_gpu and gdeflate_gpu fall back to zstd and lz4_gpu, "
                 "snappy_gpu and cascaded_gpu to lz4.")
    steps = [("Package", "-cu12 or -cu13"), ("Libraries", "CUDA and nvcomp"), ("Driver", "new enough"),
             ("Device", "at least one")]
    for i, (name, note) in enumerate(steps):
        x = MARGIN + i * 152
        fig.box(x, 78, 126, 54, name, note)
        fig.arrow(x + 128, 105, x + 150, 105)
        fig.line(x + 63, 132, x + 63, 164, "mute", 1.5)
    fig.box(MARGIN + 4 * 152, 78, 152, 54, "GPU", "the codec you chose", hot=True)
    fig.line(MARGIN + 63, 164, MARGIN + 3 * 152 + 63, 164, "mute", 1.5)
    fig.arrow(MARGIN + 291, 164, MARGIN + 291, 194)
    fig.text(MARGIN + 301, 184, "one is missing", size=12, color="mute")
    for g, (targets, fallback) in enumerate(((("zstd_gpu", "deflate_gpu", "gdeflate_gpu"), "zstd"),
                                             (("lz4_gpu", "snappy_gpu", "cascaded_gpu"), "lz4"))):
        left = MARGIN + g * 390
        for i, codec in enumerate(targets):
            y = 204 + i * 40
            fig.tile(left, y, 32, 0.0, width=130)
            fig.text(left + 65, y + 21, codec, anchor="middle")
            fig.line(left + 134, y + 16, left + 186, y + 16, "mute", 1.5)
        fig.line(left + 186, 220, left + 186, 300, "mute", 1.5)
        fig.arrow(left + 186, 260, left + 224, 260)
        fig.box(left + 230, 234, 130, 52, fallback, "on the cpu")
    fig.caption("The result is the same either way. Only the speed and the compressed size differ.")
    fig.save()


@figure
def gpu_lanes():
    fig = Figure("gpu_lanes", 300, "Two lanes keep the gpu busy",
                 "Four batches over time. While one is copied, the kernels of the other run.",
                 "With one lane the copies and kernels of four batches run one after another. With two lanes they "
                 "overlap, which takes less time.")
    copy, kernel, scale, left = 1.0, 1.4, 62, 110

    def draw(x, y, start, length, hot, label):
        fig.rect(left + start * scale, y, length * scale - 2, 28, fill="hot" if hot else "bar",
                 opacity=0.75 if hot else 0.55, radius=3)
        fig.text(left + (start + length / 2) * scale - 1, y + 19, label, size=12, anchor="middle")

    fig.text(MARGIN, 90, "lanes = 1", bold=True)
    time = 0.0
    for b in range(4):
        draw(0, 72, time, copy, False, b + 1)
        draw(0, 72, time + copy, kernel, True, b + 1)
        time += copy + kernel
    fig.line(left + time * scale, 68, left + time * scale, 104, "ink", 1.5)

    fig.text(MARGIN, 158, "lanes = 2", bold=True)
    free = [0.0, 0.0]
    bus = gpu = 0.0
    for b in range(4):
        lane = b % 2
        start = max(free[lane], bus)
        bus = start + copy
        run = max(bus, gpu)
        gpu = run + kernel
        free[lane] = gpu
        draw(0, 140 + lane * 34, start, copy, False, b + 1)
        draw(0, 140 + lane * 34, run, kernel, True, b + 1)
    fig.line(left + gpu * scale, 136, left + gpu * scale, 206, "ink", 1.5)
    fig.arrow(left, 226, left + 60, 226)
    fig.text(left + 70, 230, "time", size=12, color="mute")
    fig.rect(330, 217, 18, 14, fill="bar", opacity=0.55)
    fig.text(356, 229, "copy to the gpu", size=12)
    fig.rect(490, 217, 18, 14, fill="hot", opacity=0.75)
    fig.text(516, 229, "filters and codec", size=12)
    fig.caption("A sketch, the lengths are not measured. Each lane needs gpu memory of its own.")
    fig.save()


if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
