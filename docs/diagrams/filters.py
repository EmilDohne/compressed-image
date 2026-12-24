"""
The gpu filters in numpy, which the diagrams of the documentation are computed with.

Each function takes the unsigned integers of a chunk and returns what the forward pass of the filter of the same name
writes, see plugins/<name>/<name>_kernels.cu. `width` is the number of elements in a row. Run this file to check the
filters against the hashes in test/src/test_filter_digests.cpp.
"""

import pathlib
import re

import numpy as np

STRIP = 128
TILE = 64


def bits_of(values):
    """The bits of floating point values as unsigned integers."""
    values = np.asarray(values)
    return values.view(f"u{values.dtype.itemsize}")


def _bit_count(u):
    return u.dtype.itemsize * 8


def _one(u, shift=0):
    return u.dtype.type(1 << shift)


def _to_float32(u):
    return u.view(f"f{u.dtype.itemsize}").astype(np.float32)


# ##########################################################################
# Elementwise filters
# ##########################################################################

def fmap(u, width=0):
    sign = _one(u, _bit_count(u) - 1)
    return np.where(u & sign, ~u, u | sign)


def f2h(u, width=0):
    with np.errstate(over="ignore", invalid="ignore"):
        half = u.view(np.float32).astype(np.float16).view(np.uint16)
    # A NaN is converted by hand, as numpy does not have to keep its payload.
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    half = np.where(nan, ((u >> 16) & 0x8000) | 0x7C00 | ((u >> 13) & 0x3FF), half).astype(np.uint32)
    found = _widen(half) == u
    low = u & 0xFFFF
    unordered = np.where(low & 0x8000, low & 0x7FFF, ~low & 0xFFFF)
    ordered = np.where(half & 0x8000, ~half & 0xFFFF, half | 0x8000)
    out = np.where((u >> 16) == 1, _widen(unordered), u)
    return np.where(found, 0x10000 | ordered, out).astype(np.uint32)


def _widen(half):
    """The bits of a 16-bit float to those of the same 32-bit float."""
    out = half.astype(np.uint16).view(np.float16).astype(np.float32).view(np.uint32)
    special = (half & 0x7C00) == 0x7C00
    return np.where(special, ((half & 0x8000) << 16) | 0x7F800000 | ((half & 0x3FF) << 13), out).astype(np.uint32)


def _exchange_levels(u, n):
    limit = 255 if u.dtype.itemsize == 2 else n
    k = np.arange(limit + 1, dtype=np.float32)
    levels = bits_of((k * (np.float32(1) / np.float32(n))).astype(f"f{u.dtype.itemsize}"))
    out = u.copy()
    code = (u >= 1) & (u <= limit)
    out[code] = levels[u[code]]
    at = np.clip(np.searchsorted(levels, u), 1, limit)
    level = levels[at] == u
    out[level] = at[level].astype(u.dtype)
    return out


def q255(u, width=0):
    return _exchange_levels(u, 255)


def q65535(u, width=0):
    return _exchange_levels(u, 65535)


def zigzag(u, width=0):
    sign = u >> (_bit_count(u) - 1)
    return (u << _one(u)) ^ (_one(u) - _one(u) - sign)


def signmag(u, width=0):
    negative = (u >> (_bit_count(u) - 1)).astype(bool)
    magnitude = np.where(negative, _one(u) - _one(u) - u, u)
    return (magnitude << _one(u)) | negative.astype(u.dtype)


# ##########################################################################
# Differences
# ##########################################################################

def delta(u, width=0):
    out = u.copy()
    out[1:] -= u[:-1]
    return out


def xordelta(u, width=0):
    out = u.copy()
    out[1:] ^= u[:-1]
    return out


def bytedelta(u, width=0):
    lanes = u.view(np.uint8).reshape(u.dtype.itemsize, -1)
    out = lanes.copy()
    out[:, 1:] -= lanes[:, :-1]
    return out.reshape(-1).view(u.dtype)


def med_prediction(u, width, stride=1):
    """What `med` (stride 1) or `med2` (stride 2) expects each element to be."""
    i = np.arange(u.size)
    row, col = i // width // stride, i % width // stride
    zero = np.zeros_like(u)

    def neighbor(offset, exists):
        out = zero.copy()
        out[exists] = u[i[exists] - offset]
        return out

    w = neighbor(stride, col > 0)
    n = neighbor(stride * width, row > 0)
    nw = neighbor(stride * width + stride, (row > 0) & (col > 0))
    low, high = np.minimum(w, n), np.maximum(w, n)
    out = np.where(nw >= high, low, np.where(nw <= low, high, w + n - nw))
    first = col % STRIP == 0
    out = np.where(first, n, out)
    return np.where(row == 0, np.where(first, zero, w), out)


def med(u, width):
    return u - med_prediction(u, width)


def med2(u, width):
    return u - med_prediction(u, width, 2)


# ##########################################################################
# Reordering
# ##########################################################################

def shuffle(u, width=0):
    return u.view(np.uint8).reshape(-1, u.dtype.itemsize).T.reshape(-1).copy().view(u.dtype)


def bitshuffle(u, width=0):
    full = u.size // 32 * 32
    planes = [np.packbits(((u[:full] >> _one(u) * k) & _one(u)).astype(np.uint8), bitorder="little")
              for k in range(_bit_count(u))]
    return np.concatenate([np.concatenate(planes), u[full:].view(np.uint8)]).view(u.dtype)


def _sign(v):
    return (v > 0) - (v < 0)


def _curve(x, y, ax, ay, bx, by):
    width, height = abs(ax + ay), abs(bx + by)
    dax, day, dbx, dby = _sign(ax), _sign(ay), _sign(bx), _sign(by)
    if height == 1:
        yield from ((x + dax * i, y + day * i) for i in range(width))
        return
    if width == 1:
        yield from ((x + dbx * i, y + dby * i) for i in range(height))
        return
    ax2, ay2, bx2, by2 = ax >> 1, ay >> 1, bx >> 1, by >> 1
    if 2 * width > 3 * height:
        if abs(ax2 + ay2) % 2 and width > 2:
            ax2, ay2 = ax2 + dax, ay2 + day
        yield from _curve(x, y, ax2, ay2, bx, by)
        yield from _curve(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
        return
    if abs(bx2 + by2) % 2 and height > 2:
        bx2, by2 = bx2 + dbx, by2 + dby
    yield from _curve(x, y, bx2, by2, ax2, ay2)
    yield from _curve(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
    yield from _curve(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2))


def hilbert_curve(width, height):
    """The (column, row) of each position along the curve through a tile."""
    if width >= height:
        return list(_curve(0, 0, width, 0, 0, height))
    return list(_curve(0, 0, 0, height, width, 0))


def _pieces(n):
    count = max(1, n // TILE)
    return [(i * TILE, n if i + 1 == count else (i + 1) * TILE) for i in range(count)]


def hilbert(u, width):
    rows = u.size // width
    if rows < 2:
        return u.copy()
    order = []
    curves = {}
    for top, bottom in _pieces(rows):
        for left, right in _pieces(width):
            shape = right - left, bottom - top
            if shape not in curves:
                curves[shape] = np.array(hilbert_curve(*shape))
            order.append((curves[shape][:, 1] + top) * width + curves[shape][:, 0] + left)
    order.append(np.arange(rows * width, u.size))
    return u[np.concatenate(order)]


# ##########################################################################
# Packing
# ##########################################################################

def classes(u):
    """The number of bit planes that each group of 8 elements needs."""
    used = np.bitwise_or.reduce(u[:u.size // 8 * 8].reshape(-1, 8), axis=1)
    return np.array([int(v).bit_length() for v in used], dtype=np.uint8)


def planepack(u, width=0):
    groups = u[:u.size // 8 * 8].reshape(-1, 8)
    needed = classes(u)
    parts = [needed]
    for k in range(_bit_count(u)):
        used = groups[needed > k]
        parts.append(np.packbits(((used >> _one(u) * k) & _one(u)).astype(np.uint8), axis=1, bitorder="little")[:, 0])
    parts.append(u[groups.size:].view(np.uint8))
    out = np.concatenate(parts)
    out = np.pad(out, (0, -out.size % u.dtype.itemsize))
    return out if out.size < u.nbytes else u.view(np.uint8)


# ##########################################################################
# The check
# ##########################################################################

def _digest_input(elements, width, typesize, state):
    values = []
    mask = (1 << 64) - 1
    for i in range(elements):
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        row = i // width
        value = 0x3F800000 if row % 7 == 3 else (i % width) * 37 + row * 11 + (state >> 61)
        if (state >> 40) % 97 == 0:
            value = state
        values.append(value & ((1 << (8 * typesize)) - 1))
    return np.array(values, dtype=f"u{typesize}"), state


def check():
    source = pathlib.Path(__file__).parents[2] / "test" / "src" / "test_filter_digests.cpp"
    expected = re.findall(r"\{\{filter::(\w+), (\d)\}, 0x([0-9a-f]+)ull\}", source.read_text(encoding="utf-8"))
    width = 130
    failed = 0
    for name, typesize, digest in expected:
        state = 0x9E3779B97F4A7C15
        actual = 0xCBF29CE484222325
        for elements in (width * 70, width * 3 + 7, width * 65):
            chunk, state = _digest_input(elements, width, int(typesize), state)
            for byte in globals()[name](chunk, width).tobytes():
                actual = ((actual ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
        if actual != int(digest, 16):
            print(f"{name} differs for elements of {typesize} bytes")
            failed += 1
    print(f"{len(expected) - failed} of {len(expected)} filters match")
    return failed == 0


if __name__ == "__main__":
    raise SystemExit(not check())
