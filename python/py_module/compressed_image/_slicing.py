"""numpy-style slicing of Channel and Image: ``channel[y0:y1, x0:x1]``, ``image["R", y0:y1, x0:x1]``,
``image[["R", "G", "B"], y0:y1, x0:x1]`` (C, H, W). Only the chunks the slice touches are decompressed.

Semantics follow numpy basic indexing: slice bounds are clamped, negative indices count from the end, an integer drops
its axis and raises IndexError when out of range, steps (also negative) are applied to the decoded bounding box.
There is deliberately no ``__array__``: ``np.asarray(channel)`` must not silently decompress gigabytes.
"""
import operator

import numpy as np


def _axis(key, n):
    """(range of indices, drop axis) for one numpy basic-index key over an axis of length n."""
    if isinstance(key, slice):
        return range(*key.indices(n)), False
    i = operator.index(key)
    if not -n <= i < n:
        raise IndexError(f"index {i} is out of bounds for axis with size {n}")
    i %= n
    return range(i, i + 1), True


def _bbox(r):
    return (min(r), max(r) + 1) if len(r) else (0, 0)


def _pick(array, r, lo, axis):
    """Apply a range's step to the decoded bounding box starting at lo (no copy for step 1)."""
    if r.step == 1 or len(r) <= 1:
        return array
    return np.take(array, np.asarray(r) - lo, axis=axis)


def _yx(key, height, width):
    if not isinstance(key, tuple):
        key = (key,)
    if len(key) > 2:
        raise IndexError(f"too many indices: a channel is 2-dimensional, got {len(key)}")
    key = key + (slice(None),) * (2 - len(key))
    (ry, drop_y), (rx, drop_x) = _axis(key[0], height), _axis(key[1], width)
    (y0, y1), (x0, x1) = _bbox(ry), _bbox(rx)
    return ry, rx, drop_y, drop_x, (x0, y0, x1 - x0, y1 - y0)


def _finish(array, ry, rx, drop_y, drop_x, region):
    x0, y0 = region[0], region[1]
    array = _pick(_pick(array, ry, y0, -2), rx, x0, -1)
    index = tuple(0 if drop else slice(None) for drop in (drop_y, drop_x))
    return array[(Ellipsis,) + index]


def _channel_getitem(self, key):
    ry, rx, drop_y, drop_x, region = _yx(key, self.height, self.width)
    return _finish(self.get_decompressed(region=region), ry, rx, drop_y, drop_x, region)


def _channel_chunks(self):
    """(rows, columns) of a chunk: the decode unit, so ``dask.array.from_array(channel)`` aligns to it on its own."""
    if self.tile is not None:
        return (min(self.height, self.tile[1]), min(self.width, self.tile[0]))
    return (max(1, min(self.height, self.chunk_elems() // max(1, self.width))), self.width)


def install(channel_cls, image_cls):
    image_getitem = image_cls.__getitem__

    def _image_getitem(self, key):
        if not isinstance(key, tuple):
            return image_getitem(self, key)  # image["R"] / image[0] -> Channel, unchanged
        if len(key) > 3:
            raise IndexError(f"too many indices: an image is 3-dimensional (C, H, W), got {len(key)}")
        channels, rest = key[0], key[1:]
        drop_c = isinstance(channels, (str, int, np.integer))
        n = self.num_channels
        if isinstance(channels, slice):
            indices = list(range(*channels.indices(n)))
        else:
            names = [channels] if drop_c else list(channels)
            indices = [self.channel_index(c) if isinstance(c, str) else _axis(c, n)[0][0] for c in names]
        ry, rx, drop_y, drop_x, region = _yx(rest, self.height, self.width)
        planes = self.get_decompressed(region=region, channels=indices)
        array = np.stack(planes) if planes else np.empty((0, region[3], region[2]), image_getitem(self, 0).dtype)
        array = _finish(array, ry, rx, drop_y, drop_x, region)
        return array[0] if drop_c else array

    channel_cls.__getitem__ = _channel_getitem
    channel_cls.chunks = property(_channel_chunks)
    channel_cls.ndim = property(lambda self: 2)
    image_cls.__getitem__ = _image_getitem
    image_cls.ndim = property(lambda self: 3)
