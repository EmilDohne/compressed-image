import os, sys, time
import numpy as np
sys.path.insert(0, os.environ["LAB_LIFT_DIR"])
import lab_lift as L
from lab3 import pm_orig
from nvidia import nvcomp
import ctypes
sync = ctypes.CDLL(os.path.join(L.REPO, 'benchmark', 'ab', 'bin_current', 'cudart64_13.dll')).cudaDeviceSynchronize
view = sys.argv[1]
A, B, raw = [], [], 0
for m, u in L.channels(view):
    for c, const in L.chunks_of(m, u):
        if const: continue
        h = L.hilbert(L.fold(L.med(c), view))
        A.append(L.bitshuffle(h)); B.append(pm_orig(h, 8, "cls")); raw += h.size * h.dtype.itemsize
for blk in (65536, 32768, 16384):
  codec = nvcomp.Codec(algorithm="Zstd", uncomp_chunk_size=blk)
  for name, parts in (("default", A), ("split", B)):
    arr = nvcomp.as_array(np.concatenate(parts)).cuda()
    ts = []; td = []
    for _ in range(15):
        sync(); t = time.perf_counter(); e = codec.encode(arr); sync(); ts.append(time.perf_counter() - t)
        t = time.perf_counter(); dd = codec.decode(e); sync(); td.append(time.perf_counter() - t)
    print(f"{view} blk={blk} {name:8s} in={arr.buffer_size/1e6:7.1f} MB out={e.buffer_size/1e6:6.3f} MB enc={np.median(ts)*1e3:6.1f} ms dec={np.median(td)*1e3:5.1f} ms", flush=True)
