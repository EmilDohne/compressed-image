"""A/B benchmark driver for the small corpus (see tools/make_bench_corpus.py).

    python tools/ab_bench.py run NAME [--filter RE] [--reps 5] [--env KEY=VALUE ...]
    python tools/ab_bench.py compare BASE CANDIDATE [--noise NOISE_RUN]

`run` executes the google-benchmark binary against benchmark/images_small and stores the JSON in
benchmark/ab/results/NAME.json. While it runs, system CPU utilisation (psutil) and GPU utilisation / VRAM
(nvidia-smi) are sampled every 100 ms and attributed to the benchmark whose result line was printed next;
stored in NAME.util.json. Note the iter_* benchmarks read (compress) the image before timing starts, so
their utilisation window includes that setup. `compare` prints a markdown table of median-time / size / memory deltas.
With --noise (an A/A re-run of BASE) the per-benchmark noise is shown and speed deltas inside 2x noise
are flagged as '~'.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmark" / "ab" / "results"
DEFAULT_EXE = ROOT / "bin-int" / "compressed-image" / "x64-release" / "benchmark" / "compressed_image_benchmark.exe"
PRESETS = {
    "CPU": r"(read_compressed|iter_chunked|iter_get_decompressed)<[a-z0-9_]+_(lz4|zstd)>",
    "GPU": r"(read_compressed|iter_chunked|iter_get_decompressed)<[a-z0-9_]+_(zstd_gpu|lz4_gpu|cascaded_gpu)>",
    "ALL": r"(read_compressed|iter_chunked|iter_get_decompressed)<",
    # Targeted (<= ~3 min): the default gpu codec on 1-, 2- and 3-filter pipelines, compress + decompress.
    "GPU_T": r"(read_compressed|iter_get_decompressed)<(float|uint16_t|uint32_t)_zstd_gpu>/",
    # CPU zstd reads at ~28 MB/s, so only its 512-wide reads are included; lz4 covers read + decompress.
    # In-memory construction (channel(span) / numpy), the path read() does not cover.
    "MEM_T": r"construct_mem<(float|uint16_t|uint32_t)_zstd_gpu>/",
    "CPU_T": r"(read_compressed|iter_get_decompressed)<(float|uint16_t)_lz4>/.*_(512|1024)x"
             r"|read_compressed<(float|uint16_t)_zstd>/.*_512x",
}
COUNTERS = ("compressed_bytes", "compression_ratio", "uncompressed_bytes", "mem_max_mb", "gpu_max_mb",
            "gpu_peak_mb", "gpu_resident_mb", "cpu_cores")


class Sampler:
    """Samples (time, cpu %, gpu %, vram MiB) every 100 ms on background threads."""

    def __init__(self):
        import psutil
        self.psutil = psutil
        self.cpu, self.gpu = [], []
        self.stop = threading.Event()
        self.smi = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,clocks.sm,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits", "-lms", "50"],
            stdout=subprocess.PIPE, text=True)
        self.threads = [threading.Thread(target=self._cpu, daemon=True), threading.Thread(target=self._gpu, daemon=True)]
        for t in self.threads:
            t.start()

    def _cpu(self):
        self.psutil.cpu_percent(None)
        while not self.stop.wait(0.1):
            self.cpu.append((time.monotonic(), self.psutil.cpu_percent(None)))

    def _gpu(self):
        for line in self.smi.stdout:
            # util %, vram MiB, sm clock MHz, temperature C, power W (clock/temp/power expose throttling)
            self.gpu.append((time.monotonic(), *(float(v) for v in line.split(",")[:5])))

    def close(self):
        self.stop.set()
        self.smi.terminate()

    def window(self, t0, t1):
        cpu = [c for t, c in self.cpu if t0 <= t <= t1]
        gpu = [g[1:] for g in self.gpu if t0 <= g[0] <= t1]
        return {
            "seconds": t1 - t0,
            "cpu_avg": statistics.fmean(cpu) if cpu else None,
            "cpu_max": max(cpu) if cpu else None,
            "gpu_avg": statistics.fmean(g[0] for g in gpu) if gpu else None,
            "gpu_max": max(g[0] for g in gpu) if gpu else None,
            "vram_max_mib": max(g[1] for g in gpu) if gpu else None,
            "sm_clock_avg": statistics.fmean(g[2] for g in gpu) if gpu else None,
            "temp_max": max(g[3] for g in gpu) if gpu else None,
            "power_avg": statistics.fmean(g[4] for g in gpu) if gpu else None,
        }


def estimate_seconds(pattern, reps):
    """Predict a run's wall time from any earlier result file that contains the same benchmarks.

    Per benchmark: reps x 3 timed iterations x median real time, plus (for iter_* benchmarks) one untimed
    read_compressed of the same image/type/codec as setup. Returns (seconds, matched, missing).
    """
    known = {}
    for path in RESULTS.glob("*.json"):
        if path.name.endswith(".util.json"):
            continue
        try:
            for name, row in load(path.stem).items():
                known.setdefault(name, statistics.median(row["times"]) / 1000.0)
        except (json.JSONDecodeError, KeyError):
            continue  # a run that is still being written
    regex = re.compile(pattern)
    total, matched = 0.0, 0
    for name, seconds in known.items():
        if not regex.search(name):
            continue
        matched += 1
        total += reps * 3 * seconds
        if name.startswith("iter_"):
            total += reps * known.get("read_compressed" + name[name.index("<"):], seconds)
    return total, matched


def run(args):
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.name}.json"
    pattern = PRESETS.get(args.filter, args.filter)
    predicted, matched = estimate_seconds(pattern, args.reps)
    if matched:
        print(f"estimate: {predicted:.0f} s for {matched} known benchmarks (budget {args.budget} s)")
        if predicted > args.budget and not args.force:
            sys.exit("estimate exceeds the budget - narrow the filter, lower --reps, or pass --force")
    else:
        print(f"estimate: unknown (no earlier results match); hard limit {args.budget} s")
    # Binaries that know COMPRESSED_BENCH_MARKERS bracket each timed loop with '@@begin' / '@@end' lines; the
    # utilisation windows are then the timed regions only (older binaries: the whole span between result lines).
    env = dict(os.environ, COMPRESSED_BENCH_IMAGES=str(ROOT / "benchmark" / "images_small"), COMPRESSED_BENCH_MARKERS="1")
    for kv in args.env:
        key, value = kv.split("=", 1)
        env[key] = value
    cmd = [str(args.exe), f"--benchmark_filter={pattern}",
           f"--benchmark_repetitions={args.reps}", "--benchmark_out_format=json", f"--benchmark_out={out}"]
    print(" ".join(cmd), flush=True)
    # cwd = exe dir so the staged plugins/nvcomp/cudart are found. The console reporter prints one line per
    # finished repetition; the samples between two lines belong to the benchmark on the second line.
    sampler = Sampler()
    util = {}
    proc = subprocess.Popen(cmd + ["--benchmark_color=false"], env=env, cwd=args.exe.parent,
                            stdout=subprocess.PIPE, text=True)
    last = started = time.monotonic()
    # Hard stop at 1.5x the budget (the estimate is approximate); a killed run leaves no usable JSON.
    # --force: a week, i.e. no limit (threading.Timer overflows on inf and above threading.TIMEOUT_MAX).
    killer = threading.Timer(args.budget * 1.5 if not args.force else 7 * 86400, proc.kill)
    killer.daemon = True
    killer.start()
    marked, begin = [], None
    for line in proc.stdout:
        now = time.monotonic()
        if line.startswith("@@begin"):
            begin = now
            continue
        if line.startswith("@@end"):
            marked.append(sampler.window(begin, now))
            continue
        token = line.split(" ", 1)[0]
        if "<" in token and token.rsplit("_", 1)[-1] not in ("mean", "median", "stddev", "cv"):
            util.setdefault(token, []).extend(marked or [sampler.window(last, now)])
            marked, last = [], now
    killer.cancel()
    sampler.close()
    print(f"took {time.monotonic() - started:.0f} s")
    if proc.wait() != 0:
        sys.exit(f"benchmark exited with {proc.returncode}")
    whole = sampler.window(float("-inf"), float("inf"))
    (RESULTS / f"{args.name}.util.json").write_text(json.dumps({"benchmarks": util, "run": whole}, indent=1))
    print(f"wrote {out}")
    print(f"run utilisation: cpu avg {whole['cpu_avg']:.0f}% (max {whole['cpu_max']:.0f}%), "
          f"gpu avg {whole['gpu_avg']:.0f}% (max {whole['gpu_max']:.0f}%), vram max {whole['vram_max_mib']:.0f} MiB")


def load(name):
    """name -> {benchmark: {"times": [...], counters...}} from per-repetition entries."""
    data = json.loads((RESULTS / f"{name}.json").read_text())
    rows, seen = {}, set()
    for b in data["benchmarks"]:
        if b.get("run_type") != "iteration":
            continue
        # The first repetition of each benchmark carries warm-up (CUDA/plugin init, first pool growth,
        # cold file cache) - measured at 2x the steady state - so it is dropped.
        if b["run_name"] not in seen:
            seen.add(b["run_name"])
            continue
        row = rows.setdefault(b["run_name"], {"times": []})
        row["times"].append(b["real_time"])
        for c in COUNTERS:
            if c in b:
                row.setdefault(c, []).append(b[c])
    return rows


def load_util(name):
    path = RESULTS / f"{name}.util.json"
    if not path.exists():
        return {}
    out = {}
    for bench, windows in json.loads(path.read_text())["benchmarks"].items():
        def avg(key):
            # Repetitions are printed together when a benchmark finishes, so one window usually covers all of
            # them (including warm-up); weight any non-empty windows by their duration.
            vals = [(w[key], w["seconds"]) for w in windows if w[key] is not None and w["seconds"] > 0]
            total = sum(sec for _, sec in vals)
            return sum(v * sec for v, sec in vals) / total if total else None
        out[bench] = (avg("cpu_avg"), avg("gpu_avg"))
    return out


def fmt_util(u):
    return "" if not u or u[0] is None else f"{u[0]:.0f}/{u[1]:.0f}" if u[1] is not None else f"{u[0]:.0f}/-"


def median(row, key):
    values = row.get(key)
    return statistics.median(values) if values else None


def pct(a, b):
    return 100.0 * (b - a) / a if a else 0.0


def compare(args):
    base, cand = load(args.base), load(args.candidate)
    noise = load(args.noise) if args.noise else None
    ubase, ucand = load_util(args.base), load_util(args.candidate)
    print(f"\n### {args.candidate} vs {args.base}\n")
    print("| benchmark | base ms | cand ms | Δ time | noise | Δ bytes | host peak MB (Δ) | vram peak MB (Δ) "
          "| cpu/gpu % base | cpu/gpu % cand |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    speed, ratios, bytes_changed, faster, slower = [], [], 0, 0, 0
    groups, mem_groups = {}, {}
    for name in sorted(base.keys() & cand.keys()):
        b, c = base[name], cand[name]
        tb, tc = median(b, "times"), median(c, "times")
        dt = pct(tb, tc)
        n = abs(pct(tb, median(noise[name], "times"))) if noise and name in noise else None
        significant = n is None or abs(dt) > max(3.0, 2 * n)
        faster += significant and dt < 0
        slower += significant and dt > 0
        speed.append(dt)
        ratios.append(tc / tb)
        size = next((s for s in ("512x", "1024x", "2048x") if s in name), "other")
        group = f"{name.split('<')[0]} {size.rstrip('x')}"
        groups.setdefault(group, []).append(tc / tb)
        db = (median(c, "compressed_bytes") or 0) - (median(b, "compressed_bytes") or 0)
        bytes_changed += db != 0
        mb, mc = median(b, "mem_max_mb") or 0, median(c, "mem_max_mb") or 0
        gb, gc = median(b, "gpu_peak_mb") or 0, median(c, "gpu_peak_mb") or 0
        mem_groups.setdefault(group, []).append((mb, mc, gb, gc))
        mark = "" if significant else " ~"
        print(f"| {name} | {tb:.2f} | {tc:.2f} | {dt:+.1f}%{mark} | {'' if n is None else f'{n:.1f}%'} "
              f"| {db:+.0f} | {mc:.0f} ({mc - mb:+.0f}) | {gc:.0f} ({gc - gb:+.0f}) "
              f"| {fmt_util(ubase.get(name))} | {fmt_util(ucand.get(name))} |")
    geo = 100.0 * (statistics.geometric_mean(ratios) - 1.0) if ratios else 0.0
    print(f"\n**summary:** {len(speed)} benchmarks, geomean Δ time {geo:+.2f}%, "
          f"{faster} significantly faster, {slower} significantly slower, "
          f"compressed size changed in {bytes_changed}.\n")
    # Memory: median peak per group (host = sampled private bytes above the pre-iteration level, vram = exact
    # high-water mark of live device allocations above the pre-iteration level).
    print("| group | n | geomean Δ time | host peak MB base → cand | vram peak MB base → cand |")
    print("|---|---:|---:|---:|---:|")
    for group, values in sorted(groups.items()):
        mem = mem_groups[group]
        hb, hc = statistics.median(m[0] for m in mem), statistics.median(m[1] for m in mem)
        vb, vc = statistics.median(m[2] for m in mem), statistics.median(m[3] for m in mem)
        print(f"| {group} | {len(values)} | {100.0 * (statistics.geometric_mean(values) - 1.0):+.2f}% "
              f"| {hb:.0f} → {hc:.0f} | {vb:.0f} → {vc:.0f} |")
    print()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("--filter", default="ALL", help=f"preset {list(PRESETS)} or a regex")
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--env", nargs="*", default=[], help="extra KEY=VALUE for the benchmark process")
    r.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    r.add_argument("--budget", type=float, default=300, help="seconds; refuse/kill runs expected to exceed it")
    r.add_argument("--force", action="store_true", help="ignore the budget (full baselines only)")
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("candidate")
    c.add_argument("--noise", help="A/A re-run of base, used to flag deltas within noise")
    args = ap.parse_args()
    {"run": run, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
