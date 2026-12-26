"""Benchmark one decode attention step.

Example:
  python bench/run.py --impl c_v2,c_v3 --L 256,1024,4096 --heads 8 --dim 128 --out results/run.csv
  python bench/run.py --impl numpy --L 4096 --json
"""
import argparse
import os

# Must be set before NumPy loads: keep its math library on one thread.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.kernels import IMPLS, make_kernel, random_inputs
from bench.theory import bytes_per_step, flops_per_step, predicted_ns

WARMUP = 3


def int_list(text):
    return [int(x) for x in text.split(",")]


def impl_list(text):
    names = IMPLS if text == "all" else text.split(",")
    unknown = set(names) - set(IMPLS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown {sorted(unknown)}, choose from {IMPLS} or all")
    return names


def time_kernel(kernel, inputs, reps):
    for _ in range(WARMUP):
        kernel(*inputs)
    times = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        kernel(*inputs)
        times.append(time.perf_counter_ns() - start)
    return np.percentile(times, [10, 50, 90])


def phase_shares(kernel, inputs, reps):
    """Share of time in scores, softmax and weighted sum, from timers inside the C code."""
    phases = np.zeros(3)
    for _ in range(reps):
        kernel(*inputs, phase_ns=phases)
    return phases / phases.sum()


def measure(impl, inputs, threads, reps, machine):
    H, L, d = inputs[1].shape
    kernel = make_kernel(impl, H, L, d, threads)
    p10, median, p90 = time_kernel(kernel, inputs, reps)
    size, flops = bytes_per_step(H, L, d), flops_per_step(H, L, d)
    row = {"impl": impl, "threads": threads, "heads": H, "dim": d, "L": L, "kv_bytes": size,
           "reps": reps, "median_ns": round(median), "p10_ns": round(p10), "p90_ns": round(p90),
           "gbs": round(size / median, 2), "gflops": round(flops / median, 2)}
    if machine:
        roof = machine["bandwidth_gbs"][str(threads)]["read"]
        row["predicted_ns"] = round(predicted_ns(H, L, d, roof, threads * machine["simd_peak_gflops_1_core"]))
        row["pct_of_bandwidth"] = round(100 * row["gbs"] / roof, 1)
    if impl != "numpy" and threads == 1:
        shares = phase_shares(kernel, inputs, max(3, reps // 3))
        for name, share in zip(("scores", "softmax", "weighted_sum"), shares):
            row[f"pct_{name}"] = round(100 * share, 1)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", type=impl_list, default=IMPLS, help=f"comma separated, or all: {IMPLS}")
    ap.add_argument("--L", type=int_list, default=[2**k for k in range(8, 17)], help="context lengths")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--threads", type=int_list, default=[8],
                    help="only used by c_v4; each of 1,2,4,8")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", help="write results to this CSV file")
    ap.add_argument("--json", action="store_true", help="print results as JSON and nothing else")
    args = ap.parse_args()
    if not set(args.threads) <= {1, 2, 4, 8}:
        ap.error("--threads must be from 1, 2, 4, 8 (the counts machine_roofs.py measures)")

    machine_file = ROOT / "results/machine.json"
    machine = json.loads(machine_file.read_text()) if machine_file.exists() else None

    rows = []
    for L in args.L:
        inputs = random_inputs(args.heads, L, args.dim)
        for impl in args.impl:
            for threads in args.threads if impl == "c_v4" else [1]:
                rows.append(measure(impl, inputs, threads, args.reps, machine))
                if not args.json:
                    r = rows[-1]
                    print(f"L={L:<6} {impl:<6} threads={threads}  {r['median_ns'] / 1e3:>10.1f} us"
                          f"  {r['gbs']:>6.1f} GB/s  {r['gflops']:>6.1f} GFLOP/s", flush=True)
    if args.json:
        print(json.dumps(rows, indent=2))
    if args.out:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
