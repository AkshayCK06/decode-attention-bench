"""Measure this machine's limits and save them to results/machine.json."""
import argparse
import os

# Must be set before NumPy loads: keep its math library on one thread.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import ctypes
import json
import platform
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PASSES = {"read": (0, 1), "copy": (1, 2), "triad": (2, 3)}  # name: (code, arrays touched)


def shell(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def machine_info():
    info = {"date": str(date.today()), "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "compiler": shell("cc", "--version").split("\n")[0],
            "load_average_at_start": round(os.getloadavg()[0], 2)}
    if sys.platform == "darwin":
        def get(key):
            return shell("sysctl", "-n", key)
        info |= {"os": f"macOS {platform.mac_ver()[0]}", "cpu": get("machdep.cpu.brand_string"),
                 "performance_cores": int(get("hw.perflevel0.physicalcpu")),
                 "efficiency_cores": int(get("hw.perflevel1.physicalcpu")),
                 "l2_bytes": int(get("hw.perflevel0.l2cachesize")),
                 "ram_gb": int(get("hw.memsize")) // 2**30}
    else:
        info |= {"cpu": shell("sh", "-c", "lscpu | sed -n 's/^Model name: *//p'"),
                 "l2_bytes": int(shell("getconf", "LEVEL2_CACHE_SIZE") or 0)}
    return info


def measure_bandwidth(lib, threads, megabytes, reps):
    """Median GB/s for read, copy and triad on arrays far bigger than any cache."""
    n = megabytes * 2**20 // 4
    arrays = [np.ones(n, dtype=np.float32) for _ in range(3)]
    sink = ctypes.c_float()
    result = {}
    for name, (code, touched) in PASSES.items():
        seconds = [lib.bandwidth_pass(code, *(a.ctypes.data for a in arrays), n, threads,
                                      ctypes.addressof(sink)) for _ in range(reps + 3)][3:]
        result[name] = round(touched * 4 * n / np.median(seconds) / 1e9, 1)
    return result


def measure_matmul(n=4096, reps=5):
    a = np.random.default_rng(0).random((n, n), dtype=np.float32)
    seconds = []
    for _ in range(reps + 1):
        start = time.perf_counter()
        a @ a
        seconds.append(time.perf_counter() - start)
    return round(2 * n**3 / np.median(seconds[1:]) / 1e9)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mb", type=int, default=256, help="size of each bandwidth array")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results/machine.json"))
    args = ap.parse_args()

    lib = ctypes.CDLL(str(ROOT / "build/limits.so"))
    lib.bandwidth_pass.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3 + [ctypes.c_long] * 2 + [ctypes.c_void_p]
    lib.bandwidth_pass.restype = ctypes.c_double
    lib.peak_flops.argtypes = [ctypes.c_long, ctypes.c_void_p]
    lib.peak_flops.restype = ctypes.c_double

    info = machine_info()
    sink = ctypes.c_float()
    peaks = [lib.peak_flops(50_000_000, ctypes.addressof(sink)) for _ in range(args.reps)]
    info["simd_peak_gflops_1_core"] = round(np.median(peaks) / 1e9, 1)
    info["matmul_gflops"] = measure_matmul()
    info["bandwidth_gbs"] = {str(t): measure_bandwidth(lib, t, args.mb, args.reps) for t in (1, 2, 4, 8)}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
