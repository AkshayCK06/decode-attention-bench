"""Draw every figure in plots/ from the files in results/."""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.theory import intensity, roofline_gflops

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {"c_v1": ("#257de0", "C, no optimization"), "c_v2": ("#f47230", "C, -O3"),
         "c_v3": ("#00b894", "C, -O3 -ffast-math"), "c_v4": ("#f2a600", "C, 8 threads"),
         "numpy": ("#ee7fac", "NumPy")}

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                     "legend.labelcolor": MUTED, "xtick.minor.size": 0, "ytick.minor.size": 0})


def load():
    machine = json.loads((ROOT / "results/machine.json").read_text())
    with open(ROOT / "results/run.csv") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for r in rows:
        data.setdefault(r["impl"], []).append(
            {k: float(r[k]) for k in ("L", "median_ns", "gbs", "gflops", "kv_bytes", "predicted_ns")})
    return machine, data


def new_figure(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    fig.suptitle(title, x=0.02, ha="left", fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def context_axis(ax, lengths):
    ax.set_xscale("log", base=2)
    ax.set_xticks(lengths, [f"{int(L) // 1024}k" if L >= 1024 else str(int(L)) for L in lengths])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / name, dpi=160)
    plt.close(fig)


def plot_time(machine, data):
    fig, ax = new_figure("Time per decode step grows in step with context length",
                         "Context length L (tokens)", "Time per step (µs, median)")
    for impl, (color, label) in STYLE.items():
        x, y = [p["L"] for p in data[impl]], [p["median_ns"] / 1e3 for p in data[impl]]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, label=label)
    for impl, dash, label in (("c_v3", "--", "Roofline limit, 1 core"), ("c_v4", ":", "Roofline limit, 8 threads")):
        ax.plot([p["L"] for p in data[impl]], [p["predicted_ns"] / 1e3 for p in data[impl]],
                color=INK, lw=1.4, ls=dash, label=label)
    context_axis(ax, x)
    ax.set_yscale("log")
    ax.legend(ncols=2, fontsize=9.5)
    save(fig, "time_vs_context.png")


def plot_bandwidth(machine, data):
    fig, ax = new_figure("With 8 threads, speed falls to the memory limit once the KV cache outgrows L2",
                         "Context length L (tokens)", "KV cache data read (GB/s)")
    ends = {"numpy": 4, "c_v3": -4}
    for impl, (color, label) in STYLE.items():
        x, y = [p["L"] for p in data[impl]], [p["gbs"] for p in data[impl]]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, label=label)
        ax.annotate(label, (x[-1], y[-1]), xytext=(10, ends.get(impl, 0)), textcoords="offset points",
                    va="center", fontsize=9.5, annotation_clip=False)
    for threads, name in (("1", "1 core"), ("8", "8 threads")):
        limit = machine["bandwidth_gbs"][threads]["read"]
        ax.axhline(limit, color=INK, lw=1.2, ls="--" if threads == "1" else ":")
        ax.text(x[-1], limit + (3 if threads == "1" else 7), f"Memory limit, {name}: {limit:.0f} GB/s",
                ha="right", fontsize=9.5, color=MUTED)
    first = data["c_v3"][0]
    l2_length = machine["l2_bytes"] / (first["kv_bytes"] / first["L"])
    ax.axvline(l2_length, color=AXIS, lw=1.4)
    ax.text(l2_length * 1.06, 178, f"KV cache = L2 cache\n({machine['l2_bytes'] / 2**20:.0f} MB)",
            fontsize=9.5, color=MUTED, va="top")
    context_axis(ax, x)
    ax.set_xlim(x[0] * 0.75, x[-1] * 1.15)
    ax.set_ylim(0, 180)
    save(fig, "bandwidth_vs_context.png")


def plot_roofline(machine, data, L=32768):
    fig, ax = new_figure(f"Roofline: decode attention sits under the memory slope (L = {L // 1024}k)",
                         "Arithmetic intensity (FLOP per byte read)", "Performance (GFLOP/s)")
    x = np.logspace(-1, 2, 400)
    one, eight = machine["bandwidth_gbs"]["1"]["read"], machine["bandwidth_gbs"]["8"]["read"]
    simd, matmul = machine["simd_peak_gflops_1_core"], machine["matmul_gflops"]
    ax.plot(x, [roofline_gflops(i, one, simd) for i in x], color=INK, lw=2)
    ax.plot(x, [roofline_gflops(i, eight, matmul) for i in x], color=MUTED, lw=1.4, ls="--")
    ax.text(100, simd * 0.86, f"1 core, SIMD units: {simd:.0f} GFLOP/s", ha="right", va="top", fontsize=9.5)
    ax.text(100, matmul * 1.1, f"Matrix multiply (NumPy): {matmul:.0f} GFLOP/s", ha="right", fontsize=9.5)
    ax.text(3.3, 390, f"Memory limit, 8 threads: {eight:.0f} GB/s", ha="right", fontsize=9.5, color=MUTED)
    ax.text(0.7, 22, f"Memory limit, 1 core: {one:.0f} GB/s", fontsize=9.5, color=MUTED)
    ax.annotate("", (0.62, one * 0.62), xytext=(0.72, 25.5), arrowprops={"arrowstyle": "-", "color": AXIS})
    where = intensity(8, L, 128)
    for impl, (color, label) in STYLE.items():
        y = next(p["gflops"] for p in data[impl] if p["L"] == L)
        ax.plot(where, y, "o", ms=9, color=color, mec="white", mew=1.5, zorder=5)
        ax.annotate(f"{label}: {y:.1f}", (where, y), xytext=(-14, {"c_v4": 4, "numpy": 3, "c_v3": -9}.get(impl, 0)),
                    textcoords="offset points", ha="right", va="center", fontsize=9.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 110)
    ax.set_ylim(1, 4000)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    save(fig, "roofline.png")


if __name__ == "__main__":
    (ROOT / "plots").mkdir(exist_ok=True)
    results = load()
    for draw in (plot_time, plot_bandwidth, plot_roofline):
        draw(*results)
    print("Wrote 3 figures to plots/")
