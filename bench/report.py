"""Rewrite the results table in README.md from results/, so the two cannot drift apart."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
LABELS = {"c_v1": "C, no optimization (`-O0`)", "c_v2": "C, `-O3`", "c_v3": "C, `-O3 -ffast-math`",
          "numpy": "NumPy (Accelerate)", "c_v4": "C, `-O3 -ffast-math`, 8 threads"}
L = 32768


def table():
    machine = json.loads((ROOT / "results/machine.json").read_text())
    with open(ROOT / "results/run.csv") as f:
        rows = {r["impl"]: r for r in csv.DictReader(f) if int(r["L"]) == L}
    base = float(rows["c_v1"]["median_ns"])
    lines = [f"Context length {L:,} tokens, 8 heads, d = 128, fp32. Median of {rows['c_v1']['reps']} runs, "
             f"measured {machine['date']}.", "",
             "| Implementation | Time per step | Speedup | Data read | Share of memory limit |",
             "|---|---:|---:|---:|---:|"]
    for impl, label in LABELS.items():
        r = rows[impl]
        ns = float(r["median_ns"])
        lines.append(f"| {label} | {ns / 1e6:.2f} ms | {base / ns:.1f}x | {float(r['gbs']):.1f} GB/s "
                     f"| {float(r['pct_of_bandwidth']):.0f}% |")
    return "\n".join(lines)


if __name__ == "__main__":
    readme = ROOT / "README.md"
    text = readme.read_text()
    before, rest = text.split(START)
    after = rest.split(END)[1]
    readme.write_text(f"{before}{START}\n{table()}\n{END}{after}")
    print(table())
