# Decode attention benchmark: how close does it get to the hardware limit?

When a large language model writes text, it produces one token at a time. For each new
token, **attention** looks back at every earlier token stored in the **KV cache**. This
project measures that one step on a laptop CPU, in NumPy and in C, and compares it with
the fastest time the hardware should allow.

**Main result:** decode attention is limited by memory, not by arithmetic. With long
contexts, 8 threads reach about 97% of the measured memory limit. The speed drops exactly
where theory says it should: when the KV cache outgrows the 16 MB L2 cache, at about
2,000 tokens. From about 8,000 tokens on, performance follows the memory limit.

![Data read per second against context length, for each implementation](plots/bandwidth_vs_context.png)

New to this topic? [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains everything from
zero, with small examples you can check by hand.

## Results

<!-- results:start -->
Context length 32,768 tokens, 8 heads, d = 128, fp32. Median of 30 runs, measured 2026-12-25.

| Implementation | Time per step | Speedup | Data read | Share of memory limit |
|---|---:|---:|---:|---:|
| C, no optimization (`-O0`) | 62.51 ms | 1.0x | 4.3 GB/s | 6% |
| C, `-O3` | 10.03 ms | 6.2x | 26.8 GB/s | 38% |
| C, `-O3 -ffast-math` | 4.53 ms | 13.8x | 59.2 GB/s | 84% |
| NumPy (Accelerate) | 4.22 ms | 14.8x | 63.5 GB/s | 90% |
| C, `-O3 -ffast-math`, 8 threads | 2.77 ms | 22.6x | 97.0 GB/s | 97% |
<!-- results:end -->

**What I learned from the numbers**

1. **Compiler flags matter a lot.** All three single-thread C rows are the *same source code*.
   `-O3` alone keeps the additions in each dot product in strict order, because changing the
   order of floating point additions changes rounding. `-ffast-math` allows reordering, which
   lets the compiler add several numbers at once and makes the kernel about 2.2x faster.
2. **More threads help less than you might expect.** 8 threads are only about 1.6x faster than
   1, because one core alone already uses most of the bandwidth it can get.
3. **The cache effect depends on having enough speed to see it.** With 8 threads, throughput
   peaks at 155 GB/s when the data just fits in L2, then falls to about 100 GB/s. On a single
   core the C version stays near 60 GB/s at every size, so it shows no drop at all.
4. **Softmax is a small part of the work.** Timers inside the C code show about 7% of the time
   in softmax. Nearly all the rest goes to reading K and V.

## Theory against measurement

For `H` heads, context length `L` and head size `d`, one step needs roughly:

| | Formula | At H = 8, L = 32,768, d = 128 |
|---|---|---|
| Arithmetic | `4·H·L·d` FLOPs (plus a little for softmax) | 0.14 billion FLOPs |
| Data read | `2·H·L·d·4` bytes for fp32 | 268 MB |
| Arithmetic intensity | FLOPs / bytes | about 0.5 FLOP per byte |

The **roofline model** says performance cannot exceed
`min(peak compute, memory bandwidth × arithmetic intensity)`. At 0.5 FLOP per byte, memory
is the lower of the two limits by a wide margin:

![Roofline plot with each implementation as a point](plots/roofline.png)

![Time per decode step against context length](plots/time_vs_context.png)

## Two levels of abstraction

| Name | What it is |
|---|---|
| `numpy` | Short, readable Python ([bench/kernels.py](bench/kernels.py)), using Apple's Accelerate library |
| `c_v1` | Plain C loops ([c/attn_decode.c](c/attn_decode.c)), `-O0` |
| `c_v2` | The same C, `-O3 -march=native` |
| `c_v3` | The same C, `-O3 -march=native -ffast-math` |
| `c_v4` | `c_v3` with the heads split across threads |

Every C version is tested against NumPy before it is benchmarked.

## Run it yourself

Needs a C compiler, `make` and Python 3.10 or newer. Developed on macOS; the Linux code path
(OpenMP) is included but has not been tested.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test     # correctness checks
make bench    # measure limits, run the sweep, redraw figures, update the table above
```

### For scripts and AI coding agents

The benchmark has a plain command line and can print JSON only:

```bash
python bench/run.py --impl c_v3 --L 4096 --heads 8 --dim 128 --json
```

Each result includes the median time, the 10th and 90th percentiles, GB/s, GFLOP/s, the
roofline prediction and, for single-thread C, the share of time spent in each phase.

## Method and limits

- **Machine:** MacBook Air, Apple M4 (4 performance and 6 efficiency cores), 16 MB L2 on the
  performance cores, 16 GB RAM, macOS 27.3.1, Apple clang 21, Python 3.15.2, NumPy 2.5.5.
- **Timing:** 3 warm-up runs, then the median of 30. The full sweep was run twice; at the
  longer contexts the two runs agreed within about 5%.
- **Memory limit:** measured with a read-only loop over 256 MB, because decode attention reads
  a lot and writes almost nothing. Results slightly above 100% are possible, since some data
  still comes from cache.
- **Not a quiet lab machine.** Normal desktop apps were open. macOS also gives no way to pin
  a thread to a core, and the 8 threads run on a mix of fast and efficient cores.
- **Repeated steps flatter short contexts.** The benchmark reads the same KV cache again and
  again. In a real model, other layers would push it out of L2 between steps.
- **Two compute limits.** The roofline shows the ordinary SIMD units of one core and, separately,
  NumPy's matrix multiply. The second is far faster, probably because Accelerate uses Apple's
  matrix hardware.
- This is a CPU study with random data, not a full model and not a GPU result.

## What I would try next

- Store the KV cache as fp16 or int8, which would halve or quarter the bytes read.
- Process several queries per pass over the KV cache, to do more arithmetic per byte.
- Merge the three phases into one pass over K and V.

## How AI was used

I built this with Claude Code as tutor and pair programmer. I chose the project and worked
through the scoring step by hand and in NumPy. Claude Code wrote most of the C code, the
benchmark tooling and the first draft of these documents. [AI_LOG.md](AI_LOG.md) lists what
it got wrong and how that was caught.

## Project layout

```
bench/kernels.py        NumPy kernel and Python wrapper for C
bench/theory.py         FLOP, byte and roofline formulas
bench/machine_roofs.py  measures memory bandwidth and compute limits
bench/run.py            benchmark command line
bench/plots.py          draws the figures
bench/report.py         writes the results table above
c/attn_decode.c         C kernel
c/limits.c              bandwidth and peak compute tests
tests/                  correctness and theory tests
results/                raw measurements (CSV and JSON)
```
