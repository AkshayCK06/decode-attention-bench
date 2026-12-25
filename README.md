# Decode attention: measured vs theoretical performance on a laptop CPU

**Status: work in progress. No benchmark results yet.**

When a large language model generates text, it produces one token at a time. For
each new token, attention compares a query with every earlier token stored in the
KV cache. This project measures how fast that step runs on a laptop CPU, and
compares the result with what the hardware should allow.

## Plan

1. Implement decode attention in NumPy and in C, and check that they agree.
2. Estimate the floating point operations and bytes moved per step.
3. Measure the machine's memory bandwidth and compute limits.
4. Compare measured and predicted performance with a roofline model.

## Machine

| | |
|---|---|
| CPU | Apple M4 (4 performance cores, 6 efficiency cores) |
| L2 cache | 16 MB (performance cores), 4 MB (efficiency cores) |
| RAM | 16 GB |
| OS | macOS 27.3.1 |
| Compiler | Apple clang 21.0.0 |
| Python | 3.13.7, NumPy 2.3.4 (Accelerate BLAS) |

All results published here will come from runs on this machine. This is a CPU study.

## AI assistance

I am using Claude Code as a tutor and coding assistant. See [AI_LOG.md](AI_LOG.md).
