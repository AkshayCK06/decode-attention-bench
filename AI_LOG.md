# AI log

How AI coding tools were used here, including what they got wrong. The tool was Claude Code.

| Part | Who did it |
|---|---|
| `attention_scores` in NumPy, scoring example by hand | Akshay, with hints from Claude |
| Rest of the NumPy kernel, C code, benchmark, plots, tests | Claude |
| Documentation | Drafted by Claude |

## What went wrong, and how it was caught

### 1. "`-O3` vectorizes the loop" was only half true
- **Suggested:** the project plan, written with AI help, expected `-O3 -march=native` to make full use of SIMD.
- **Wrong:** the compiler reported the dot product as vectorized, but only the multiplies were. The additions stayed one at a time.
- **Caught by:** counting instructions in the assembly: 20 scalar `fadd`, no vector ones.
- **Fix:** a separate `-ffast-math` version, so the effect is visible in the results.

### 2. The peak compute test was wrong twice
- **First version:** gave 83 to 96 GFLOP/s, changing from run to run. The compiler was saving registers to memory inside the loop.
- **Second version:** gave about 110. The compiler shared one multiply between four additions, so it was not testing multiply-add.
- **Caught by:** the unstable numbers, a hand-written assembly check (up to about 123), and reading the assembly each time.
- **Fix:** 16 separate multiply-add instructions per loop, confirmed in the assembly. Result: about 127.

### 3. OpenMP does not work with Apple's compiler
- **Suggested:** the plan used `-fopenmp` for threads.
- **Wrong:** Apple clang rejects the flag.
- **Fix:** Apple's Grand Central Dispatch on macOS. OpenMP is kept for Linux, untested.

### 4. The expected single-core cache cliff did not appear
- **Expected:** the plan predicted faster runs whenever the KV cache fits in cache.
- **Measured:** true with 8 threads, but one C core stays near 60 GB/s at every size.
- **Handled by:** reporting what was measured instead of the expected story.

### 5. `np.sqrt` would have doubled the data size
- **Risk:** `np.sqrt(d)` returns float64, which turns the float32 result into float64.
- **Caught by:** a test that checks the output type.
- **Fix:** `math.sqrt(d)`.
