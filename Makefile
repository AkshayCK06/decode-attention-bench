CC     ?= cc
PYTHON ?= python3
COMMON  = -std=gnu11 -Wall -Wextra -fPIC -shared
NATIVE  = -march=native
LIBS    = build/attn_v1.so build/attn_v2.so build/attn_v3.so build/limits.so

ifneq ($(shell uname -s),Darwin)
COMMON += -fopenmp
endif

all: $(LIBS)

build:
	mkdir -p build

# The same source, three sets of flags.
build/attn_v1.so: c/attn_decode.c c/parallel.h | build
	$(CC) $(COMMON) -O0 $< -o $@ -lm
build/attn_v2.so: c/attn_decode.c c/parallel.h | build
	$(CC) $(COMMON) -O3 $(NATIVE) $< -o $@ -lm
build/attn_v3.so: c/attn_decode.c c/parallel.h | build
	$(CC) $(COMMON) -O3 $(NATIVE) -ffast-math $< -o $@ -lm

# -ffast-math lets the read test use SIMD; -ffp-contract=fast enables multiply-add.
build/limits.so: c/limits.c c/parallel.h | build
	$(CC) $(COMMON) -O3 $(NATIVE) -ffast-math -ffp-contract=fast $< -o $@

test: all
	$(PYTHON) tests/test_kernels.py
	$(PYTHON) tests/test_theory.py

# Full reproduction: limits, sweep, thread scaling, figures.
bench: all
	$(PYTHON) bench/machine_roofs.py
	$(PYTHON) bench/run.py --impl all --out results/run.csv
	$(PYTHON) bench/run.py --impl c_v4 --threads 1,2,4,8 --L 32768 --out results/threads.csv
	$(PYTHON) bench/plots.py
	$(PYTHON) bench/report.py

clean:
	rm -rf build

.PHONY: all test bench clean
