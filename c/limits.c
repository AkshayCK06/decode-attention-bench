/* Measures what the machine can do: memory bandwidth (GB/s) and peak FLOP/s.
 * Based on the idea of the STREAM benchmark, plus a read-only test because decode
 * attention reads a lot and writes almost nothing. */
#include <stddef.h>
#include <time.h>

#include "parallel.h"

enum { READ, COPY, TRIAD };

typedef struct {
    int kind;
    float *a, *b, *c;
    long n, threads;
    float sink[64];
} job;

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void worker(void *ctx, size_t w) {
    job *j = ctx;
    const long lo = j->n * (long)w / j->threads, hi = j->n * ((long)w + 1) / j->threads;
    float *restrict a = j->a;
    const float *restrict b = j->b, *restrict c = j->c;
    if (j->kind == READ) {
        float s = 0.0f;
        for (long i = lo; i < hi; i++) s += b[i];
        j->sink[w] = s; /* use the result, or the compiler deletes the loop */
    } else if (j->kind == COPY) {
        for (long i = lo; i < hi; i++) a[i] = b[i];
    } else {
        for (long i = lo; i < hi; i++) a[i] = b[i] + 3.0f * c[i];
    }
}

/* One pass over arrays of n floats. Returns seconds. threads <= 64. */
double bandwidth_pass(int kind, float *a, float *b, float *c, long n, long threads, float *sink) {
    job j = {.kind = kind, .a = a, .b = b, .c = c, .n = n, .threads = threads};
    const double t0 = now_s();
    parallel_for(threads, &j, worker);
    const double t = now_s() - t0;
    *sink += j.sink[0];
    return t;
}

/* Stops the compiler from precomputing the loop below. Emits no instructions. */
#if defined(__aarch64__)
#define CHANGED(v) __asm__ volatile("" : "+w"(v))
#else
#define CHANGED(v) __asm__ volatile("" : "+x"(v))
#endif

/* CHANGED(x) also stops the compiler from sharing one multiply between several adds. */
#define FMA(total) do { CHANGED(x); total += x * y; } while (0)

/* Peak single-core FLOP/s of the 128-bit SIMD units: multiply-adds that never touch
 * memory. 16 independent running totals keep every unit busy. */
double peak_flops(long iterations, float *sink) {
    typedef float v4 __attribute__((vector_size(16)));
    const v4 zero = {0};
    v4 a = zero, b = zero, c = zero, d = zero, e = zero, f = zero, g = zero, h = zero;
    v4 i = zero, j = zero, k = zero, l = zero, m = zero, n = zero, o = zero, p = zero;
    v4 x = {1e-9f, 1e-9f, 1e-9f, 1e-9f}, y = x;
    const double t0 = now_s();
    for (long t = 0; t < iterations; t++) {
        FMA(a); FMA(b); FMA(c); FMA(d); FMA(e); FMA(f); FMA(g); FMA(h);
        FMA(i); FMA(j); FMA(k); FMA(l); FMA(m); FMA(n); FMA(o); FMA(p);
        CHANGED(a); CHANGED(b); CHANGED(c); CHANGED(d);
        CHANGED(e); CHANGED(f); CHANGED(g); CHANGED(h);
        CHANGED(i); CHANGED(j); CHANGED(k); CHANGED(l);
        CHANGED(m); CHANGED(n); CHANGED(o); CHANGED(p);
    }
    const double seconds = now_s() - t0;
    v4 r = a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p;
    *sink += r[0] + r[1] + r[2] + r[3];
    return iterations * 16.0 * 4.0 * 2.0 / seconds;
}
