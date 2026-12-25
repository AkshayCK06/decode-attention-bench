/* One decode step of attention, written as plain loops.
 *
 * The Makefile compiles this same file three times with different flags, so any
 * speed difference between c_v1, c_v2 and c_v3 comes from the compiler alone.
 *
 * Shapes (contiguous float32):  q (H, d)   K, V (H, L, d)   scores (H, L)   out (H, d)
 */
#include <math.h>
#include <stddef.h>
#include <time.h>

#include "parallel.h"

/* CLOCK_MONOTONIC only has microsecond resolution on macOS; the RAW clock is finer. */
static double now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e9 + t.tv_nsec;
}

/* phase_ns: NULL, or 3 doubles that accumulate time in scores / softmax / weighted sum. */
static void one_head(const float *q, const float *K, const float *V, float *scores,
                     float *out, long L, long d, double *phase_ns) {
    double t0 = phase_ns ? now_ns() : 0;

    /* 1. scores = K @ q / sqrt(d).  Reads all of K. */
    const float scale = 1.0f / sqrtf((float)d);
    for (long i = 0; i < L; i++) {
        const float *k = K + i * d;
        float total = 0.0f;
        for (long j = 0; j < d; j++) total += k[j] * q[j];
        scores[i] = total * scale;
    }
    double t1 = phase_ns ? now_ns() : 0;

    /* 2. softmax, subtracting the max so expf never overflows. */
    float max = scores[0];
    for (long i = 1; i < L; i++) max = scores[i] > max ? scores[i] : max;
    float sum = 0.0f;
    for (long i = 0; i < L; i++) {
        scores[i] = expf(scores[i] - max);
        sum += scores[i];
    }
    const float inv = 1.0f / sum;
    for (long i = 0; i < L; i++) scores[i] *= inv;
    double t2 = phase_ns ? now_ns() : 0;

    /* 3. out = V.T @ p, walking V row by row so memory is read in order.  Reads all of V. */
    for (long j = 0; j < d; j++) out[j] = 0.0f;
    for (long i = 0; i < L; i++) {
        const float *v = V + i * d;
        const float p = scores[i];
        for (long j = 0; j < d; j++) out[j] += p * v[j];
    }

    if (phase_ns) {
        phase_ns[0] += t1 - t0;
        phase_ns[1] += t2 - t1;
        phase_ns[2] += now_ns() - t2;
    }
}

typedef struct {
    const float *q, *K, *V;
    float *scores, *out;
    long H, L, d, threads;
    double *phase_ns;
} job;

/* Each worker takes an equal, contiguous share of the heads. */
static void worker(void *ctx, size_t w) {
    const job *a = ctx;
    const long first = a->H * (long)w / a->threads, last = a->H * ((long)w + 1) / a->threads;
    for (long h = first; h < last; h++)
        one_head(a->q + h * a->d, a->K + h * a->L * a->d, a->V + h * a->L * a->d,
                 a->scores + h * a->L, a->out + h * a->d, a->L, a->d, a->phase_ns);
}

/* phase_ns must be NULL when threads > 1. */
void attn_decode(const float *q, const float *K, const float *V, float *scores, float *out,
                 long H, long L, long d, long threads, double *phase_ns) {
    job a = {q, K, V, scores, out, H, L, d, threads, phase_ns};
    parallel_for(threads, &a, worker);
}
