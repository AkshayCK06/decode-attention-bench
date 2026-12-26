/* Run body(ctx, 0) ... body(ctx, n - 1), at most n at a time.
 * macOS: Grand Central Dispatch, because Apple clang ships without OpenMP.
 * Elsewhere: OpenMP. */
#ifndef PARALLEL_H
#define PARALLEL_H

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

static inline void parallel_for(long n, void *ctx, void (*body)(void *, size_t)) {
    if (n <= 1) {
        body(ctx, 0);
        return;
    }
#ifdef __APPLE__
    dispatch_apply_f((size_t)n, DISPATCH_APPLY_AUTO, ctx, body);
#else
#pragma omp parallel for num_threads(n) schedule(static, 1)
    for (long i = 0; i < n; i++) body(ctx, (size_t)i);
#endif
}

#endif
