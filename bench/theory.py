"""What one decode step should cost, worked out on paper."""


def flops_per_step(H, L, d):
    """Floating point operations: K @ q, softmax, then V.T @ p."""
    scores = 2 * L * d        # one multiply and one add per number in K
    softmax = 5 * L           # max, subtract, exp, sum, scale (exp counted as 1)
    weighted_sum = 2 * L * d  # one multiply and one add per number in V
    return H * (scores + softmax + weighted_sum)


def bytes_per_step(H, L, d, bytes_per_number=4):
    """Bytes read from the KV cache. q, the scores and the output are ignored (tiny)."""
    return 2 * H * L * d * bytes_per_number


def intensity(H, L, d, bytes_per_number=4):
    """Arithmetic intensity: FLOPs done per byte read."""
    return flops_per_step(H, L, d) / bytes_per_step(H, L, d, bytes_per_number)


def roofline_gflops(flop_per_byte, bandwidth_gbs, peak_gflops):
    """Best possible GFLOP/s: limited by memory or by compute, whichever is lower."""
    return min(peak_gflops, bandwidth_gbs * flop_per_byte)


def predicted_ns(H, L, d, bandwidth_gbs, peak_gflops):
    """Fastest possible time for one step according to the roofline model."""
    return flops_per_step(H, L, d) / roofline_gflops(intensity(H, L, d), bandwidth_gbs, peak_gflops)
