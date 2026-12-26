"""Decode attention kernels: a NumPy version and a wrapper around the C version."""
import ctypes
import math
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parents[1] / "build"

# Implementation name -> compiled library. v1 to v3 are the same C code with
# different compiler flags; v4 is v3 with the heads split across threads.
C_LIBS = {"c_v1": "attn_v1.so", "c_v2": "attn_v2.so", "c_v3": "attn_v3.so", "c_v4": "attn_v3.so"}
IMPLS = ["numpy", *C_LIBS]


def attention_scores(q, K):
    """Score every stored token against the new token's query.

    q: shape (d,)     the query of the new token
    K: shape (L, d)   one key per earlier token
    returns: shape (L,), one score per earlier token
    """
    d = q.shape[0]
    return (np.dot(q, K.T)) / math.sqrt(d)


def softmax(scores):
    """Turn scores into positive weights that add up to 1.

    Subtracting the max changes nothing mathematically, but keeps exp() from overflowing.
    """
    e = np.exp(scores - scores.max())
    return e / e.sum()


def decode_attention_numpy(q, K, V):
    """One decode step for one head. q: (d,), K and V: (L, d). Returns (d,)."""
    p = softmax(attention_scores(q, K))
    return p @ V  # same as V.T @ p: a weighted average of the rows of V


def decode_attention_numpy_heads(q, K, V):
    """One decode step for H heads. q: (H, d), K and V: (H, L, d). Returns (H, d)."""
    return np.stack([decode_attention_numpy(q[h], K[h], V[h]) for h in range(len(q))])


def _float_ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class CKernel:
    """Calls the compiled C kernel. Output buffers are allocated once and reused."""

    def __init__(self, impl, H, L, d, threads=1):
        path = BUILD / C_LIBS[impl]
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run `make` first.")
        self.fn = ctypes.CDLL(str(path)).attn_decode
        fp, dp = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
        self.fn.argtypes = [fp] * 5 + [ctypes.c_long] * 4 + [dp]
        self.fn.restype = None
        self.shape, self.threads = (H, L, d), threads
        self.scores = np.zeros((H, L), dtype=np.float32)
        self.out = np.zeros((H, d), dtype=np.float32)

    def __call__(self, q, K, V, phase_ns=None):
        H, L, d = self.shape
        # C trusts the pointers it gets, so check shape, type and layout here.
        for name, a, shape in (("q", q, (H, d)), ("K", K, (H, L, d)), ("V", V, (H, L, d))):
            if a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous:
                raise ValueError(f"{name} must be contiguous float32 with shape {shape}")
        if phase_ns is not None:
            if self.threads != 1:
                raise ValueError("phase timing needs threads=1")
            phase_ns = phase_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self.fn(*map(_float_ptr, (q, K, V, self.scores, self.out)), H, L, d, self.threads, phase_ns)
        return self.out


def make_kernel(impl, H, L, d, threads=1):
    """Return a function f(q, K, V) for the named implementation."""
    if impl == "numpy":
        return decode_attention_numpy_heads
    return CKernel(impl, H, L, d, threads)


def random_inputs(H, L, d, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((H, d), dtype=np.float32),
            rng.standard_normal((H, L, d), dtype=np.float32),
            rng.standard_normal((H, L, d), dtype=np.float32))
