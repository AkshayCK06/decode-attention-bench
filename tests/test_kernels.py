"""Run with: python3 tests/test_kernels.py"""
import sys
from pathlib import Path

import math 
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kernels import (C_LIBS, attention_scores, decode_attention_numpy,
                           decode_attention_numpy_heads, make_kernel, random_inputs, softmax)


def test_scores_shape_and_dtype():
    q = np.ones(4, dtype=np.float32)
    K = np.ones((3, 4), dtype=np.float32)
    s = attention_scores(q, K)
    assert s.shape == (3,), f"expected shape (3,), got {s.shape}"
    assert s.dtype == np.float32, f"expected float32, got {s.dtype}"


def test_scores_match_slow_version():
    rng = np.random.default_rng(0)
    q = rng.standard_normal(16, dtype=np.float32)
    K = rng.standard_normal((5, 16), dtype=np.float32)
    expected = [sum(float(a) * float(b) for a, b in zip(row, q)) / 4.0 for row in K]
    got = attention_scores(q, K)
    assert np.allclose(got, expected, atol=1e-5), f"expected {expected}, got {got}"


def test_hand_worked_scores():
    q = np.array([1, 0, 2, 1], dtype=np.float32)
    K = np.array([[2, 5, 1, 0], [0, 3, 1, 4]], dtype=np.float32)
    assert np.allclose(attention_scores(q, K), [2, 3])


def test_softmax():
    p = softmax(np.array([2, 3], dtype=np.float32))
    assert np.allclose(p, [0.26894, 0.73106], atol=1e-5), p
    big = softmax(np.array([1000, 1001], dtype=np.float32))  # overflows without the max trick
    assert np.allclose(big, p), big


def test_hand_worked_decode():
    # scores are 0 and ln 3, so the weights are 1/4 and 3/4
    q = np.array([1, 0, 0, 0], dtype=np.float32)
    K = np.array([[0, 0, 0, 0], [2 * np.log(3), 0, 0, 0]], dtype=np.float32)
    V = np.array([[4, 0, 0, 0], [0, 4, 0, 0]], dtype=np.float32)
    out = decode_attention_numpy(q, K, V)
    assert np.allclose(out, [1, 3, 0, 0]), out
    assert out.dtype == np.float32


def test_c_matches_numpy():
    for H, L, d in [(1, 1, 4), (2, 7, 5), (8, 300, 128), (3, 1000, 64)]:
        q, K, V = random_inputs(H, L, d)
        expected = decode_attention_numpy_heads(q, K, V)
        for impl in C_LIBS:
            for threads in ([1, 2, 4, 8] if impl == "c_v4" else [1]):
                got = make_kernel(impl, H, L, d, threads)(q, K, V)
                assert np.allclose(got, expected, rtol=1e-4, atol=1e-5), (impl, threads, H, L, d)


def test_c_rejects_wrong_input():
    q, K, V = random_inputs(2, 8, 4)
    try:
        make_kernel("c_v2", 2, 8, 4)(q, K.astype(np.float64), V)
    except ValueError:
        return
    raise AssertionError("float64 input should be rejected")


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print(f"PASS  {name}")
            except (AssertionError, NotImplementedError) as e:
                failed += 1
                print(f"FAIL  {name}: {e}")
    sys.exit(1 if failed else 0)
