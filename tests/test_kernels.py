"""Run with: python3 tests/test_kernels.py"""
import sys
from pathlib import Path

import math 
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kernels import attention_scores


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
