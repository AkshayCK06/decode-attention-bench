"""Run with: python3 tests/test_theory.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.theory import bytes_per_step, flops_per_step, intensity, predicted_ns, roofline_gflops


def test_flops_counted_by_hand():
    # H=1, L=2, d=4: scores 16 + softmax 10 + weighted sum 16
    assert flops_per_step(1, 2, 4) == 42


def test_bytes_counted_by_hand():
    # K and V each hold 2 x 4 numbers of 4 bytes
    assert bytes_per_step(1, 2, 4) == 64


def test_intensity_is_about_half_for_fp32():
    assert abs(intensity(8, 4096, 128) - 0.5) < 0.01


def test_roofline_picks_the_lower_limit():
    assert roofline_gflops(0.5, bandwidth_gbs=100, peak_gflops=200) == 50   # memory bound
    assert roofline_gflops(10, bandwidth_gbs=100, peak_gflops=200) == 200   # compute bound


def test_prediction_is_bytes_over_bandwidth_when_memory_bound():
    expected = bytes_per_step(8, 4096, 128) / 100  # bytes / (GB/s) = ns
    assert abs(predicted_ns(8, 4096, 128, 100, 1e6) - expected) < 1e-6 * expected


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS  {name}")
