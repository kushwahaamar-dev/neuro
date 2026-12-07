#!/usr/bin/env python3
"""
Repeatable benchmark for hot paths in the neuro EEG pipelines.

Measures median, min, max, and IQR across multiple runs after warmup.
"""

import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "opus"))
sys.path.insert(0, str(REPO_ROOT / "gem"))

from opus.utils.features import (
    CSPExtractor,
    FrequencyFeatureExtractor,
    HjorthParameterExtractor,
    StatisticalFeatureExtractor,
)
from opus.utils.rocket_features import MiniRocketTransformer, RocketTransformer
from opus.utils.advanced_augmentation import SpatialInterpolationAugmentor


def time_fn(fn, runs=7, warmup=1):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)  # ms
    times.sort()
    med = statistics.median(times)
    q1 = times[len(times) // 4]
    q3 = times[(3 * len(times)) // 4]
    return {
        "runs": runs,
        "median_ms": med,
        "min_ms": times[0],
        "max_ms": times[-1],
        "iqr_ms": q3 - q1,
    }


def main():
    rng = np.random.default_rng(42)
    X64 = rng.standard_normal((64, 64, 656)).astype(np.float64)
    y64 = rng.integers(0, 4, size=64)
    X32 = X64[:32]
    X_rocket = rng.standard_normal((4, 16, 656)).astype(np.float64)
    trial = X64[0]

    csp = CSPExtractor(n_components=6)
    freq_welch = FrequencyFeatureExtractor(method="welch")
    freq_fft = FrequencyFeatureExtractor(method="fft")
    hjorth = HjorthParameterExtractor()
    stat_ext = StatisticalFeatureExtractor(n_segments=4)
    rocket = RocketTransformer(num_kernels=20, random_state=42).fit(X_rocket)
    minirocket = MiniRocketTransformer(num_kernels=20, random_state=42)
    spatial = SpatialInterpolationAugmentor()

    benchmarks = [
        ("CSPExtractor.fit_transform (64x64x656)", lambda: csp.fit_transform(X64, y64), 7),
        ("FrequencyFeatureExtractor.welch (32x64x656)", lambda: freq_welch.transform(X32), 7),
        ("FrequencyFeatureExtractor.fft (32x64x656)", lambda: freq_fft.transform(X32), 7),
        ("HjorthParameterExtractor.transform (64x64x656)", lambda: hjorth.transform(X64), 7),
        ("StatisticalFeatureExtractor.transform (32x64x656)", lambda: stat_ext.transform(X32), 5),
        ("RocketTransformer.transform (4x16x656, K=20)", lambda: rocket.transform(X_rocket), 5),
        ("MiniRocketTransformer.fit_transform (4x16x656, K=20)", lambda: minirocket.fit_transform(X_rocket), 5),
        ("SpatialInterpolationAugmentor x50 (64x656)", lambda: [spatial.augment(trial) for _ in range(50)], 7),
    ]

    print(f"{'Benchmark':<54} {'Runs':>4} {'Median (ms)':>12} {'IQR (ms)':>10} {'Min-Max (ms)':>18}")
    print("-" * 102)
    for name, fn, runs in benchmarks:
        res = time_fn(fn, runs=runs, warmup=1)
        print(
            f"{name:<54} {res['runs']:>4d} {res['median_ms']:>12.2f} "
            f"{res['iqr_ms']:>10.2f} {res['min_ms']:>8.2f}-{res['max_ms']:<8.2f}"
        )


if __name__ == "__main__":
    main()
