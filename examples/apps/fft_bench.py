#!/usr/bin/env python3
"""Serial NumPy FFT workload. usage: fft_bench.py LOG2N REPEATS  (transform of 2**LOG2N complex points, REPEATS times)."""
import sys, time
import numpy as np
if len(sys.argv) < 3:
    sys.exit("usage: fft_bench.py LOG2N REPEATS")
n, reps = 2 ** int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(1)
a = rng.standard_normal(n) + 1j * rng.standard_normal(n)
t0 = time.perf_counter()
for _ in range(reps):
    b = np.fft.ifft(np.fft.fft(a))
t1 = time.perf_counter()
print(f"ERR={abs(b - a).max():.3e}")
print(f"ELAPSED_SEC={t1 - t0:.6f}")
