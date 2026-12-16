from concurrent.futures import ThreadPoolExecutor
import os
from statistics import median
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_DEFAULT_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import cuda.core as cu
import cupy as cp
import numpy as np

from cuda_code import Launch
from kernels.matrix_mul import MatrixMul

BLOCK = (16, 16)
TILE = 128


def threaded_matmul(pool, workers, a, b, out):
    n = len(a)
    jobs = []
    for worker in range(workers):
        rows = slice(worker * n // workers, (worker + 1) * n // workers)
        jobs.append(pool.submit(np.matmul, a[rows], b, out=out[rows]))
    for job in jobs:
        job.result()


def benchmark(n, workers, repeats, kernel, stream):
    rng = np.random.default_rng([42, n])
    a = rng.random((n, n), dtype=np.float32)
    b = rng.random((n, n), dtype=np.float32)
    cpu_out = np.empty_like(a)
    gpu_a, gpu_b, gpu_out = cp.asarray(a), cp.asarray(b), cp.empty_like(a)
    tiles = (n + TILE - 1) // TILE
    launch = Launch(stream, grid=(tiles, tiles), block=BLOCK)
    start, end = cp.cuda.Event(), cp.cuda.Event()
    cpu_times, gpu_times = [], []

    workers = min(workers, n)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        threaded_matmul(pool, workers, a, b, cpu_out)
        kernel.matrix_mul(launch, gpu_a, gpu_b, gpu_out, n)
        stream.sync()

        for _ in range(repeats):
            begin = perf_counter()
            threaded_matmul(pool, workers, a, b, cpu_out)
            cpu_times.append((perf_counter() - begin) * 1000)

            start.record()
            kernel.matrix_mul(launch, gpu_a, gpu_b, gpu_out, n)
            end.record()
            end.synchronize()
            gpu_times.append(cp.cuda.get_elapsed_time(start, end))

    np.testing.assert_allclose(gpu_out.get(), cpu_out, rtol=1e-4, atol=1e-4)
    cpu_ms, gpu_ms = median(cpu_times), median(gpu_times)
    print(f"{n} × {n} | CPU ({workers} workers) {cpu_ms:.3f} ms | "
          f"CUDA {gpu_ms:.3f} ms | {cpu_ms / gpu_ms:.2f}× CPU/CUDA")


def test():
    sizes = (1000, 2000, 4000)
    workers = 8
    repeats = 5

    device = cu.Device()
    device.set_current()
    stream = device.create_stream()
    kernel = MatrixMul(device)

    print(f"{device.name} | median of {repeats} runs | GPU inputs already on device")
    with cp.cuda.Stream.from_external(stream):
        for n in sizes:
            benchmark(n, workers, repeats, kernel, stream)


if __name__ == "__main__":
    test()
