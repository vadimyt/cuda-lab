import time

import cuda.core as cu
import cupy as cp

from cuda_code import Launch
from kernels.vector_add import VectorAdd
from kernels.bitonic_sort import BitonicSort

DEBUG = False
MAX_BLOCK = 1024  # matches MAX_BLOCK in bitonic_sort.cu
MAX_PASSES = 3    # matches MAX_PASSES in bitonic_sort.cu


class BitonicSorter(BitonicSort):
    def sort(self, stream: cu.Stream, values: cp.ndarray,
             block: int = 512, max_passes: int = MAX_PASSES) -> cp.ndarray:
        n = values.size
        size = 1 << max(n - 1, 0).bit_length()
        data = cp.full(size, cp.inf, dtype=cp.float32)
        data[:n] = values
        if size < 2:
            return data[:n]

        assert block <= MAX_BLOCK and 1 <= max_passes <= MAX_PASSES
        chunk = min(2 * block, size)                    # elements per block (2 per thread)
        per_chunk = Launch(stream, grid=size // chunk, block=chunk // 2)

        # All k <= chunk: each chunk sorts itself.
        self.bitonic_sort_chunks(per_chunk, data, size)

        k = chunk * 2
        while k <= size:
            j = k // 2
            while j >= chunk:
                passes = min(max_passes, (j // chunk).bit_length())
                self.bitonic_global_passes(Launch.for_size(stream, size >> passes), data, j, k, size, passes)
                j >>= passes
            self.bitonic_merge_chunks(per_chunk, data, k, size)  # j = chunk/2 ... 1
            k *= 2
        return data[:n]

    def warmup(self, stream: cu.Stream, like: cp.ndarray | int, **sort_options: int) -> None:
        n = like if isinstance(like, int) else like.size
        self.sort(stream, cp.zeros(n, dtype=cp.float32), **sort_options)
        stream.sync()


def main(debug=DEBUG):
    dev = cu.Device()
    dev.set_current()
    print(f"current device: {dev.name}")
    if debug:
        print(f"specs: {'\n'.join(f'{k}: {getattr(dev, k)}' for k in dir(dev) if not k.startswith('_'))}")
    stream = dev.create_stream()

    vec = VectorAdd(dev, debug=debug)
    sorter = BitonicSorter(dev, debug=debug)

    with cp.cuda.Stream.from_external(stream):
        # Prepare input/output arrays (using CuPy)
        size = 2**23
        rng = cp.random.default_rng()
        a = rng.random(size, dtype=cp.float32)
        b = rng.random(size, dtype=cp.float32)
        c = cp.empty_like(a)
        print(a)
        print(b)

        vec.vector_add(Launch.for_size(stream, size), a, b, c, size)

        print(c)
        python_c=c.tolist()

        sorter.warmup(stream, c)

        start = time.perf_counter()
        c = sorter.sort(stream, c)
        stream.sync()
        end = time.perf_counter() - start
        print(c)

    print(f"gpu sort time: {end}")
    start = time.perf_counter()
    python_c.sort()
    end = time.perf_counter() - start
    print(f"cpu sort time: {end}")


if __name__ == "__main__":
    main()
