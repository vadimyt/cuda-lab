#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

// Матрица C делится на тайлы 128 × 128. Один тайл считает блок из 16 × 16 потоков.
__global__ void matrix_mul(const float* a, const float* b, float* c, int n) {
    constexpr int width = 128, depth = 16, stride = 16, outputs = width / stride;
    __shared__ float left[width][depth], right[depth][width];
    const int x = threadIdx.x, y = threadIdx.y;
    const int row0 = blockIdx.y * width, col0 = blockIdx.x * width;
    const int tid = y * stride + x;
    // Поток считает 8 × 8 элементов с шагом 16 по строкам и столбцам.
    float sums[outputs][outputs] = {};

    // На каждом шаге блок загружает 16 столбцов A и 16 строк B в общую память.
    for (int base = 0; base < n; base += depth) {
        #pragma unroll
        for (int part = 0; part < outputs; ++part) {
            const int index = part * stride * stride + tid;
            const int ar = index / depth, ak = index % depth;
            const int bk = index / width, bc = index % width;
            left[ar][ak] = row0 + ar < n && base + ak < n
                ? a[(size_t)(row0 + ar) * n + base + ak] : 0;
            right[bk][bc] = base + bk < n && col0 + bc < n
                ? b[(size_t)(base + bk) * n + col0 + bc] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < depth; ++k) {
            #pragma unroll
            for (int i = 0; i < outputs; ++i) {
                const float av = left[y + i * stride][k];
                #pragma unroll
                for (int j = 0; j < outputs; ++j)
                    sums[i][j] += av * right[k][x + j * stride];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < outputs; ++i) {
        const int row = row0 + y + i * stride;
        #pragma unroll
        for (int j = 0; j < outputs; ++j) {
            const int col = col0 + x + j * stride;
            if (row < n && col < n)
                c[(size_t)row * n + col] = sums[i][j];
        }
    }
}
