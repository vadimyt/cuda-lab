#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

// C[i] = A[i] + B[i] for every i < N.
// @instantiate float
template<typename T>
__global__ void vector_add(const T* A,
                           const T* B,
                           T* C,
                           size_t N) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    for (size_t i=tid; i<N; i+=gridDim.x*blockDim.x) {
        C[i] = A[i] + B[i];
    }
}
