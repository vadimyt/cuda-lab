#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

#define MAX_BLOCK 1024  // max threads per block; a block's chunk is 2 elements per thread
#define MAX_PASSES 3    // max global passes one bitonic_global_passes launch can fuse

// x with a 0 bit inserted at position `bit` (a power of two); higher bits move up.
// insert_zero_bit(0b101, 0b010) == 0b1001
__device__ unsigned int insert_zero_bit(unsigned int x, unsigned int bit)
{
    return ((x & ~(bit - 1)) << 1) | (x & (bit - 1));
}

template <typename T>
__device__ void compare_swap(T& a, T& b, bool ascending)
{
    if ((a > b) == ascending) {
        const T tmp = a;
        a = b;
        b = tmp;
    }
}

// Thread t's pair for pass j inside a shared chunk starting at global index base.
template <typename T>
__device__ void pair_pass_shared(T* s, unsigned int t, unsigned int j, unsigned int k, unsigned int base)
{
    const unsigned int lo = insert_zero_bit(t, j);   // pair t of this pass: (lo, lo + j)
    compare_swap(s[lo], s[lo + j], ((base + lo) & k) == 0);
}

// @instantiate float
template <typename T>
__global__ void bitonic_sort_chunks(T* data, unsigned int n)
{
    __shared__ T s[2 * MAX_BLOCK];
    const unsigned int t = threadIdx.x;
    const unsigned int chunk = 2 * blockDim.x;
    const unsigned int base = blockIdx.x * chunk;          // this block's first element

    s[t] = data[base + t];                                 // thread t loads elements t and t+B:
    s[t + blockDim.x] = data[base + t + blockDim.x];       // neighbours read neighbours (coalesced)
    for (unsigned int k = 2; k <= chunk; k *= 2) {
        for (unsigned int j = k / 2; j > 0; j /= 2) {
            __syncthreads();                               // previous pass done in the whole block
            pair_pass_shared(s, t, j, k, base);
        }
    }
    __syncthreads();
    data[base + t] = s[t];
    data[base + t + blockDim.x] = s[t + blockDim.x];
}

// @instantiate float
template <typename T>
__global__ void bitonic_merge_chunks(T* data, unsigned int k, unsigned int n)
{
    __shared__ T s[2 * MAX_BLOCK];
    const unsigned int t = threadIdx.x;
    const unsigned int chunk = 2 * blockDim.x;
    const unsigned int base = blockIdx.x * chunk;

    s[t] = data[base + t];
    s[t + blockDim.x] = data[base + t + blockDim.x];
    for (unsigned int j = chunk / 2; j > 0; j /= 2) {
        __syncthreads();
        pair_pass_shared(s, t, j, k, base);
    }
    __syncthreads();
    data[base + t] = s[t];
    data[base + t + blockDim.x] = s[t + blockDim.x];
}

// @instantiate float
template <typename T>
__global__ void bitonic_global_passes(T* data, unsigned int j, unsigned int k, unsigned int n,
                                      unsigned int passes)
{
    constexpr int MAX_COUNT = 1 << MAX_PASSES;             // register slots per thread
    const unsigned int count = 1u << passes;               // slots actually used
    const unsigned int q = threadIdx.x + blockIdx.x * blockDim.x;  // group number
    if (q >= n >> passes) return;

    // Group q's first element: q with a 0 bit inserted at every pass distance
    // (smallest first, so later inserts don't move earlier ones).
    unsigned int base = q;
    #pragma unroll
    for (int p = MAX_PASSES - 1; p >= 0; --p)
        if (p < passes) base = insert_zero_bit(base, j >> p);

    // Element e of the group: bit b of e set -> add distance j >> (passes-1-b).
    T v[MAX_COUNT];
    unsigned int index[MAX_COUNT];
    #pragma unroll
    for (int e = 0; e < MAX_COUNT; ++e) {
        if (e >= count) break;
        unsigned int offset = 0;
        #pragma unroll
        for (int b = 0; b < MAX_PASSES; ++b)
            if (b < passes && (e & (1 << b))) offset += j >> (passes - 1 - b);
        index[e] = base + offset;
        v[e] = data[index[e]];                             // global -> registers
    }

    const bool ascending = (base & k) == 0;               // same for the whole group (k > j)
    #pragma unroll
    for (int b = MAX_PASSES - 1; b >= 0; --b) {            // pass with distance j >> (passes-1-b)
        if (b >= passes) continue;
        #pragma unroll
        for (int e = 0; e < MAX_COUNT; ++e)
            if (e < count && !(e & (1 << b))) compare_swap(v[e], v[e | (1 << b)], ascending);
    }

    #pragma unroll
    for (int e = 0; e < MAX_COUNT; ++e) {
        if (e >= count) break;
        data[index[e]] = v[e];                             // registers -> global
    }
}
