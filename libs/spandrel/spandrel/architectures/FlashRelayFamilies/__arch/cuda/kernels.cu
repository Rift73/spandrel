#include "common.cuh"

namespace fr_train {

// ===========================================================================
// 5b. Fused Tensor Core Q @ K^T -> IET Seed Tile Masses (ZERO 134MB score DRAM!)
// ===========================================================================
template <typename T>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1);

template <>
__device__ __forceinline__ void mma_m16n8k16_f32<__nv_bfloat16>(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <>
__device__ __forceinline__ void mma_m16n8k16_f32<__half>(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <typename T>
__global__ void iet_qk_to_masses_kernel(
    const T* __restrict__ q_iet,  // [M, 256, 32]
    const T* __restrict__ k_iet,  // [M, 1024, 32]
    float* __restrict__ masses,   // [M, 4] FP32
    int M,
    float scale) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;       // 0..255 (8 warps)
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31

    __shared__ __align__(16) T sm_k[64][40];  // 5,120 B (16B aligned rows)
    __shared__ float sm_out[8][4];

    const T* q_m = q_iet + static_cast<int64_t>(m) * (256 * 32);
    const T* k_m = k_iet + static_cast<int64_t>(m) * (1024 * 32);

    const int load_kr = tid >> 2;      // 0..63
    const int load_c8 = tid & 3;       // 0..3

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int gid = lane >> 2;         // 0..7
    const int t4 = lane & 3;           // 0..3
    // Each warp owns 32 query rows: 2 passes x 16 rows (r0..r3 per lane)
    const int r_base = warp * 32;
    const T* qp0 = q_m + (r_base + gid) * 32;
    const T* qp1 = q_m + (r_base + gid + 8) * 32;
    const T* qp2 = q_m + (r_base + 16 + gid) * 32;
    const T* qp3 = q_m + (r_base + 16 + gid + 8) * 32;

    const uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(qp0 + t4 * 2);
    const uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(qp1 + t4 * 2);
    const uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(qp0 + 8 + t4 * 2);
    const uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(qp1 + 8 + t4 * 2);
    const uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(qp0 + 16 + t4 * 2);
    const uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(qp1 + 16 + t4 * 2);
    const uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(qp0 + 24 + t4 * 2);
    const uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(qp1 + 24 + t4 * 2);

    const uint32_t b0_lo_q = *reinterpret_cast<const uint32_t*>(qp2 + t4 * 2);
    const uint32_t b1_lo_q = *reinterpret_cast<const uint32_t*>(qp3 + t4 * 2);
    const uint32_t b2_lo_q = *reinterpret_cast<const uint32_t*>(qp2 + 8 + t4 * 2);
    const uint32_t b3_lo_q = *reinterpret_cast<const uint32_t*>(qp3 + 8 + t4 * 2);
    const uint32_t b0_hi_q = *reinterpret_cast<const uint32_t*>(qp2 + 16 + t4 * 2);
    const uint32_t b1_hi_q = *reinterpret_cast<const uint32_t*>(qp3 + 16 + t4 * 2);
    const uint32_t b2_hi_q = *reinterpret_cast<const uint32_t*>(qp2 + 24 + t4 * 2);
    const uint32_t b3_hi_q = *reinterpret_cast<const uint32_t*>(qp3 + 24 + t4 * 2);

    float lse[4][4];
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        float m0 = -1e30f, s0 = 0.0f;
        float m1 = -1e30f, s1 = 0.0f;
        float m2 = -1e30f, s2 = 0.0f;
        float m3 = -1e30f, s3 = 0.0f;

        for (int ch = 0; ch < 4; ++ch) {
            const int k_off = (slot * 256 + ch * 64 + load_kr) * 32 + load_c8 * 8;
            *reinterpret_cast<Vec8<T>*>(&sm_k[load_kr][load_c8 * 8]) = ld_vec8_cs(k_m + k_off);
            __syncthreads();

            #pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
                const T* kp = &sm_k[kb * 8 + gid][0];
                const uint32_t kb0_lo = *reinterpret_cast<const uint32_t*>(kp + t4 * 2);
                const uint32_t kb1_lo = *reinterpret_cast<const uint32_t*>(kp + 8 + t4 * 2);
                const uint32_t kb0_hi = *reinterpret_cast<const uint32_t*>(kp + 16 + t4 * 2);
                const uint32_t kb1_hi = *reinterpret_cast<const uint32_t*>(kp + 24 + t4 * 2);

                // Pass 0: rows r0, r1
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                mma_m16n8k16_f32<T>(c0, c1, c2, c3, a0_lo, a1_lo, a2_lo, a3_lo, kb0_lo, kb1_lo);
                mma_m16n8k16_f32<T>(c0, c1, c2, c3, a0_hi, a1_hi, a2_hi, a3_hi, kb0_hi, kb1_hi);
                c0 *= scale; c1 *= scale; c2 *= scale; c3 *= scale;

                float bm0 = fmaxf(c0, c1);
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
                bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
                float nm0 = fmaxf(m0, bm0);
                float eo0 = (m0 > -1e20f) ? expf(m0 - nm0) : 0.0f;
                float p0 = expf(c0 - nm0) + expf(c1 - nm0);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
                s0 = s0 * eo0 + p0; m0 = nm0;

                float bm1 = fmaxf(c2, c3);
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
                bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));
                float nm1 = fmaxf(m1, bm1);
                float eo1 = (m1 > -1e20f) ? expf(m1 - nm1) : 0.0f;
                float p1 = expf(c2 - nm1) + expf(c3 - nm1);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
                s1 = s1 * eo1 + p1; m1 = nm1;

                // Pass 1: rows r2, r3
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k16_f32<T>(d0, d1, d2, d3, b0_lo_q, b1_lo_q, b2_lo_q, b3_lo_q, kb0_lo, kb1_lo);
                mma_m16n8k16_f32<T>(d0, d1, d2, d3, b0_hi_q, b1_hi_q, b2_hi_q, b3_hi_q, kb0_hi, kb1_hi);
                d0 *= scale; d1 *= scale; d2 *= scale; d3 *= scale;

                float bm2 = fmaxf(d0, d1);
                bm2 = fmaxf(bm2, __shfl_xor_sync(0xffffffffu, bm2, 1));
                bm2 = fmaxf(bm2, __shfl_xor_sync(0xffffffffu, bm2, 2));
                float nm2 = fmaxf(m2, bm2);
                float eo2 = (m2 > -1e20f) ? expf(m2 - nm2) : 0.0f;
                float p2 = expf(d0 - nm2) + expf(d1 - nm2);
                p2 += __shfl_xor_sync(0xffffffffu, p2, 1);
                p2 += __shfl_xor_sync(0xffffffffu, p2, 2);
                s2 = s2 * eo2 + p2; m2 = nm2;

                float bm3 = fmaxf(d2, d3);
                bm3 = fmaxf(bm3, __shfl_xor_sync(0xffffffffu, bm3, 1));
                bm3 = fmaxf(bm3, __shfl_xor_sync(0xffffffffu, bm3, 2));
                float nm3 = fmaxf(m3, bm3);
                float eo3 = (m3 > -1e20f) ? expf(m3 - nm3) : 0.0f;
                float p3 = expf(d2 - nm3) + expf(d3 - nm3);
                p3 += __shfl_xor_sync(0xffffffffu, p3, 1);
                p3 += __shfl_xor_sync(0xffffffffu, p3, 2);
                s3 = s3 * eo3 + p3; m3 = nm3;
            }
            __syncthreads();
        }
        lse[0][slot] = m0 + logf(s0);
        lse[1][slot] = m1 + logf(s1);
        lse[2][slot] = m2 + logf(s2);
        lse[3][slot] = m3 + logf(s3);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (t4 == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float l0 = lse[r][0], l1 = lse[r][1], l2 = lse[r][2], l3 = lse[r][3];
            const float m4 = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            const float e0 = expf(l0 - m4), e1 = expf(l1 - m4), e2 = expf(l2 - m4), e3 = expf(l3 - m4);
            const float inv = 1.0f / (e0 + e1 + e2 + e3);
            acc[0] += e0 * inv; acc[1] += e1 * inv; acc[2] += e2 * inv; acc[3] += e3 * inv;
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float ws = warp_sum(acc[s]);
        if (lane == 0) sm_out[warp][s] = ws;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_out[w][tid];
        masses[m * 4 + tid] = tot * (1.0f / 256.0f);
    }
#else
    // Portable SM75 fallback: 1 warp = 32 query rows, 32 lanes compute 2 keys each per 64-key chunk
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = warp * 32; r < warp * 32 + 32; ++r) {
        const T* qp = q_m + r * 32;
        float lse_s[4];
        for (int slot = 0; slot < 4; ++slot) {
            float ms = -1e30f, ss = 0.0f;
            for (int ch = 0; ch < 4; ++ch) {
                const int k_off = (slot * 256 + ch * 64 + load_kr) * 32 + load_c8 * 8;
                *reinterpret_cast<Vec8<T>*>(&sm_k[load_kr][load_c8 * 8]) =
                    *reinterpret_cast<const Vec8<T>*>(k_m + k_off);
                __syncthreads();
                float dot0 = 0.0f, dot1 = 0.0f;
                const T* kp0 = &sm_k[lane * 2][0];
                const T* kp1 = &sm_k[lane * 2 + 1][0];
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    float qv = to_f32(qp[d]);
                    dot0 = fmaf(qv, to_f32(kp0[d]), dot0);
                    dot1 = fmaf(qv, to_f32(kp1[d]), dot1);
                }
                dot0 *= scale; dot1 *= scale;
                float bm = warp_max(fmaxf(dot0, dot1));
                float nm = fmaxf(ms, bm);
                float eo = (ms > -1e20f) ? expf(ms - nm) : 0.0f;
                float ps = warp_sum(expf(dot0 - nm) + expf(dot1 - nm));
                ss = ss * eo + ps; ms = nm;
                __syncthreads();
            }
            lse_s[slot] = ms + logf(ss);
        }
        if (lane == 0) {
            const float m4 = fmaxf(fmaxf(lse_s[0], lse_s[1]), fmaxf(lse_s[2], lse_s[3]));
            const float e0 = expf(lse_s[0] - m4), e1 = expf(lse_s[1] - m4);
            const float e2 = expf(lse_s[2] - m4), e3 = expf(lse_s[3] - m4);
            const float inv = 1.0f / (e0 + e1 + e2 + e3);
            acc[0] += e0 * inv; acc[1] += e1 * inv; acc[2] += e2 * inv; acc[3] += e3 * inv;
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) sm_out[warp][s] = acc[s];
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm_out[w][tid];
        masses[m * 4 + tid] = tot * (1.0f / 256.0f);
    }
#endif
}


// ===========================================================================
// 7. Custom FlashAttention-Style Tensor Core W8 (64x64, D=32) Fwd & Bwd
//    Zero atomics, zero convert_dq, zero register spills (SM80..SM120).
// ===========================================================================
template <typename T>
__device__ __forceinline__ uint32_t w8_pack2_f32(float a, float b);

template <>
__device__ __forceinline__ uint32_t w8_pack2_f32<__nv_bfloat16>(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    Vec2<__nv_bfloat16> v;
    v.v[0] = from_f32<__nv_bfloat16>(a);
    v.v[1] = from_f32<__nv_bfloat16>(b);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

template <>
__device__ __forceinline__ uint32_t w8_pack2_f32<__half>(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ uint32_t w8_pack2_t(T a, T b) {
    Vec2<T> v;
    v.v[0] = a;
    v.v[1] = b;
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__global__ void w8_flash_fwd_kernel(
    const T* __restrict__ Q,   // [N, 64, 32]
    const T* __restrict__ K,   // [N, 64, 32]
    const T* __restrict__ V,   // [N, 64, 32]
    T* __restrict__ O,         // [N, 64, 32]
    float* __restrict__ LSE,   // [N, 64]
    int N,
    float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int w = blockIdx.x;
    if (w >= N) return;
    const int tid = threadIdx.x;    // 0..127 (4 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;      // 0..7
    const int t4 = lane & 3;        // 0..3

    __shared__ __align__(16) T sm_k[64][40];
    __shared__ __align__(16) T sm_vt[32][72];

    const int64_t base = static_cast<int64_t>(w) * (64 * 32);
    const T* qw = Q + base;
    const T* kw = K + base;
    const T* vw = V + base;
    T* ow = O + base;

    // Load K (2 Vec8/thread) and V^T (2 Vec8/thread)
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 2;
        const int c8 = idx & 3;
        *reinterpret_cast<Vec8<T>*>(&sm_k[r][c8 * 8]) = *reinterpret_cast<const Vec8<T>*>(kw + r * 32 + c8 * 8);
        const Vec8<T> vv = *reinterpret_cast<const Vec8<T>*>(vw + r * 32 + c8 * 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sm_vt[c8 * 8 + j][r] = vv.v[j];
    }
    __syncthreads();

    // Load Q[16, 32] into warp registers
    const int r0 = warp * 16 + gid;
    const T* qp0 = qw + r0 * 32;
    const T* qp1 = qw + (r0 + 8) * 32;
    const uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(qp0 + t4 * 2);
    const uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(qp1 + t4 * 2);
    const uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(qp0 + 8 + t4 * 2);
    const uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(qp1 + 8 + t4 * 2);
    const uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(qp0 + 16 + t4 * 2);
    const uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(qp1 + 16 + t4 * 2);
    const uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(qp0 + 24 + t4 * 2);
    const uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(qp1 + 24 + t4 * 2);

    float s[8][4];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        const T* kp = &sm_k[nb * 8 + gid][0];
        const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(kp + t4 * 2);
        const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(kp + 8 + t4 * 2);
        const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(kp + 16 + t4 * 2);
        const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(kp + 24 + t4 * 2);
        s[nb][0] = s[nb][1] = s[nb][2] = s[nb][3] = 0.0f;
        mma_m16n8k16_f32<T>(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);
        mma_m16n8k16_f32<T>(s[nb][0], s[nb][1], s[nb][2], s[nb][3], a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
        s[nb][0] *= scale; s[nb][1] *= scale; s[nb][2] *= scale; s[nb][3] *= scale;
    }

    float m0 = -1e30f, m1 = -1e30f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        m0 = fmaxf(m0, fmaxf(s[nb][0], s[nb][1]));
        m1 = fmaxf(m1, fmaxf(s[nb][2], s[nb][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        s[nb][0] = expf(s[nb][0] - m0); s[nb][1] = expf(s[nb][1] - m0);
        s[nb][2] = expf(s[nb][2] - m1); s[nb][3] = expf(s[nb][3] - m1);
        l0 += s[nb][0] + s[nb][1];
        l1 += s[nb][2] + s[nb][3];
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (t4 == 0) {
        LSE[static_cast<int64_t>(w) * 64 + r0] = m0 + logf(l0);
        LSE[static_cast<int64_t>(w) * 64 + r0 + 8] = m1 + logf(l1);
    }
    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;

    uint32_t pr[4][4];
    #pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        const int n0 = 2 * kb, n1 = 2 * kb + 1;
        pr[kb][0] = w8_pack2_f32<T>(s[n0][0] * inv0, s[n0][1] * inv0);
        pr[kb][1] = w8_pack2_f32<T>(s[n0][2] * inv1, s[n0][3] * inv1);
        pr[kb][2] = w8_pack2_f32<T>(s[n1][0] * inv0, s[n1][1] * inv0);
        pr[kb][3] = w8_pack2_f32<T>(s[n1][2] * inv1, s[n1][3] * inv1);
    }

    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const T* vp = &sm_vt[db * 8 + gid][kb * 16];
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(vp + t4 * 2);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(vp + 8 + t4 * 2);
            mma_m16n8k16_f32<T>(o0, o1, o2, o3, pr[kb][0], pr[kb][1], pr[kb][2], pr[kb][3], vb0, vb1);
        }
        *reinterpret_cast<uint32_t*>(ow + r0 * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(o0, o1);
        *reinterpret_cast<uint32_t*>(ow + (r0 + 8) * 32 + db * 8 + t4 * 2) = w8_pack2_f32<T>(o2, o3);
    }
#endif
}


// Not from the repository: the bounded Q/K norm of the later architecture (each head's 24
// channels times sqrt(2 / (1 + mean of squares))), on the 8 tokens a pack kernel holds in
// shared memory, so that it takes no pass of its own.
template <typename T>
__device__ __forceinline__ void qk_bound_norm(T (*sm)[448], float (*sums)[3], int tid) {
    const int p = tid / 24, c = tid % 24;
    Vec8<T>* const at = reinterpret_cast<Vec8<T>*>(&sm[p][c * 8]);
    float x[8];
    if (tid < 192) {
        const Vec8<T> v = *at;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { x[k] = to_f32(v.v[k]); sum += x[k] * x[k]; }
        sums[p * 8 + c / 3][c % 3] = sum;
    }
    __syncthreads();
    if (tid < 192) {
        const float* const s = sums[p * 8 + c / 3];
        const float scale = 1.41421356237309504880f * rsqrtf(1.0f + (s[0] + s[1] + s[2]) * (1.0f / 24.0f));
        Vec8<T> v;
        #pragma unroll
        for (int k = 0; k < 8; ++k) v.v[k] = from_f32<T>(x[k] * scale);
        *at = v;
    }
    __syncthreads();
}

template <typename T>
__global__ void qk_bound_norm_kernel(T* __restrict__ qkvg, int64_t rows) {   // [rows, 448], rows a multiple of 8
    __shared__ __align__(16) T sm[8][448];
    __shared__ float sums[64][3];
    const int tid = threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + tid / 24;
    if (tid < 192) *reinterpret_cast<Vec8<T>*>(&sm[tid / 24][tid % 24 * 8]) = ld_vec8_cs(qkvg + row * 448 + tid % 24 * 8);
    __syncthreads();
    qk_bound_norm(sm, sums, tid);
    if (tid < 192) st_vec8_cs(qkvg + row * 448 + tid % 24 * 8, *reinterpret_cast<const Vec8<T>*>(&sm[tid / 24][tid % 24 * 8]));
}

template <typename T>
__global__ void ln128_gain_fwd_kernel(
    const T* __restrict__ x,
    const float* __restrict__ w_raw,
    const float* __restrict__ b,
    T* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t M,
    int64_t x_row_stride,
    float w_gain,
    float eps) {
    // 128 threads = 8 half-warps = 8 rows/CTA; 16 lanes x Vec8 = 128 elems
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= M) return;

    const int c0 = lane * 8;
    const Vec8<T> xv = ld_vec8_cs(x + row * x_row_stride + c0);
    float xf[8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        xf[i] = to_f32(xv.v[i]);
        sum += xf[i];
    }
    const float mean = halfwarp_sum(sum) * (1.0f / 128.0f);

    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = xf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(halfwarp_sum(var_sum) * (1.0f / 128.0f) + eps);

    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(b + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(b + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };
    const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    Vec8<T> yv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yv.v[i] = from_f32<T>((xf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    st_vec8_cs(y + row * 128 + c0, yv);
}

template <typename T>
__global__ void res_ln128_gain_fwd_kernel(
    const T* __restrict__ x,
    const T* __restrict__ delta,
    const float* __restrict__ w_raw,
    const float* __restrict__ b,
    T* __restrict__ z_out,
    T* __restrict__ y_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t M,
    float w_gain,
    float eps) {
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= M) return;

    const int c0 = lane * 8;
    const Vec8<T> xv = ld_vec8_cs(x + row * 128 + c0);
    const Vec8<T> dv = ld_vec8_cs(delta + row * 128 + c0);

    Vec8<T> zv;
    float zf[8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        zv.v[i] = from_f32<T>(to_f32(xv.v[i]) + to_f32(dv.v[i]));
        zf[i] = to_f32(zv.v[i]);  // Exact low-precision rounding before LN32
        sum += zf[i];
    }
    st_vec8_cs(z_out + row * 128 + c0, zv);

    const float mean = halfwarp_sum(sum) * (1.0f / 128.0f);
    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = zf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(halfwarp_sum(var_sum) * (1.0f / 128.0f) + eps);
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(b + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(b + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };
    const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    Vec8<T> yv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        yv.v[i] = from_f32<T>((zf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    st_vec8_cs(y_out + row * 128 + c0, yv);
}

template <typename T>
__global__ void gelu_split_ln128_fwd_kernel(
    const T* __restrict__ fc1,
    const float* __restrict__ w_raw,
    const float* __restrict__ b,
    T* __restrict__ a_out,
    T* __restrict__ gn_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t M,
    float w_gain,
    float eps) {
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + hw;
    if (row >= M) return;

    const int c0 = lane * 8;
    const T* row_ptr = fc1 + row * 256;

    // Branch a: [0..127]
    const Vec8<T> xa = ld_vec8_cs(row_ptr + c0);
    Vec8<T> ao;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ao.v[i] = from_f32<T>(gelu_f32(to_f32(xa.v[i])));
    }
    st_vec8_cs(a_out + row * 128 + c0, ao);

    // Branch g: [128..255] -> GELU -> exact low-prec round -> FP32 LayerNorm32
    const Vec8<T> xg = ld_vec8_cs(row_ptr + 128 + c0);
    float gf[8];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        T gq = from_f32<T>(gelu_f32(to_f32(xg.v[i])));
        gf[i] = to_f32(gq);
        sum += gf[i];
    }
    const float mean = halfwarp_sum(sum) * (1.0f / 128.0f);
    float var_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = gf[i] - mean;
        var_sum += d * d;
    }
    const float rstd = rsqrtf(halfwarp_sum(var_sum) * (1.0f / 128.0f) + eps);
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const float4 w0 = *reinterpret_cast<const float4*>(w_raw + c0);
    const float4 w1 = *reinterpret_cast<const float4*>(w_raw + c0 + 4);
    const float4 b0 = *reinterpret_cast<const float4*>(b + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(b + c0 + 4);
    const float wg[8] = {
        w0.x * w_gain, w0.y * w_gain, w0.z * w_gain, w0.w * w_gain,
        w1.x * w_gain, w1.y * w_gain, w1.z * w_gain, w1.w * w_gain
    };
    const float bf[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

    Vec8<T> gnv;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gnv.v[i] = from_f32<T>((gf[i] - mean) * rstd * wg[i] + bf[i]);
    }
    st_vec8_cs(gn_out + row * 128 + c0, gnv);
}

template <typename T>
__global__ void dw3x3_mul_nhwc_fwd_kernel(
    const T* __restrict__ gn,
    const T* __restrict__ a,
    const float* __restrict__ w_raw,  // [128, 9]
    const float* __restrict__ bias,   // [128]
    T* __restrict__ out,
    int B, int H, int W,
    int nty, int ntx,
    float dw_gain) {
    const int cg = blockIdx.y;  // 0..1 (64 channels per group -> 100% 128B Vec2 coalesced!)
    const int tile_idx = blockIdx.x;
    const int tiles_per_img = nty * ntx;
    const int b = tile_idx / tiles_per_img;
    const int rem = tile_idx - b * tiles_per_img;
    const int ty = rem / ntx;
    const int tx = rem - ty * ntx;
    const int y0 = ty * 8;
    const int x0 = tx * 8;

    const int tid = threadIdx.x;  // 0..255
    const int lc2 = tid & 31;     // 0..31 channel-pair within 64-ch group
    const int lc = lc2 * 2;       // 0,2,4..62
    const int row_y = tid >> 5;   // 0..7
    const int c0 = cg * 64 + lc;

    __shared__ __align__(16) T sm_gn[10][10][64];

    const int64_t img_off = static_cast<int64_t>(b) * H * W * 128 + cg * 64;
    const T zero_t = from_f32<T>(0.0f);
    // Vectorized 128-bit Vec8<T> halo load: 100 pixels x 8 Vec8 = 800 loads across 256 threads
    for (int idx = tid; idx < 800; idx += 256) {
        const int pix = idx >> 3;
        const int c8 = idx & 7;
        const int hy = pix / 10;
        const int hx = pix - hy * 10;
        const int gy = y0 + hy - 1;
        const int gx = x0 + hx - 1;
        Vec8<T> v;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            v = ld_vec8_cs(gn + img_off + (static_cast<int64_t>(gy) * W + gx) * 128 + c8 * 8);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) v.v[k] = zero_t;
        }
        *reinterpret_cast<Vec8<T>*>(&sm_gn[hy][hx][c8 * 8]) = v;
    }
    __syncthreads();

    float wf0[9], wf1[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        wf0[k] = to_f32(from_f32<T>(w_raw[c0 * 9 + k] * dw_gain));
        wf1[k] = to_f32(from_f32<T>(w_raw[(c0 + 1) * 9 + k] * dw_gain));
    }
    const float bf0 = to_f32(from_f32<T>(bias[c0]));
    const float bf1 = to_f32(from_f32<T>(bias[c0 + 1]));

    const int gy = y0 + row_y;
    if (gy < H) {
        #pragma unroll
        for (int ix = 0; ix < 8; ++ix) {
            const int gx = x0 + ix;
            if (gx < W) {
                float acc0 = bf0, acc1 = bf1;
                #pragma unroll
                for (int dy = 0; dy < 3; ++dy) {
                    #pragma unroll
                    for (int dx = 0; dx < 3; ++dx) {
                        const Vec2<T> gv = *reinterpret_cast<const Vec2<T>*>(&sm_gn[row_y + dy][ix + dx][lc]);
                        const int tap = dy * 3 + dx;
                        acc0 = fmaf(to_f32(gv.v[0]), wf0[tap], acc0);
                        acc1 = fmaf(to_f32(gv.v[1]), wf1[tap], acc1);
                    }
                }
                const float vq0 = to_f32(from_f32<T>(acc0));
                const float vq1 = to_f32(from_f32<T>(acc1));
                const int64_t pix_off = img_off + (static_cast<int64_t>(gy) * W + gx) * 128 + lc;
                const Vec2<T> av = ld_vec2_cs(a + pix_off);
                Vec2<T> ov;
                ov.v[0] = from_f32<T>(to_f32(av.v[0]) * vq0);
                ov.v[1] = from_f32<T>(to_f32(av.v[1]) * vq1);
                st_vec2_cs(out + pix_off, ov);
            }
        }
    }
}

template <typename T>
__global__ void unpack_gate_std_smem8_fwd_kernel(
    const T* __restrict__ o_near, const T* __restrict__ o_far,
    const T* __restrict__ gate, T* __restrict__ gated_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n,
    int pt_f, int pl_f, int nh_f, int nw_f) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm_g[8][128];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    reinterpret_cast<Vec8<T>*>(&sm_g[0][0])[tid] = ld_vec8_cs(gate + base_pix * 128 + tid * 8);
    __syncthreads();

    const int gh = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + (py >> 3)) * nw_n + (px >> 3);
        ov = ld_vec8_cs(o_near + ((wid * n_near + gh) * 64 + (((py & 7) << 3) | (px & 7))) * 32 + c8 * 8);
    } else {
        const int fh = gh - n_near;
        const int py = y + pt_f, px = x + pl_f;
        const int64_t wid = (static_cast<int64_t>(b) * nh_f + (py >> 5)) * nw_f + (px >> 5);
        ov = ld_vec8_cs(o_far + ((wid * n_far + fh) * 1024 + (((py & 31) << 5) | (px & 31))) * 32 + c8 * 8);
    }
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]) = out;
    __syncthreads();
    st_vec8_cs(gated_out + base_pix * 128 + tid * 8, reinterpret_cast<const Vec8<T>*>(&sm_g[0][0])[tid]);
}

template <typename T>
__global__ void pack_window_qkv_fwd_kernel(
    const T* __restrict__ qkvg,     // [B, H, W, 448]
    const float* __restrict__ pq,   // [n_h, L, 8]
    const float* __restrict__ pk,   // [n_h, L, 8]
    T* __restrict__ q_out,          // [B*nh*nw, n_h, L, 32]
    T* __restrict__ k_out,          // [B*nh*nw, n_h, L, 32]
    T* __restrict__ v_out,          // [B*nh*nw, n_h, L, 32]
    int B, int H, int W,
    int ws, int pt, int pb, int pl, int pr,
    int nh, int nw,
    int head_start, int n_h) {
    const int L = ws * ws;
    const int64_t total_toks = static_cast<int64_t>(B) * nh * nw * n_h * L;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);  // 0,1,2,3 -> 8 elements each
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok % L);
    int64_t rem = tok / L;
    const int lh = static_cast<int>(rem % n_h);
    rem /= n_h;
    const int wx = static_cast<int>(rem % nw);
    rem /= nw;
    const int wy = static_cast<int>(rem % nh);
    const int b = static_cast<int>(rem / nh);

    const int ly = pos / ws;
    const int lx = pos - ly * ws;
    const int y = mirror_idx(wy * ws + ly, H, pt, pb);
    const int x = mirror_idx(wx * ws + lx, W, pl, pr);
    const int gh = head_start + lh;

    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
    const int64_t out_off = tok * 32 + c8 * 8;

    // V always reads 32 channels (c8 = 0..3)
    st_vec8_cs(v_out + out_off, ld_vec8_cs(qkvg + pix_off + 192 + gh * 32 + c8 * 8));

    if (c8 < 3) {
        st_vec8_cs(q_out + out_off, ld_vec8_cs(qkvg + pix_off + gh * 24 + c8 * 8));
        st_vec8_cs(k_out + out_off, ld_vec8_cs(qkvg + pix_off + 96 + gh * 24 + c8 * 8));
    } else {
        const float* pq_p = pq + (static_cast<int64_t>(lh) * L + pos) * 8;
        const float* pk_p = pk + (static_cast<int64_t>(lh) * L + pos) * 8;
        Vec8<T> qv, kv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qv.v[i] = from_f32<T>(pq_p[i]);
            kv.v[i] = from_f32<T>(pk_p[i]);
        }
        st_vec8_cs(q_out + out_off, qv);
        st_vec8_cs(k_out + out_off, kv);
    }
}

template <typename T>
__global__ void copy_gate_from_qkvg_kernel(
    const T* __restrict__ qkvg,   // [B, H, W, 448]
    T* __restrict__ gate_out,     // [B, H, W, 128]
    int64_t num_pixels) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pix = idx >> 4;   // 16 Vec8 per pixel (128 elems)
    const int c8 = static_cast<int>(idx & 15);
    if (pix >= num_pixels) return;
    st_vec8_cs(gate_out + pix * 128 + c8 * 8, ld_vec8_cs(qkvg + pix * 448 + 320 + c8 * 8));
}

template <typename T>
__global__ void iet_pack_q_fwd_kernel(
    const T* __restrict__ qkvg,       // [B, H, W, 448]
    const float* __restrict__ pq_loc, // [nf, 256, 8]
    T* __restrict__ q_iet,            // [B*nf*nt, 1, 256, 32]
    int B, int H, int W,
    int pb, int pr, int th, int tw,
    int head_start, int nf) {
    const int nt = th * tw;
    const int64_t total_toks = static_cast<int64_t>(B) * nf * nt * 256;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok & 255);
    int64_t rem = tok >> 8;
    const int tq = static_cast<int>(rem % nt);
    rem /= nt;
    const int fh = static_cast<int>(rem % nf);
    const int b = static_cast<int>(rem / nf);

    const int64_t out_off = tok * 32 + c8 * 8;
    if (c8 < 3) {
        const int ty = tq / tw, tx = tq % tw;
        const int py = ty * 16 + (pos >> 4);
        const int px = tx * 16 + (pos & 15);
        const int y = mirror_idx(py, H, 0, pb);
        const int x = mirror_idx(px, W, 0, pr);
        const int gh = head_start + fh;
        const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
        *reinterpret_cast<Vec8<T>*>(q_iet + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + gh * 24 + c8 * 8);
    } else {
        const float* p = pq_loc + (static_cast<int64_t>(fh) * 256 + pos) * 8;
        Vec8<T> qv;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv.v[i] = from_f32<T>(p[i]);
        *reinterpret_cast<Vec8<T>*>(q_iet + out_off) = qv;
    }
}

template <typename T>
__global__ void iet_pack_kv_rot_fwd_kernel(
    const T* __restrict__ qkvg,       // [B, H, W, 448]
    const int64_t* __restrict__ tile_ids, // [B, nf, nt, 4]
    const float* __restrict__ pk_loc, // [nf, 256, 8]
    const float* __restrict__ cy,     // [nf, 2*th-1, 4]
    const float* __restrict__ sy,
    const float* __restrict__ cx,     // [nf, 2*tw-1, 4]
    const float* __restrict__ sx,
    T* __restrict__ k_iet,            // [B*nf*nt, 1, 1024, 32]
    T* __restrict__ v_iet,            // [B*nf*nt, 1, 1024, 32]
    int B, int H, int W,
    int pb, int pr, int th, int tw,
    int head_start, int nf) {
    const int nt = th * tw;
    const int64_t total_toks = static_cast<int64_t>(B) * nf * nt * 1024;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tok = idx >> 2;
    const int c8 = static_cast<int>(idx & 3);
    if (tok >= total_toks) return;

    const int pos = static_cast<int>(tok & 255);
    const int slot = static_cast<int>((tok >> 8) & 3);
    int64_t rem = tok >> 10;
    const int tq = static_cast<int>(rem % nt);
    rem /= nt;
    const int fh = static_cast<int>(rem % nf);
    const int b = static_cast<int>(rem / nf);

    const int tk = static_cast<int>(tile_ids[((static_cast<int64_t>(b) * nf + fh) * nt + tq) * 4 + slot]);
    const int ky_t = tk / tw, kx_t = tk % tw;
    const int py = ky_t * 16 + (pos >> 4);
    const int px = kx_t * 16 + (pos & 15);
    const int y = mirror_idx(py, H, 0, pb);
    const int x = mirror_idx(px, W, 0, pr);
    const int gh = head_start + fh;
    const int64_t pix_off = ((static_cast<int64_t>(b) * H + y) * W + x) * 448;
    const int64_t out_off = tok * 32 + c8 * 8;

    *reinterpret_cast<Vec8<T>*>(v_iet + out_off) =
        *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 192 + gh * 32 + c8 * 8);

    if (c8 < 3) {
        *reinterpret_cast<Vec8<T>*>(k_iet + out_off) =
            *reinterpret_cast<const Vec8<T>*>(qkvg + pix_off + 96 + gh * 24 + c8 * 8);
    } else {
        const int qy_t = tq / tw, qx_t = tq % tw;
        const int dy = (ky_t - qy_t) + (th - 1);
        const int dx = (kx_t - qx_t) + (tw - 1);
        const int ny_tbl = 2 * th - 1;
        const int nx_tbl = 2 * tw - 1;
        const float* cy_p = cy + (fh * ny_tbl + dy) * 4;
        const float* sy_p = sy + (fh * ny_tbl + dy) * 4;
        const float* cx_p = cx + (fh * nx_tbl + dx) * 4;
        const float* sx_p = sx + (fh * nx_tbl + dx) * 4;
        const float* pkl = pk_loc + (fh * 256 + pos) * 8;
        Vec8<T> kv;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float rc = cy_p[c] * cx_p[c] - sy_p[c] * sx_p[c];
            float rs = sy_p[c] * cx_p[c] + cy_p[c] * sx_p[c];
            float cl = pkl[c], sl = pkl[4 + c];
            kv.v[c] = from_f32<T>(cl * rc - sl * rs);
            kv.v[4 + c] = from_f32<T>(sl * rc + cl * rs);
        }
        *reinterpret_cast<Vec8<T>*>(k_iet + out_off) = kv;
    }
}

template <typename T>
__global__ void iet_unpack_gate_smem8_fwd_kernel(
    const T* __restrict__ o_near, const T* __restrict__ o_iet,
    const T* __restrict__ gate, T* __restrict__ gated_out,
    int B, int H, int W, int n_near, int n_far,
    int pt_n, int pl_n, int nh_n, int nw_n, int th, int tw) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm_g[8][128];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    reinterpret_cast<Vec8<T>*>(&sm_g[0][0])[tid] = ld_vec8_cs(gate + base_pix * 128 + tid * 8);
    __syncthreads();

    const int gh = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    Vec8<T> ov;
    if (gh < n_near) {
        const int py = y + pt_n, px = x + pl_n;
        const int64_t wid = (static_cast<int64_t>(b) * nh_n + (py >> 3)) * nw_n + (px >> 3);
        ov = ld_vec8_cs(o_near + ((wid * n_near + gh) * 64 + (((py & 7) << 3) | (px & 7))) * 32 + c8 * 8);
    } else {
        const int fh = gh - n_near;
        const int ty = y >> 4, ly = y & 15;
        const int tx = x0 >> 4, lx = (x0 & 15) + p;
        const int nt = th * tw;
        const int tq = ty * tw + tx;
        const int64_t off = (((static_cast<int64_t>(b) * n_far + fh) * nt + tq) * 256 + ((ly << 4) | lx)) * 32 + c8 * 8;
        ov = ld_vec8_cs(o_iet + off);
    }
    const Vec8<T> gv = *reinterpret_cast<const Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]);
    Vec8<T> out;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float sig = to_f32(from_f32<T>(sigmoid_f32(to_f32(gv.v[k]))));
        out.v[k] = from_f32<T>(to_f32(ov.v[k]) * sig);
    }
    *reinterpret_cast<Vec8<T>*>(&sm_g[p][gh * 32 + c8 * 8]) = out;
    __syncthreads();
    st_vec8_cs(gated_out + base_pix * 128 + tid * 8, reinterpret_cast<const Vec8<T>*>(&sm_g[0][0])[tid]);
}

template <typename T, bool PADDED>
__global__ void bifocal_pack_std_smem8_fwd_kernel(
    const T* __restrict__ qkvg,     // [B, H, W, 448]
    const float* __restrict__ pq_n, // [nn, 64, 8]
    const float* __restrict__ pk_n, // [nn, 64, 8]
    const float* __restrict__ pq_f, // [nf, 1024, 8] (may be null if n_far==0)
    const float* __restrict__ pk_f, // [nf, 1024, 8]
    T* __restrict__ q_n, T* __restrict__ k_n, T* __restrict__ v_n,
    T* __restrict__ q_f, T* __restrict__ k_f, T* __restrict__ v_f,
    T* __restrict__ gate_out,
    int B, int H, int W,
    int n_near, int n_far,
    int pt_n, int pb_n, int pl_n, int pr_n, int nh_n, int nw_n,
    int pt_f, int pb_f, int pl_f, int pr_f, int nh_f, int nw_f) {
    const int64_t strip = blockIdx.x;
    const int strips_w = W >> 3;
    const int sx = static_cast<int>(strip % strips_w);
    const int64_t rem = strip / strips_w;
    const int y = static_cast<int>(rem % H);
    const int b = static_cast<int>(rem / H);
    const int x0 = sx << 3;
    const int tid = threadIdx.x;

    __shared__ __align__(16) T sm[8][448];
    __shared__ float sums[64][3];
    const int64_t base_pix = (static_cast<int64_t>(b) * H + y) * W + x0;
    const Vec8<T>* src8 = reinterpret_cast<const Vec8<T>*>(qkvg + base_pix * 448);
    Vec8<T>* sm8 = reinterpret_cast<Vec8<T>*>(&sm[0][0]);
    for (int i = tid; i < 448; i += 256) {
        sm8[i] = ld_vec8_cs(reinterpret_cast<const T*>(src8 + i));
    }
    __syncthreads();
    qk_bound_norm(sm, sums, tid);

    if (tid < 128) {
        const int p = tid >> 4, c8 = tid & 15;
        st_vec8_cs(gate_out + (base_pix + p) * 128 + c8 * 8,
                   *reinterpret_cast<const Vec8<T>*>(&sm[p][320 + c8 * 8]));
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p = lane >> 2;
    const int c8 = lane & 3;
    const int x = x0 + p;

    for (int task = warp; task < 12; task += 8) {
        const int kind = task >> 2;
        const int gh = task & 3;
        Vec8<T> val;
        if (kind == 2) {
            val = *reinterpret_cast<const Vec8<T>*>(&sm[p][192 + gh * 32 + c8 * 8]);
        } else if (c8 < 3) {
            val = *reinterpret_cast<const Vec8<T>*>(&sm[p][kind * 96 + gh * 24 + c8 * 8]);
        }
        if (!PADDED) {
            if (gh < n_near) {
                const int wy = y >> 3, ly = y & 7, wx = x0 >> 3;
                const int pos = (ly << 3) | p;
                if (kind < 2 && c8 == 3) {
                    const float* fp = (kind == 0 ? pq_n : pk_n) + (static_cast<int64_t>(gh) * 64 + pos) * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) val.v[k] = from_f32<T>(fp[k]);
                }
                const int64_t wid = (static_cast<int64_t>(b) * nh_n + wy) * nw_n + wx;
                T* dst = (kind == 0) ? q_n : ((kind == 1) ? k_n : v_n);
                st_vec8_cs(dst + ((wid * n_near + gh) * 64 + pos) * 32 + c8 * 8, val);
            } else {
                const int fh = gh - n_near;
                const int wy = y >> 5, ly = y & 31, wx = x0 >> 5, lx = (x0 & 31) + p;
                const int pos = (ly << 5) | lx;
                if (kind < 2 && c8 == 3) {
                    const float* fp = (kind == 0 ? pq_f : pk_f) + (static_cast<int64_t>(fh) * 1024 + pos) * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) val.v[k] = from_f32<T>(fp[k]);
                }
                const int64_t wid = (static_cast<int64_t>(b) * nh_f + wy) * nw_f + wx;
                T* dst = (kind == 0) ? q_f : ((kind == 1) ? k_f : v_f);
                st_vec8_cs(dst + ((wid * n_far + fh) * 1024 + pos) * 32 + c8 * 8, val);
            }
        } else {
            const bool is_near = (gh < n_near);
            const int lh = is_near ? gh : (gh - n_near);
            const int sh_ws = is_near ? 3 : 5;
            const int msk_ws = is_near ? 7 : 31;
            const int L = is_near ? 64 : 1024;
            const int pt = is_near ? pt_n : pt_f, pb = is_near ? pb_n : pb_f;
            const int pl = is_near ? pl_n : pl_f, pr = is_near ? pr_n : pr_f;
            const int nh = is_near ? nh_n : nh_f, nw = is_near ? nw_n : nw_f;
            const int n_h = is_near ? n_near : n_far;
            const float* fbase = is_near
                ? ((kind == 0) ? pq_n : pk_n)
                : ((kind == 0) ? pq_f : pk_f);
            T* dst = is_near
                ? ((kind == 0) ? q_n : ((kind == 1) ? k_n : v_n))
                : ((kind == 0) ? q_f : ((kind == 1) ? k_f : v_f));

            const MirrorImgs my = mirror_inverse_fast(y, H, pt, pb);
            const MirrorImgs mx = mirror_inverse_fast(x, W, pl, pr);
            for (int iy = 0; iy < my.cnt; ++iy) {
                const int py = my.get(iy);
                const int wy = py >> sh_ws, ly = py & msk_ws;
                for (int ix = 0; ix < mx.cnt; ++ix) {
                    const int px = mx.get(ix);
                    const int wx = px >> sh_ws, lx = px & msk_ws;
                    const int pos = (ly << sh_ws) | lx;
                    Vec8<T> outv = val;
                    if (kind < 2 && c8 == 3) {
                        const float* fp = fbase + (static_cast<int64_t>(lh) * L + pos) * 8;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) outv.v[k] = from_f32<T>(fp[k]);
                    }
                    const int64_t wid = (static_cast<int64_t>(b) * nh + wy) * nw + wx;
                    st_vec8_cs(dst + ((wid * n_h + lh) * L + pos) * 32 + c8 * 8, outv);
                }
            }
        }
    }
}

template __global__ void iet_qk_to_masses_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    float* __restrict__,
    int,
    float);

template __global__ void w8_flash_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    float* __restrict__,
    int,
    float);

template __global__ void ln128_gain_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    float* __restrict__,
    float* __restrict__,
    int64_t,
    int64_t,
    float,
    float);

template __global__ void res_ln128_gain_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    float* __restrict__,
    float* __restrict__,
    int64_t,
    float,
    float);

template __global__ void gelu_split_ln128_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    float* __restrict__,
    float* __restrict__,
    int64_t,
    float,
    float);

template __global__ void dw3x3_mul_nhwc_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    float);

template __global__ void unpack_gate_std_smem8_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int);

template __global__ void pack_window_qkv_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int);

template __global__ void copy_gate_from_qkvg_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    int64_t);

template __global__ void iet_pack_q_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int);

template __global__ void iet_pack_kv_rot_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const int64_t* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int);

template __global__ void iet_unpack_gate_smem8_fwd_kernel<__nv_bfloat16>(
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    const __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int);

template __global__ void qk_bound_norm_kernel<__nv_bfloat16>(__nv_bfloat16* __restrict__, int64_t);

template __global__ void bifocal_pack_std_smem8_fwd_kernel<__nv_bfloat16, false>(
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int);

template __global__ void bifocal_pack_std_smem8_fwd_kernel<__nv_bfloat16, true>(
    const __nv_bfloat16* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    const float* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    __nv_bfloat16* __restrict__,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int);

}  // namespace fr_train
