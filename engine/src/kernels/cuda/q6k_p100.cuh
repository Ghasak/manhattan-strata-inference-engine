// src/kernels/cuda/q6k_p100.cuh - Q6_K decode GEMV (1-4 columns) for the Tesla P100 (compute capability 6.0).  Included by native_mmvq.cu before native_q6_k_mmvq.
//
// Why.  A Q6_K block is 210 bytes, so the kernels above read a row in 2-byte pieces and use emulated dp4a: a Tesla P100 reads Flash-Next's 2560 x 10240 projection at about
// 200 GB/s.  Here (the ring of the nc engine's k_q8p_mn_ring) a warp owns R rows and takes two blocks of each an iteration with one 16-byte load a lane into a double buffer in
// shared memory, the next iteration's loads in flight while this one's 16 weights a lane are widened to FP32 once and used for every column.
// The products and the sum of 16 are integers below 2^24: exact.  The sub-block terms are added in another order than the kernels above add them, so outputs differ from
// theirs by float rounding only (mmvq_il_parity --q6p100 bounds it).  STRATA_Q6_P100=0 turns it off.
#pragma once

namespace q6p100 {
constexpr int WPB = 8, SLOT = 28;   // warps a block; uint4 of one row's two blocks (420 bytes at any 4-byte alignment)

__device__ __forceinline__ uint4 ld16(const uint4* p) {
#if defined(__CUDA_ARCH__)
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w) : "l"(p));
    return z;
#else
    return *p;
#endif
}
// byte I of c as FP32 minus `bias`, exactly (the mantissa of 2^23 + byte)
template <int I>
__device__ __forceinline__ float widen(uint32_t c, float bias) {
    return __uint_as_float(__byte_perm(c, 0x4B000000u, 0x7440u | (unsigned) I)) - bias;
}
// four words from byte offset `at` (2-byte aligned) of a word-aligned shared buffer
__device__ __forceinline__ void words4(const uint32_t* s, int at, uint32_t (&o)[4]) {
    const uint32_t* a = s + (at >> 2);
    const uint32_t sh = (uint32_t) (at & 3) * 8u, a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4];
    o[0] = __funnelshift_r(a0, a1, sh);
    o[1] = __funnelshift_r(a1, a2, sh);
    o[2] = __funnelshift_r(a2, a3, sh);
    o[3] = __funnelshift_r(a3, a4, sh);
}
inline std::size_t smem_bytes(int nc, int r, int n_in) { return (std::size_t) nc * (std::size_t) (n_in + n_in / 32 * 4) + (std::size_t) WPB * 2 * r * SLOT * 16; }

template <int NC, int R>
__global__ void __launch_bounds__(WPB * WARP) kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ uint4 q6p_smem[];
    uint32_t* const sx = reinterpret_cast<uint32_t*>(q6p_smem);                          // [NC][n_in] int8 (xor 0x80)
    float* const sd = reinterpret_cast<float*>(sx + (std::size_t) NC * (n_in / 4));      // [NC][n_in / 32]
    uint4* const ring = reinterpret_cast<uint4*>(sd + (std::size_t) NC * (n_in / 32));   // [WPB][2][R][SLOT]
    const int nq = n_in / 32, nb = n_in / 256, n_it = (nb + 1) / 2;
    for (int i = int(threadIdx.x); i < NC * nq; i += WPB * WARP) {   // column i / nq, block i % nq
        const int* q = reinterpret_cast<const int*>(x[i].qs);
#pragma unroll
        for (int k = 0; k < 8; ++k) sx[i * 8 + k] = (uint32_t) q[k] ^ 0x80808080u;
        sd[i] = __low2float(x[i].ds);
    }
    __syncthreads();
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int row0 = (int(blockIdx.x) * WPB + warp) * R;
    if (row0 >= n_out) return;   // no block-wide barrier below
    const std::size_t rb = (std::size_t) nb * 210;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = w + (std::size_t) min(row0 + r, n_out - 1) * rb;
    uint4 pre[R];
    auto gload = [&](int it) {
        const int bytes = min(2, nb - 2 * it) * 210;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(wr[r]) + (std::size_t) it * 420;
            const uint4* s = reinterpret_cast<const uint4*>(a & ~(uintptr_t) 15) + lane;
            pre[r] = reinterpret_cast<uintptr_t>(s) < a + bytes ? ld16(s) : make_uint4(0, 0, 0, 0);
        }
    };
    uint4* const mine = ring + warp * 2 * R * SLOT;
    // the lane's 16 values: block lane / 16 of the pair, values 16 t .. +15 (half t / 8, quarter q of it, 16 h .. of the quarter)
    const int blk = lane >> 4, t = lane & 15, qr = (t >> 1) & 3;
    const int o_ql = 210 * blk + 64 * (t >> 3) + 32 * (qr & 1) + 16 * (t & 1), o_qh = 210 * blk + 128 + 32 * (t >> 3) + 16 * (t & 1);
    const int o_sc = 210 * blk + 192 + t, o_d = 210 * blk + 208, s_ql = 4 * (qr >> 1), s_qh = 2 * qr;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    gload(0);
#pragma unroll 1
    for (int it = 0; it < n_it; ++it) {
        uint4* const buf = mine + (it & 1) * R * SLOT;
        if (lane < SLOT) {
#pragma unroll
            for (int r = 0; r < R; ++r) buf[r * SLOT + lane] = pre[r];
        }
        __syncwarp();
        if (it + 1 < n_it) gload(it + 1);
        const int b = 2 * it + blk;
        if (b < nb) {
            float wf[R][16], dw[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* s = reinterpret_cast<const uint8_t*>(buf + r * SLOT);
                const int off = (int) ((reinterpret_cast<uintptr_t>(wr[r]) + (std::size_t) it * 420) & 15);
                uint32_t l4[4], h4[4];
                words4(reinterpret_cast<const uint32_t*>(s), off + o_ql, l4);
                words4(reinterpret_cast<const uint32_t*>(s), off + o_qh, h4);
                dw[r] = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(s + off + o_d))) * (float) reinterpret_cast<const int8_t*>(s)[off + o_sc];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t v = ((l4[i] >> s_ql) & 0x0F0F0F0Fu) | (((h4[i] >> s_qh) & 0x03030303u) << 4);
                    wf[r][4 * i] = widen<0>(v, 8388640.0f);   // code - 32
                    wf[r][4 * i + 1] = widen<1>(v, 8388640.0f);
                    wf[r][4 * i + 2] = widen<2>(v, 8388640.0f);
                    wf[r][4 * i + 3] = widen<3>(v, 8388640.0f);
                }
            }
            const int xq = 16 * b + t;   // 16-value piece of a column
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint4 xv = reinterpret_cast<const uint4*>(sx + c * (n_in / 4))[xq];
                const float dx = sd[c * nq + (xq >> 1)];
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                float s[R];
#pragma unroll
                for (int r = 0; r < R; ++r) s[r] = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float f[4] = {widen<0>(xw[i], 8388736.0f), widen<1>(xw[i], 8388736.0f), widen<2>(xw[i], 8388736.0f), widen<3>(xw[i], 8388736.0f)};
#pragma unroll
                    for (int r = 0; r < R; ++r)
#pragma unroll
                        for (int k = 0; k < 4; ++k) s[r] = fmaf(wf[r][4 * i + k], f[k], s[r]);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r][c] = fmaf(s[r], dw[r] * dx, acc[r][c]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = warp_sum(acc[r][c]);
            if (lane == 0 && row0 + r < n_out) y[(std::size_t) c * n_out + row0 + r] = v;
        }
}

inline bool on() {
    static const bool want = [] { const char* v = std::getenv("STRATA_Q6_P100"); return v == nullptr || v[0] != '0'; }();
    int dev = 0, major = 0, minor = 0;
    return want && cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 6 && minor == 0;
}
template <int NC>
inline void launch_nc(const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    constexpr int R = NC == 1 ? 4 : 2;
    kernel<NC, R><<<unsigned((n_out + WPB * R - 1) / (WPB * R)), WPB * WARP, smem_bytes(NC, R, n_in), s>>>(
        static_cast<const uint8_t*>(w), static_cast<const Q81Block*>(x), y, n_in, n_out);
}
// false: another card, or a shape these tiles do not take (the caller runs its usual kernel).  x: the plain q8_1 columns.
inline bool launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 1 || ncols > 4 || n_in % 256 != 0 || reinterpret_cast<std::uintptr_t>(w) % 4 != 0 || smem_bytes(ncols, 4, n_in) > 48 * 1024 || !on()) return false;
    if ((n_in / 256) % 2 != 0) return false;   // rows of whole block pairs keep every pair 4-byte aligned
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: launch_nc<1>(w, x, y, n_in, n_out, s); break;
        case 2: launch_nc<2>(w, x, y, n_in, n_out, s); break;
        case 3: launch_nc<3>(w, x, y, n_in, n_out, s); break;
        default: launch_nc<4>(w, x, y, n_in, n_out, s); break;
    }
    return true;
}
}  // namespace q6p100
