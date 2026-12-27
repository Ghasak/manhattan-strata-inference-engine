// src/kernels/cuda/i8p_pascal.cuh - the Tesla P100 form of the int8 expert kernels (tile code 6): the same products as i8_kernel, on FP32 fma.
// Included by i8_expert.cuh (inside iq_kernels.cu's anonymous namespace) after i8h_volta.cuh; it uses the tile kernels' decode (i8_offs / i8_load / i8_pack /
// i8_convert), their activation image and their tile tables.  CUDA only; the device code is sm_60's: every other architecture compiles a trap.
//
// Why.  GP100 has no byte dot product (dp4a is emulated) and no matrix cores, but a full-rate FP32 fma.
//
// Exact, by construction (as i8h_volta.cuh): the int8 codes become FP32 integers, a sub-block's sum (32 products of at most 128 x 127) and its product with the
// format's integer scale stay below 2^24, so both are exact in any order; then acc = fmaf(t, base * d_x, acc), sub-block after sub-block, as i8_kernel does.  The
// output is bit-identical to i8_kernel's (native_i8_parity).
//
// Shape.  A block of 256 threads owns 64 weight rows (gate/up: 32 gate + the same 32 up) x 64 entries of one expert; each thread computes 4 x 4 of them.  K goes in
// stages of 128 values: a thread decodes ONE 32-value sub-block of one weight row, and reads one activation block, into registers; the 32 values of the sub-block being
// multiplied sit in shared memory as FP32, laid out [k][row] so that every read and write of a warp hits 32 different banks.  About 21 KB, two or more blocks per SM.
#pragma once

constexpr int I8P_BM = 64;   // entries of a tile

template <int T>
struct I8PSmem {
    static constexpr int GW = i8_gg_type(T) ? 0 : (i8_grid_words(T) + 3) / 4 * 4;   // a big grid is read from global memory (as I8Smem's GG)
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    // words; o_w, o_a and o_r stay adjacent: the gate/up epilogue lays its 64 x 65 sums over them
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + 32 * 64, o_r = o_a + 32 * I8P_BM, o_d = o_r + 64 * 4, o_src = o_d + I8P_BM, total = o_src + I8P_BM;
    static constexpr size_t bytes = (size_t) total * 4;
};
static_assert(I8PSmem<18>::bytes <= 32 * 1024 && I8PSmem<22>::bytes <= 32 * 1024 && I8PSmem<23>::bytes <= 32 * 1024 && I8PSmem<6>::bytes <= 32 * 1024 &&
              I8PSmem<20>::bytes <= 32 * 1024, "two blocks of the P100 form must fit the 64 KB of a GP100 multiprocessor");

// byte I of c (a code + 128) as FP32, exactly: the mantissa of 2^23 + code + 128, minus 2^23 + 128
template <int I>
__device__ __forceinline__ float i8p_cvt(uint32_t c) {
    return __uint_as_float(__byte_perm(c, 0x4B000000u, 0x7440u | (unsigned) I)) - 8388736.0f;
}

template <int T, bool GU>
__global__ void __launch_bounds__(I8_NT, 2)
i8p_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
           const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A,
           block_q8_1* __restrict__ hq, float* __restrict__ out, NativeExpertLayout L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    using SM = I8PSmem<T>;
    extern __shared__ uint4 i8_dyn[];
    uint32_t* const smem = (uint32_t*) i8_dyn;
    uint32_t* const s_grid = smem;
    uint32_t* const s_sg = smem + SM::o_sg;
    float* const s_w = (float*) (smem + SM::o_w);     // [k][weight row]
    float* const s_a = (float*) (smem + SM::o_a);     // [k][entry]
    uint4* const s_r = (uint4*) (smem + SM::o_r);     // {m0, m1, base, 0} of each weight row
    float* const s_ad = (float*) (smem + SM::o_d);    // the activation scale of each entry
    int* const s_src = (int*) (smem + SM::o_src);
    const uint32_t* const grid_rd = i8_gg_type(T) ? i8_grid_src<T>() : s_grid;

    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int e_lo = grp_start[lo] + (ti - tile_off[lo]) * I8P_BM;
    const int nv = min(grp_start[lo + 1] - e_lo, I8P_BM);
    I8P blob = i8_uniform(I8_GPTR(grp_ptr[lo]));
    const int tid = threadIdx.x;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = K / I8_KS;
    const size_t wrb = GU ? L.gu_row : L.d_row;

    if constexpr (i8_grid_words(T) > 4 && !i8_gg_type(T)) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < i8_grid_words(T); i += I8_NT) s_grid[i] = src[i];
    }
    if constexpr (i8_sign_type(T)) {   // as i8_kernel's table
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (T != 21 && T != 22) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    if (tid < I8P_BM) s_src[tid] = tid < nv ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    __syncthreads();

    // lane-unique row / entry (tid & 63); warps 2 b, 2 b + 1 hold sub-block b of the weights, the other half of the block its activations
    const int wr = tid & 63, wp = tid >> 6, ap = (wp + 2) & 3;
    uint32_t row_off;
    if constexpr (GU) row_off = (uint32_t) ((wr >= 32 ? L.up_off : (size_t) 0) + (size_t) (blockIdx.y * 32 + (wr & 31)) * wrb);
    else row_off = (uint32_t) (L.down_off + (size_t) (blockIdx.y * 64 + wr) * wrb);
    const I8Off woff = i8_offs<T>(row_off, wp);
    const int src = s_src[wr];
    I8P const abase = I8_GPTR(A) + (size_t) (src >= 0 ? src : 0) * (size_t) ((K / 32) * 36) + (size_t) ap * 36;

    const int ty = tid >> 4, tx = tid & 15;     // this thread's entries 4 ty .. +3 and weight rows 4 tx .. +3
    const bool on = 8 * (tid >> 5) < nv;        // a warp whose 8 entries are all empty only decodes (uniform per warp)
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    uint32_t wraw[I8NR<T>], ar[9];
    auto load = [&](int st) {
        i8_load<T>(blob, woff, st, wraw);
        I8P p = abase + (size_t) st * 144;
#pragma unroll
        for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
    };
    load(0);
    for (int st = 0; st < ns; ++st) {
        uint32_t q[8], a8[9];
        int m0, m1;
        float base;
        {
            uint32_t w[I8NW<T>];
            float minv = 0.0f;
            const int ibs = (st * 4 + wp) & 7;
            i8_pack<T>(wraw, ibs, w);
            i8_convert<T>(w, grid_rd, (const uint2*) s_sg, kv, q, m0, m1, base, ibs, &minv);
        }
#pragma unroll
        for (int k = 0; k < 9; ++k) a8[k] = ar[k];
        if (st + 1 < ns) load(st + 1);   // in flight while this stage computes
#pragma unroll 1
        for (int blk = 0; blk < 4; ++blk) {
            if (wp == blk) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t c = q[k] ^ 0x80808080u;
                    s_w[(4 * k + 0) * 64 + wr] = i8p_cvt<0>(c);
                    s_w[(4 * k + 1) * 64 + wr] = i8p_cvt<1>(c);
                    s_w[(4 * k + 2) * 64 + wr] = i8p_cvt<2>(c);
                    s_w[(4 * k + 3) * 64 + wr] = i8p_cvt<3>(c);
                }
                s_r[wr] = make_uint4((uint32_t) m0, (uint32_t) m1, __float_as_uint(base), 0u);
            } else if (ap == blk) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t c = a8[1 + k] ^ 0x80808080u;
                    s_a[(4 * k + 0) * 64 + wr] = i8p_cvt<0>(c);
                    s_a[(4 * k + 1) * 64 + wr] = i8p_cvt<1>(c);
                    s_a[(4 * k + 2) * 64 + wr] = i8p_cvt<2>(c);
                    s_a[(4 * k + 3) * 64 + wr] = i8p_cvt<3>(c);
                }
                s_ad[wr] = __uint_as_float(a8[0]);
            }
            __syncthreads();
            if (on) {
                float p[2][4][4];   // the sub-block's sums: values 0-15 and 16-31, or all 32 in p[0] for the one-scale formats
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) p[h][i][j] = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; ++k) {
                    const float4 av = *(const float4*) (s_a + k * 64 + 4 * ty), wv = *(const float4*) (s_w + k * 64 + 4 * tx);
                    const float x[4] = {av.x, av.y, av.z, av.w}, y[4] = {wv.x, wv.y, wv.z, wv.w};
                    const int h = i8_two_scales(T) && k >= 16 ? 1 : 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) p[h][i][j] = fmaf(x[i], y[j], p[h][i][j]);
                }
                const float4 dv = *(const float4*) (s_ad + 4 * ty);
                const float ax[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 rc = s_r[4 * tx + j];
                    const float b = __uint_as_float(rc.z);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float t;
                        if constexpr (i8_two_scales(T)) t = p[1][i][j] * (float) (int) rc.y + p[0][i][j] * (float) (int) rc.x;
                        else if constexpr (i8_unit_scale(T)) t = p[0][i][j];
                        else t = p[0][i][j] * (float) (int) rc.x;
                        acc[i][j] = fmaf(t, b * ax[i], acc[i][j]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (GU) {   // i8h_kernel's epilogue: F[row][entry], then SwiGLU and the q8_1 blocks of H
        float* const F = s_w;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) F[(4 * tx + j) * 65 + 4 * ty + i] = acc[i][j];
        __syncthreads();
        const int nb = (int) (L.n_ff / 32), lane = tid & 31, warp = tid >> 5;
        for (int e8 = 0; e8 < 8; ++e8) {   // warp w: entries 8 w .. 8 w + 7; lane: feature (gate row lane, up row 32 + lane)
            const int el = 8 * warp + e8;
            if (el >= nv) break;   // uniform per warp
            const float gv = F[lane * 65 + el], uv = F[(32 + lane) * 65 + el];
            const float h = (gv / (1.0f + __expf(-gv))) * uv;
            float amax = fabsf(h);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d_inv = 127.0f / amax;
            block_q8_1* hb = hq + (size_t) (e_lo + el) * nb + blockIdx.y;
            hb->qs[lane] = i8_code(h, d_inv, amax);
            if (lane == 0) i8_put_scale(hb, amax, d_inv);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = 4 * ty + i;
            if (col < nv) {
                float* o = out + (size_t) ent_idx[e_lo + col] * L.n_embd + (size_t) blockIdx.y * 64 + 4 * tx;
                *(float4*) o = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) tile_off; (void) ent_idx; (void) A; (void) hq; (void) out; (void) L;
    __trap();
#endif
}
