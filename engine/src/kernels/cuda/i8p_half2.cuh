// src/kernels/cuda/i8p_half2.cuh - the Tesla P100's FP16 form of the int8 expert kernels (tile code 7): i8p_kernel's tiles on HFMA2, two products an instruction.
// Included by i8_expert.cuh after i8p_pascal.cuh.  CUDA only; the device code is sm_60's: every other architecture compiles a trap.
//
// Idea/technique from Megla123/Scream-P100 (https://github.com/Megla123/Scream-P100, MIT License, Copyright (c) 2026 Megla123), engine/src/p100_iq_gemm.cuh: weights
// decoded into shared memory as FP16 values, FP16 activations, HFMA2 chains folded into FP32 sums every 64 values, each lane walking the slice from its own position.
// The code here is our own, on this file family's decode, activation image and tile tables, so it covers every format they do (Q5_0 included).
//
// NOT bit-identical to the other tiles: weights (code x scale), activations (code x scale) and the 32-step chains round to FP16, a relative 2^-11 a step, far below the
// int8 activations' own error (native_i8_parity bounds it against the grouped kernels).  Each entry's activations are divided by a power of two of their own first,
// so no size of them overflows FP16.  Deterministic: a row's walk starts at a position of its own, whatever its tile.
//
// Shape.  A block of 256 threads owns 128 weight rows (gate/up: 64 gate + the same 64 up) x 64 entries, a thread 8 x 4 of them; K goes in stages of 64 values.
// Gate/up: a thread's 8 rows are 4 gate rows and the same 4 up rows, so SwiGLU needs no exchange.  Under 32 KB of shared memory: two blocks per SM.
#pragma once

constexpr int I8Q_BM = 64;    // entries of a tile
constexpr int I8Q_LD = 18;    // uint2 per shared row: 16 + 2, so that a warp's consecutive rows are stored to different banks

template <int T>
struct I8QSmem {
    static constexpr int GW = i8_gg_type(T) ? 0 : (i8_grid_words(T) + 3) / 4 * 4;
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    // words; o_w and o_a stay adjacent: the gate/up epilogue lays 64 x 65 floats over them
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + 128 * I8Q_LD * 2, o_src = o_a + I8Q_BM * I8Q_LD * 2, o_sc = o_src + I8Q_BM, total = o_sc + I8Q_BM;
    static constexpr size_t bytes = (size_t) total * 4;
};
static_assert(I8QSmem<18>::bytes <= 32 * 1024 && I8QSmem<22>::bytes <= 32 * 1024 && I8QSmem<23>::bytes <= 32 * 1024 && I8QSmem<6>::bytes <= 32 * 1024 &&
              I8QSmem<20>::bytes <= 32 * 1024, "two blocks of the P100 FP16 form must fit the 64 KB of a GP100 multiprocessor");

template <int T, bool GU>
__global__ void __launch_bounds__(I8_NT, 2)
i8q_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
           const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A,
           block_q8_1* __restrict__ hq, float* __restrict__ out, NativeExpertLayout L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 600
    using SM = I8QSmem<T>;
    extern __shared__ uint4 i8_dyn[];
    uint32_t* const smem = (uint32_t*) i8_dyn;
    uint32_t* const s_grid = smem;
    uint32_t* const s_sg = smem + SM::o_sg;
    uint2* const s_w = (uint2*) (smem + SM::o_w);     // [weight row][16]: 4 halves each
    uint2* const s_a = (uint2*) (smem + SM::o_a);     // [entry][16]
    int* const s_src = (int*) (smem + SM::o_src);
    float* const s_sc = (float*) (smem + SM::o_sc);   // a power of two per entry above its largest activation: FP16 holds the row whatever its size
    const uint32_t* const grid_rd = i8_gg_type(T) ? i8_grid_src<T>() : s_grid;

    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int e_lo = grp_start[lo] + (ti - tile_off[lo]) * I8Q_BM;
    const int nv = min(grp_start[lo + 1] - e_lo, I8Q_BM);
    I8P blob = i8_uniform(I8_GPTR(grp_ptr[lo]));
    const int tid = threadIdx.x;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = K / 64;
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
    if (tid < I8Q_BM) s_src[tid] = tid < nv ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    __syncthreads();

    // loader: shared weight row wr, half `part` (32 values) of the stage; entry ae (threads 0-127) the same half of its activations
    const int wr = tid & 127, part = tid >> 7;
    uint32_t row_off;
    if constexpr (GU) row_off = (uint32_t) (((wr & 4) ? L.up_off : (size_t) 0) + (size_t) (blockIdx.y * 64 + 4 * (wr >> 3) + (wr & 3)) * wrb);
    else row_off = (uint32_t) (L.down_off + (size_t) (blockIdx.y * 128 + wr) * wrb);
    const I8Off woff0 = i8_offs<T>(row_off, part), woff1 = i8_offs<T>(row_off, part + 2);   // the 128-value stage's sub-blocks: even / odd stages of 64
    const int ae = tid & 63, apart = (tid >> 6) & 1;
    const bool aon = tid < 128 && ae < nv;
    I8P const abase = I8_GPTR(A) + (size_t) (aon ? s_src[ae] : 0) * (size_t) ((K / 32) * 36) + (size_t) apart * 36;
    {   // 127 x the row's largest block scale, rounded up to a power of two (exact to divide by and to multiply back)
        float* const s_m = (float*) s_a;
        float m = 0.0f;
        if (ae < nv) {
            I8P row = I8_GPTR(A) + (size_t) s_src[ae] * (size_t) ((K / 32) * 36);
            for (int b = tid >> 6; b < K / 32; b += 4) m = fmaxf(m, __uint_as_float(i8_ldw(row + (size_t) b * 36)));
        }
        s_m[tid] = m;
        __syncthreads();
        if (tid < I8Q_BM) {
            const uint32_t e = __float_as_uint(127.0f * fmaxf(fmaxf(s_m[tid], s_m[64 + tid]), fmaxf(s_m[128 + tid], s_m[192 + tid]))) & 0x7F800000u;
            s_sc[tid] = e == 0u ? 1.0f : 2.0f * __uint_as_float(e);
        }
        __syncthreads();
    }
    const float a_inv = __uint_as_float(0x7F000000u - __float_as_uint(s_sc[ae]));   // 1 / a power of two

    const int ty = tid >> 4, tx = tid & 15;     // this thread's entries 4 ty .. +3 and shared weight rows 8 tx .. +7
    const bool on = 8 * (tid >> 5) < nv;        // uniform per warp
    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[i][r] = 0.0f;

    uint32_t wraw[I8NR<T>], ar[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) ar[k] = 0u;
    auto load = [&](int st) {
        i8_load<T>(blob, (st & 1) ? woff1 : woff0, st >> 1, wraw);
        if (aon) {
            I8P p = abase + (size_t) st * 72;
#pragma unroll
            for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
        }
    };
    const auto dup = [](float f) { const __half h = __float2half_rn(f); return __halves2half2(h, h); };
    const auto scaled = [](uint32_t c, __half2 d) {   // four int8 codes x a scale
        const uint2 h = i8h_cvt4(c);
        const __half2 a = __hmul2(*(const __half2*) &h.x, d), b = __hmul2(*(const __half2*) &h.y, d);
        return make_uint2(*(const uint32_t*) &a, *(const uint32_t*) &b);
    };
    load(0);
    for (int st = 0; st < ns; ++st) {
        {
            uint32_t q[8], w[I8NW<T>];
            int m0, m1;
            float base, minv = 0.0f;
            const int ibs = (2 * st + part) & 7;
            i8_pack<T>(wraw, ibs, w);
            i8_convert<T>(w, grid_rd, (const uint2*) s_sg, kv, q, m0, m1, base, ibs, &minv);
            const __half2 d0 = dup(i8_unit_scale(T) ? base : base * (float) m0);
            const __half2 d1 = i8_two_scales(T) ? dup(base * (float) m1) : d0;
            uint2* const o = s_w + wr * I8Q_LD + part * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) o[k] = scaled(q[k], k < 4 ? d0 : d1);
        }
        if (tid < 128) {
            const __half2 d = dup(__uint_as_float(ar[0]) * a_inv);
            uint2* const o = s_a + ae * I8Q_LD + apart * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) o[k] = scaled(ar[1 + k], d);
        }
        __syncthreads();
        if (st + 1 < ns) load(st + 1);   // in flight while this stage computes
        if (on) {
            __half2 h[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int r = 0; r < 8; ++r) h[i][r] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            const uint2* const wp = s_w + 8 * tx * I8Q_LD;
            const uint2* const ap = s_a + 4 * ty * I8Q_LD;
            int cc = tx;   // a warp's lanes on different banks; a function of the weight row alone
#pragma unroll 2
            for (int c = 0; c < 16; ++c) {
                uint2 wv[8], av[4];
#pragma unroll
                for (int r = 0; r < 8; ++r) wv[r] = wp[r * I8Q_LD + cc];
#pragma unroll
                for (int i = 0; i < 4; ++i) av[i] = ap[i * I8Q_LD + cc];
                cc = (cc + 1) & 15;
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int r = 0; r < 8; ++r) h[i][r] = __hfma2(*(const __half2*) &wv[r].x, *(const __half2*) &av[i].x, h[i][r]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int r = 0; r < 8; ++r) h[i][r] = __hfma2(*(const __half2*) &wv[r].y, *(const __half2*) &av[i].y, h[i][r]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float2 f = __half22float2(h[i][r]);
                    acc[i][r] += f.x + f.y;
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sc = s_sc[4 * ty + i];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[i][r] *= sc;
    }
    if constexpr (GU) {
        float* const F = (float*) s_w;   // [feature 0-63][entry]: H
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float gv = acc[i][r];
                F[(4 * tx + r) * 65 + 4 * ty + i] = (gv / (1.0f + __expf(-gv))) * acc[i][4 + r];
            }
        __syncthreads();
        const int nb = (int) (L.n_ff / 32), lane = tid & 31, warp = tid >> 5, hb = warp >> 2;   // warp: q8_1 block hb of the tile's two, entries 16 (warp & 3) .. +15
        for (int e = 0; e < 16; ++e) {
            const int el = 16 * (warp & 3) + e;
            if (el >= nv) break;   // uniform per warp
            const float h = F[(32 * hb + lane) * 65 + el];
            float amax = fabsf(h);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d_inv = 127.0f / amax;
            block_q8_1* b = hq + (size_t) (e_lo + el) * nb + 2 * blockIdx.y + hb;
            b->qs[lane] = i8_code(h, d_inv, amax);
            if (lane == 0) i8_put_scale(b, amax, d_inv);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = 4 * ty + i;
            if (col < nv) {
                float4* o = (float4*) (out + (size_t) ent_idx[e_lo + col] * L.n_embd + (size_t) blockIdx.y * 128 + 8 * tx);
                o[0] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                o[1] = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) tile_off; (void) ent_idx; (void) A; (void) hq; (void) out; (void) L;
    __trap();
#endif
}
