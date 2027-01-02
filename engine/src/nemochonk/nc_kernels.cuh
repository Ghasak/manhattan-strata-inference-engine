// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): BF16-TC on sm_80+, FP16-TC on sm_70+, FP32-SIMT on sm < 70 (Pascal)
bool nc_device_has_bf16_tc(int dev_id);
bool nc_use_fp32_prefill(int dev_id);
int  nc_device_sm_version(int dev_id);

inline void nc_check_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nc] FATAL cuBLAS error %d in %s\n", (int)st, where);
        std::fflush(stderr);
        std::abort();
    }
}

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr,
                          int8_t* out_xq = nullptr, float* out_xsc = nullptr);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_dual_f32_bf16(const __nv_bfloat16* A,
                                  const __nv_bfloat16* W0, float* C0, int N0,
                                  const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                                  int M, int K, cudaStream_t stream);

void nc_bf16_linear_tri_bf16(const __nv_bfloat16* A,
                             const __nv_bfloat16* W0, __nv_bfloat16* C0, int N0,
                             const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                             const __nv_bfloat16* W2, __nv_bfloat16* C2, int N2,
                             int M, int K, cudaStream_t stream);

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int            N      = 0;
    int            K      = 0;
    bool           is_fp8 = false;        // kept in sync with qtype == FP8_B32 for unit tests
    // I-038: optional Q8_0 column-layout COPY (q[K][N] int8 + d[K/32][N] fp16) for down projections fed by relu^2, used by
    // decode / verify (M <= 4) on sm < 80 to skip the zero input columns; q8t_part = per-card partial-sum scratch.
    uint8_t*       q8t      = nullptr;
    float*         q8t_part = nullptr;
};

// I-038 (lead patch 2026-12-25): relu^2 zero skip for Q8_0 down projections (dense FFN w2, shared expert w2) in decode /
// verify. Builds the column copy of W (row-layout Q8_0, N x K) into dst (N * K * 34 / 32 bytes). STRATA_NC_Q8T=0 = off.
bool nc_q8t_enabled();
size_t nc_q8t_bytes(int N, int K);
size_t nc_q8t_part_floats();   // scratch floats one card needs (max splits x 4 tokens x N_MAX)
bool nc_q8t_shape_ok(const NcLinearWeight& W);
void nc_q8t_build(const NcLinearWeight& W, uint8_t* dst, cudaStream_t stream);

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
               size_t scratch_elems = 0);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
                   size_t scratch_elems = 0);

bool nc_can_cache_linear_bf16(const NcLinearWeight& W);
void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false,
                       bool force_block = false);

// sp-mega: conv1d+SiLU + recurrence + gated o-norm of one decode token (T = 1) in one launch (bit-identical to the three launches)
struct NcGdpRows {
    int count = 0;
    int input_stride = 0;
    int slot[4]{};
};

void nc_gdp_t1_fused(const __nv_bfloat16* q_in, __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                     const __nv_bfloat16* k_in, __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                     const __nv_bfloat16* v_in, __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                     const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw, const float* A_log, const float* dt_bias,
                     float* ssm_state, const __nv_bfloat16* gate, const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                     int n_heads, float decay_lower_bound, float eps, cudaStream_t stream, NcGdpRows rows = {});

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads);
bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked = false, bool hh_outer = false);

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr);

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
enum class NcKvType : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
    FP8  = 3,
};

inline size_t nc_kv_row_bytes(int head_dim, NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return (size_t)(head_dim / 32) * 34u;
        case NcKvType::Q4_0: return (size_t)(head_dim / 32) * 18u;
        case NcKvType::FP8:  return (size_t)head_dim;  // E4M3 codes (plus separate 4 B/row scale plane)
        case NcKvType::BF16:
        default:             return (size_t)head_dim * sizeof(uint16_t);
    }
}

inline const char* nc_kv_type_name(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::FP8:  return "fp8";
        case NcKvType::BF16:
        default:             return "bf16";
    }
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type = NcKvType::BF16);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream);

// I-001 part 2: sampled-threshold top-k for T > 1 at long context (STRATA_NC_TOPK_SAMPLED=0 = the old one-block radix).
bool nc_topk_sampled_enabled();
// Test hook: top-k of a score matrix (row t holds pos_start + t + 1 scores) with the old radix or the sampled kernel.
void nc_dsa_topk_from_scores(const float* scores, int score_stride, int32_t* topk_out, int pos_start, int T, int topk,
                             bool sampled, cudaStream_t stream);
void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         bool use_tc = false, bool scores_only = false,  // nc-fastmtp: scores_only leaves the selection to the caller
                         bool allow_tile = true);  // I-001: tiled fp32 prefill scorer when !use_tc && T >= 16 (STRATA_NC_DSA_TILE=0: off)

// I-016: prefill sparse MQA attention, 16 keys a tile (STRATA_NC_MQA_LPK=0 = the old one-key-at-a-time kernel).
bool nc_mqa_lpk_enabled();
// Test hook: sparse prefill attention (BF16 KV, 256 dims) with the I-016 kernel (lpk) or the old mqa16 kernel.
void nc_mqa_sparse_prefill_test(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                const int32_t* sparse_idx, int topk, __nv_bfloat16* out, int T, int n_heads, bool lpk,
                                cudaStream_t stream);
void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      NcKvType kv_type = NcKvType::BF16,
                      bool use_tc = false);

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream);

// --decode-fast: build the decode / verify (T <= 6) MoE task pointer lists on the device from the router's top-k ids
// (every expert VRAM-resident, fixed expert -> slot map) instead of reading the router output back to the host.
// One task per (token, top-k slot), task index = t * K + k; weights are read as-is from `d_weights` (d_topk_wts).
void nc_moe_build_tasks_dev(const int32_t* d_expert_ids, const int32_t* d_expert_to_slot,
                            const uint8_t* d_expert_pool, int n_experts,
                            size_t eb_total, size_t w1_packed, size_t w1_scale, size_t w2_packed,
                            int n_tasks, int K,
                            const uint8_t** d_w1_ptrs, const uint8_t** d_s1_ptrs,
                            const uint8_t** d_w2_ptrs, const uint8_t** d_s2_ptrs,
                            int32_t* d_tok_idx, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    bool w2t = false, float* w2t_part = nullptr, int w2t_cap = 0);   // w2t: W2 in column layout (see nc_w2t_enabled)

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // 1..8 tokens in this group (up to 64 on the tensor-core and tiled prefill paths)
};

// --decode-fast verify (T = 2..6): build the grouped expert packet on the device the way the host grouping does (per
// expert: its tasks in task order, chunks of 8; group slot = the index of the chunk's first task). Unused slots carry
// count = 0 with slot 0's pointers (the grouped kernels decode weights before checking count). One block of 64 threads.
void nc_moe_build_groups_dev(const int32_t* d_expert_ids, const float* d_router_wts,
                             const int32_t* d_expert_to_slot, const uint8_t* d_expert_pool, int n_experts,
                             size_t eb_total, size_t w1_packed, size_t w1_scale, size_t w2_packed,
                             int n_tasks, int K,
                             GpuExpertGroup* d_groups, int32_t* d_tok_idx, float* d_group_wts,
                             cudaStream_t stream);

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc = false, bool use_tile = false,
    bool w2t = false, float* w2t_part = nullptr, int w2t_cap = 0, int n_slots = 0);   // n_slots = tasks the groups cover

// Lead patch (I-020, 2026-12-25): routed-expert W2 in COLUMN layout with relu^2 zero skip, for cards without the tensor-core
// path (sm < 80). Per expert the W2 bytes are transposed at load time (same size): q[j][L/2] (column j = the L weights of inter
// unit j, two rows a byte, low nibble = even row) and s[j/32][L] (e8m0 per 32-column block and row). The relu^2 output of
// the W1 step is exactly 0 for most units (~86 % in decode), and a 0 adds nothing, so the W2 kernels read only the columns
// whose activation is not 0 (decode / verify: per-column kernel + a fixed-order reduce; prefill tiles: MODE 2 loader). Same
// weights and products as the row layout; only the fp32 summation order differs. The engine sets it per MoE layer only when
// all routed experts of the layer live in that card's VRAM (no host, peer, cold or CPU copy reads W2). STRATA_NC_W2T=0 = off.
bool nc_w2t_enabled();
// --decode-fast MTP verify (T > 1, MXFP4): one task per (token, pick) through the batched kernels instead of the 8-token
// grouped packet (P100 bench, 30 distinct picks: 319 vs 495 us row layout). STRATA_NC_VERIFY_BATCHED=0 = grouped (old).
bool nc_verify_batched();
// Transposes one expert's W2 (row layout q: L x I/2 bytes, s: L x I/32) into the column layout above, in place.
void nc_mxfp4_w2_to_colmajor(uint8_t* q, uint8_t* s, int latent_dim, int inter_dim);
// Floats of [L] rows the W2 column kernels need as scratch per card (nsplit x task slots); 0 = cannot run.
constexpr int NC_W2T_PART_ROWS = 2560;

// Lead patch (I-006, 2026-12-24): tiled fp32 grouped MXFP4 prefill kernel for cards without the tensor-core path (sm < 80:
// P100, V100). Groups of up to 64 tokens of one expert; the planner must build those groups only when this returns true for
// the card AND the call passes use_tile (same condition). STRATA_NC_MXFP4_TILE=0 turns it off (8-token groups, old kernels).
bool nc_mxfp4_tile_enabled();

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);

// MTP speculative sampling at temperature > 0 (lead patch 0010): for each of n_rows logit rows (V floats each) write the
// row maximum and every (id, logit) with logit >= max + min_p_log_offset (the host sampler's min_p cut, nc_sampling.hpp),
// at most `cap` per row, in any order. counts[r] = number of survivors, or cap + 1 when the row overflowed or holds a NaN
// (the caller then falls back to copying the full row). One 1024-thread block per row.
void nc_spec_candidates(const float* logits, int V, int n_rows, float min_p_log_offset, int cap,
                        int32_t* d_ids, float* d_vals, int32_t* d_counts, float* d_max, cudaStream_t stream);
void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

// MTP verify rollback: every descriptor copies `bytes` from `hist + accepted * bytes` to `dst` (one launch per GPU
// instead of four cudaMemcpyAsync per GDP block). Byte-exact.
struct NcRollbackDesc {
    void* dst;
    const void* hist;
    unsigned long long bytes;
};
void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev = nullptr,
                     uint64_t timeout_ns = 5000000000ULL,
                     uint32_t* d_timed_out = nullptr);

// sp-trunk: fused T == 1 kernels of the MoE routed branch (nc_trunk_fused.inc); bit-identical to the unfused chains
void nc_route_down_fused(const float* streams, const float* read_param, const __nv_bfloat16* norm_w, const __nv_bfloat16* Wg, const __nv_bfloat16* Wd,
                         float* router, __nv_bfloat16* latent, int NG, int ND, float eps, cudaStream_t stream);
void nc_rmsnorm_up_fused(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int N, float eps, cudaStream_t stream);
void nc_rmsnorm_up_fused_m(const __nv_bfloat16* in, const __nv_bfloat16* nw, const __nv_bfloat16* Wu, __nv_bfloat16* out, int M, int N, float eps, cudaStream_t stream);

}  // namespace strata::nemochonk
