// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}

// FIX-01 (lead patch 2026-12-25): the encoder blocks run with the activations resident on the vision card.
__global__ void k_mm_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int H, float eps) {
    const float* xr = x + (int64_t)blockIdx.x * H;
    float* yr = y + (int64_t)blockIdx.x * H;
    double ss = 0.0;
    for (int c = threadIdx.x; c < H; c += blockDim.x) ss += (double)xr[c] * xr[c];
    __shared__ double s_red[32];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        double v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf((float)(s_red[0] / H) + eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) yr[c] = xr[c] * inv * w[c];
}
// 2D RoPE in place on [N, n_heads * hd]: one block per token, one thread per (head, pair) — the host apply_2d_rope math
__global__ void k_mm_rope(float* __restrict__ t, const float* __restrict__ rc, const float* __restrict__ rs, int n_heads, int hd) {
    const int tok = blockIdx.x, half = hd / 2;
    const float* c = rc + (int64_t)tok * hd;
    const float* s = rs + (int64_t)tok * hd;
    for (int idx = threadIdx.x; idx < n_heads * half; idx += blockDim.x) {
        const int h = idx / half, i = idx % half;
        float* v = t + ((int64_t)tok * n_heads + h) * hd;
        const float x0 = v[2 * i], x1 = v[2 * i + 1];
        v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
        v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
    }
}
__global__ void k_mm_add(float* __restrict__ x, const float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) x[i] += y[i];
}
__global__ void k_mm_silu_mul(float* __restrict__ g, const float* __restrict__ u, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const float v = g[i];
        g[i] = (v / (1.0f + expf(-v))) * u[i];
    }
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    // Bytes of device memory one encode of an image with the longest edge at image_size needs (FIX-01 device choice).
    size_t encode_vram_bytes() const {
        const size_t ps = (size_t)cfg_.patch_size, n = (size_t)(cfg_.image_size / ps) * (size_t)(cfg_.image_size / ps);
        const size_t H = (size_t)cfg_.hidden_size, F = (size_t)cfg_.ffn_size, P = (size_t)cfg_.projection_dim;
        const size_t w = std::max(H, F) * std::max(H, std::max(F, P));
        return 4 * (n * n + 8 * n * H + 2 * n * std::max(H, F) + w) + (64u << 20);
    }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.patch_merger.weight", mm_patch_merger_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
        wcache_.clear();
    }

    // dev = CUDA device ordinal to run on (-1 = the load device). Thread-safe: several images may be encoded at the
    // same time on different devices (FIX-01).
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err, int dev = -1) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err, dev);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err, int dev = -1) const {
        const int run_dev = dev >= 0 ? dev : cuda_dev_;
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }
        // FIX-01 phase timers (printed with the [mmproj] line): prep, read+convert weights, H2D, GEMM+D2H, attention, CPU
        double tm[6] = {0, 0, 0, 0, 0, 0};
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto since = [](std::chrono::steady_clock::time_point a) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); };
        const auto t_all = now();

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Image preparation as the Pixtral preprocessor config describes it (bicubic): cap the longest edge at image_size,
        // round to nearest, align UP to patch*merge, cubic convolution kernel with a=-0.75 and half-pixel centres, no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        par_for((size_t)dst_h, [&](size_t yy) {
            const int y = (int)yy;
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        });

        tm[0] += since(t_all);
        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Set CUDA device and cuBLAS handle for fast linear projections (BF16-TC on sm_80+, FP32 on sm_75; 0 permanent VRAM)
        cudaSetDevice(run_dev);
        int cc_major = 8;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, run_dev);
        const bool use_bf16_tc = (cc_major >= 8);
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "mmproj cublasCreate failed";
            return false;
        }
        const size_t max_w_elems = (size_t)std::max(H, F) * std::max(H, std::max(F, cfg_.projection_dim));
        const size_t max_act_elems = (size_t)N * std::max(H, F);
        const size_t elem_sz = use_bf16_tc ? 2u : 4u;
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        if (cudaMalloc(&d_w, max_w_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_a, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_b, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_qh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_kh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_vh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_oh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scores, (size_t)N * N * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_a) cudaFree(d_a);
            if (d_b) cudaFree(d_b);
            if (d_qh) cudaFree(d_qh);
            if (d_kh) cudaFree(d_kh);
            if (d_vh) cudaFree(d_vh);
            if (d_oh) cudaFree(d_oh);
            if (d_scores) cudaFree(d_scores);
            cublasDestroy(cublas);
            err = "mmproj temporary CUDA alloc failed";
            return false;
        }

        // FIX-01 (lead patch 2026-12-25): the linear core takes the weights by pointer, so the patch embedding and the
        // patch merger (formerly double-precision loops on one CPU core: ~16 G multiply-adds for a 1540 x 1092 image)
        // run on the GPU too; force_f32 keeps those two in fp32 on every card.
        auto gpu_linear_w = [&](const float* wptr, size_t w_elems, const char* tname, const std::vector<float>& in,
                                int rows, int in_d, int out_d, std::vector<float>& out, bool force_f32) -> bool {
            if (w_elems != (size_t)out_d * (size_t)in_d) {
                err = std::string("mmproj linear dim mismatch for ") + tname;
                return false;
            }
            float alpha = 1.0f, beta = 0.0f;
            const auto tl = now();
            if (use_bf16_tc && !force_f32) {
                std::vector<uint16_t> wb(w_elems), ab((size_t)rows * in_d), bb((size_t)rows * out_d);
                for (size_t i = 0; i < w_elems; ++i) wb[i] = nc_dq::f32_to_bf16_rn(wptr[i]);
                for (size_t i = 0; i < ab.size(); ++i) ab[i] = nc_dq::f32_to_bf16_rn(in[i]);
                cudaMemcpy(d_w, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_16BF, in_d,
                                                 d_a, CUDA_R_16BF, in_d, &beta,
                                                 d_b, CUDA_R_16BF, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                cudaMemcpy(bb.data(), d_b, bb.size() * 2, cudaMemcpyDeviceToHost);
                out.resize(bb.size());
                for (size_t i = 0; i < bb.size(); ++i) {
                    uint32_t u = (uint32_t)bb[i] << 16;
                    std::memcpy(&out[i], &u, 4);
                }
            } else {
                cudaMemcpy(d_w, wptr, w_elems * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, in.data(), (size_t)rows * in_d * 4, cudaMemcpyHostToDevice);
                tm[2] += since(tl);
                const auto tg = now();
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_32F, in_d,
                                                 d_a, CUDA_R_32F, in_d, &beta,
                                                 d_b, CUDA_R_32F, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                out.resize((size_t)rows * out_d);
                cudaMemcpy(out.data(), d_b, out.size() * 4, cudaMemcpyDeviceToHost);
                tm[3] += since(tg);
            }
            return true;
        };
        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            const auto tr = now();
            const std::vector<float>* wf = cached_f32(tname, err);
            tm[1] += since(tr);
            if (!wf) return false;
            return gpu_linear_w(wf->data(), wf->size(), tname.c_str(), in, rows, in_d, out_d, out, false);
        };

        // Patch embedding conv2d as one GEMM: im2col [N, 3*ps*ps] (weight order c, ky, kx) x patch_embd^T -> [N, H]
        const int patch_elems = 3 * ps * ps;
        std::vector<float> x;
        {
            std::vector<float> cols((size_t)N * patch_elems);
            par_for((size_t)N, [&](size_t pi) {
                const int py = (int)pi / nw, px = (int)pi % nw;
                float* dst = cols.data() + pi * patch_elems;
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < ps; ++ky) {
                        const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                        std::memcpy(dst + ((size_t)c * ps + ky) * ps, im_row, (size_t)ps * sizeof(float));
                    }
            });
            if (!gpu_linear_w(patch_embd_.data(), patch_embd_.size(), "v.patch_embd.weight", cols, N, patch_elems, H, x, true)) {
                cudaFree(d_w); cudaFree(d_a); cudaFree(d_b); cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh); cudaFree(d_oh);
                cudaFree(d_scores); cublasDestroy(cublas);
                return false;
            }
        }
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        bool ok = true;
#ifdef __CUDACC__
        // FIX-01: the 24 encoder blocks with x, q, k, v, attention and FFN activations resident on the vision card; only
        // the weights (cached f32 on the host) go up. Same math as the host path below (cuBLAS fp32, same RoPE / softmax /
        // SiLU formulas); norms accumulate in double as before. Buffers: d_qh/d_kh/d_vh/d_oh = q/k/v/attn [N, H] (heads
        // read in place with leading dimension H), d_a/d_b = gate/up [N, F].
        if (!use_bf16_tc) {
            float *d_x = nullptr, *d_h = nullptr, *d_rc = nullptr, *d_rs = nullptr, *d_ln = nullptr;
            const bool okm = cudaMalloc(&d_x, (size_t)N * H * 4) == cudaSuccess && cudaMalloc(&d_h, (size_t)N * H * 4) == cudaSuccess &&
                             cudaMalloc(&d_rc, (size_t)N * hd * 4) == cudaSuccess && cudaMalloc(&d_rs, (size_t)N * hd * 4) == cudaSuccess &&
                             cudaMalloc(&d_ln, (size_t)H * 4) == cudaSuccess;
            if (okm) {
                cudaMemcpy(d_x, x.data(), (size_t)N * H * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rc, rope_cos.data(), (size_t)N * hd * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_rs, rope_sin.data(), (size_t)N * hd * 4, cudaMemcpyHostToDevice);
                float* d_q = d_qh; float* d_k = d_kh; float* d_v = d_vh; float* d_at = d_oh;
                float* d_g = static_cast<float*>(d_a); float* d_u = static_cast<float*>(d_b);
                const float one = 1.0f, zero = 0.0f;
                auto dev_linear = [&](const std::string& tname, const float* d_in, int rows, int in_d, int out_d, float* d_out) -> bool {
                    const auto tr = now();
                    const std::vector<float>* wf = cached_f32(tname, err);
                    tm[1] += since(tr);
                    if (!wf) return false;
                    if (wf->size() != (size_t)out_d * in_d) { err = "mmproj linear dim mismatch for " + tname; return false; }
                    const auto tu = now();
                    cudaMemcpy(d_w, wf->data(), wf->size() * 4, cudaMemcpyHostToDevice);
                    tm[2] += since(tu);
                    const auto tg = now();
                    const cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, out_d, rows, in_d, &one,
                                                           d_w, CUDA_R_32F, in_d, d_in, CUDA_R_32F, in_d, &zero,
                                                           d_out, CUDA_R_32F, out_d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    tm[3] += since(tg);
                    if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                    return true;
                };
                const int ew_grid = 1024;
                const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
                for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
                    const std::string bp = "v.blk." + std::to_string(bi);
                    cudaMemcpy(d_ln, ln1_[(size_t)bi].data(), (size_t)H * 4, cudaMemcpyHostToDevice);
                    k_mm_rmsnorm<<<N, 256>>>(d_x, d_ln, d_h, H, cfg_.norm_eps);
                    ok = dev_linear(bp + ".attn_q.weight", d_h, N, H, H, d_q) && dev_linear(bp + ".attn_k.weight", d_h, N, H, H, d_k) &&
                         dev_linear(bp + ".attn_v.weight", d_h, N, H, H, d_v);
                    if (!ok) break;
                    k_mm_rope<<<N, 256>>>(d_q, d_rc, d_rs, n_heads, hd);
                    k_mm_rope<<<N, 256>>>(d_k, d_rc, d_rs, n_heads, hd);
                    const auto ta = now();
                    for (int h = 0; h < n_heads; ++h) {
                        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, N, hd, &one,
                                     d_k + (size_t)h * hd, CUDA_R_32F, H, d_q + (size_t)h * hd, CUDA_R_32F, H, &zero,
                                     d_scores, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
                        cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, hd, N, N, &one,
                                     d_v + (size_t)h * hd, CUDA_R_32F, H, d_scores, CUDA_R_32F, N, &zero,
                                     d_at + (size_t)h * hd, CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    }
                    tm[4] += since(ta);
                    if (!(ok = dev_linear(bp + ".attn_out.weight", d_at, N, H, H, d_h))) break;
                    k_mm_add<<<ew_grid, 256>>>(d_x, d_h, (int64_t)N * H);
                    cudaMemcpy(d_ln, ln2_[(size_t)bi].data(), (size_t)H * 4, cudaMemcpyHostToDevice);
                    k_mm_rmsnorm<<<N, 256>>>(d_x, d_ln, d_h, H, cfg_.norm_eps);
                    ok = dev_linear(bp + ".ffn_gate.weight", d_h, N, H, F, d_g) && dev_linear(bp + ".ffn_up.weight", d_h, N, H, F, d_u);
                    if (!ok) break;
                    k_mm_silu_mul<<<ew_grid, 256>>>(d_g, d_u, (int64_t)N * F);
                    if (!(ok = dev_linear(bp + ".ffn_down.weight", d_g, N, F, H, d_h))) break;
                    k_mm_add<<<ew_grid, 256>>>(d_x, d_h, (int64_t)N * H);
                }
                const auto td = now();
                cudaMemcpy(x.data(), d_x, (size_t)N * H * 4, cudaMemcpyDeviceToHost);   // syncs the whole block loop
                tm[4] += since(td);   // GPU time of the blocks shows up in the first synchronising copy
                if (cudaGetLastError() != cudaSuccess && ok) { err = "mmproj device block loop failed"; ok = false; }
            }
            if (d_x) cudaFree(d_x);
            if (d_h) cudaFree(d_h);
            if (d_rc) cudaFree(d_rc);
            if (d_rs) cudaFree(d_rs);
            if (d_ln) cudaFree(d_ln);
            if (!okm) { err = "mmproj device buffers alloc failed"; ok = false; }
        } else
#endif
        {
        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + CUDA softmax)
            const auto ta = now();
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
            par_for((size_t)N, [&](size_t i) {
                for (int h = 0; h < n_heads; ++h) {
                    std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                }
            });
            cudaMemcpy(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice);
            float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                const size_t hoff = (size_t)h * N * hd;
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, N, hd, &alpha,
                             d_kh + hoff, CUDA_R_32F, hd,
                             d_qh + hoff, CUDA_R_32F, hd, &beta,
                             d_scores, CUDA_R_32F, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#ifdef __CUDACC__
                k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
#else
                std::vector<float> h_sc((size_t)N * N);
                cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < N; ++r) {
                    float* rowp = h_sc.data() + (size_t)r * N;
                    float mx = -1e30f;
                    for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                    float se = 0.0f;
                    for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                    const float isum = 1.0f / std::max(se, 1e-12f);
                    for (int j = 0; j < N; ++j) rowp[j] *= isum;
                }
                cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
#endif
                cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             hd, N, N, &alpha,
                             d_vh + hoff, CUDA_R_32F, hd,
                             d_scores, CUDA_R_32F, N, &beta,
                             d_oh + hoff, CUDA_R_32F, hd,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            cudaMemcpy(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost);
            tm[4] += since(ta);
            par_for((size_t)N, [&](size_t i) {
                for (int h = 0; h < n_heads; ++h)
                    std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
            });

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            par_for(x.size(), [&](size_t i) { x[i] += proj[i]; });

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            par_for(ff_in.size(), [&](size_t i) {
                const float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            });
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            par_for(x.size(), [&](size_t i) { x[i] += ff_out[i]; });
        }

        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            // Patch merger as one GEMM: gather [M, sm*sm*H] (order c, dy, dx as before) x mm_patch_merger^T -> [M, H]
            std::vector<float> merged;
            {
                std::vector<float> cat((size_t)M * merge_in_dim);
                par_for((size_t)M, [&](size_t mi) {
                    const int my = (int)mi / mw, mx = (int)mi % mw;
                    float* dst = cat.data() + mi * merge_in_dim;
                    for (int dy = 0; dy < sm; ++dy)
                        for (int dx = 0; dx < sm; ++dx) {
                            const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                            for (int c = 0; c < H; ++c) dst[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                        }
                });
                ok = gpu_linear_w(mm_patch_merger_.data(), mm_patch_merger_.size(), "mm.patch_merger.weight", cat, M,
                                  merge_in_dim, H, merged, true);
            }
            std::vector<float> p1, p2;
            if (ok) ok = gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                par_for(p1.size(), [&](size_t i) {
                    const float v_i = p1[i];
                    p1[i] = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                });
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                const double total = since(t_all);
                tm[5] = total - tm[0] - tm[1] - tm[2] - tm[3] - tm[4];
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d) in %.0f ms "
                             "(prep %.0f, weights %.0f, h2d %.0f, gemm+d2h %.0f, attention %.0f, other %.0f)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans,
                             total, tm[0], tm[1], tm[2], tm[3], tm[4], tm[5]);
            }
        }

        cudaFree(d_w);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_qh);
        cudaFree(d_kh);
        cudaFree(d_vh);
        cudaFree(d_oh);
        cudaFree(d_scores);
        cublasDestroy(cublas);
        return ok;
    }

private:
    // FIX-01: run f(i) for i in [0, n) on up to 16 CPU threads (contiguous ranges; each i is independent).
    template <typename F>
    static void par_for(size_t n, F f) {
        const unsigned hw = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        const size_t nt = std::min<size_t>(hw, std::max<size_t>(1, n / 4096));
        if (nt <= 1) { for (size_t i = 0; i < n; ++i) f(i); return; }
        std::vector<std::thread> th;
        th.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            const size_t a = n * t / nt, b = n * (t + 1) / nt;
            th.emplace_back([a, b, &f]() { for (size_t i = a; i < b; ++i) f(i); });
        }
        for (auto& x : th) x.join();
    }

    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        par_for((size_t)rows, [&](size_t r) {
            float* row = x + r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        });
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        par_for((size_t)N, [&](size_t tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        });
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    // FIX-01: f32 copies of the block weights, read from the GGUF once (about 1.6 GB host RAM for the Pixtral tower)
    const std::vector<float>* cached_f32(const std::string& name, std::string& err) const {
        std::lock_guard<std::mutex> lk(wmu_);   // references into the map stay valid after later inserts
        auto it = wcache_.find(name);
        if (it != wcache_.end()) return &it->second;
        std::vector<float> w;
        if (!gguf_.read_tensor_f32(name, w, err)) return nullptr;
        return &(wcache_[name] = std::move(w));
    }
    mutable std::unordered_map<std::string, std::vector<float>> wcache_;
    mutable std::mutex wmu_;

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
