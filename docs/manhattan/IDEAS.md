# Ideas tracker

Every idea for this fork gets an ID here before work starts. An idea becomes a `feature/<name>` branch, is measured
A/B on the rig, and lands in a release ([RELEASES.md](RELEASES.md)) — or is rejected with the measurement that killed it.

Status: **open** (not started) · **active** (a feature branch exists) · **done** (in a release) · **rejected** (measured, no gain).

## Open

| ID | Idea | Area | Why (evidence) | Expected gain | Files likely touched | Status |
|---|---|---|---|---|---|---|
| I-002 | V100 tensor-core kernels for the MXFP4 verify experts (T = 2…6): WMMA FP16 grouped kernel on sm_70 (QPN2 mma.m8n8k4 alternative) (changes output; opt-in) | decode speed | the MTP verify step costs ~1.7–2 × a normal step | +5–10 % TGS with MTP | `nc_kernels.cu` | open |
| I-004 | CUDA graphs for the 8 DSA blocks | decode speed | DSA blocks run eagerly because their kernels take the position as an argument | +1–3 % TGS | `nc_engine.cu`, `nc_kernels.cu` | open |
| I-007 | Take in upstream Strata releases after v0.2.41 | maintenance | upstream moves fast; fixes and new models | — | merge of an upstream tag (MAINTAINING.md §3) | done up to v0.2.49 (E-029, E-031) |
| I-018 | Deterministic pick sum + verify-window tiles + graph-internal hits | decode speed | Removes the atomicAdd nondeterminism (known limit); verify T=3 costs ~1.7–2× a T=1 step (MEASURED) vs their 1.3–1.95× (CLAIMED) | +4–8 % TGS with MTP on, +0 without (INFERRED; effort M) | `nc_kernels.cu`, `nc_engine.cu` (decode-fast groups) | open |
| I-019 | LUT-free MXFP4 decode (nib8_f32) + x-in-register expert kernels | decode speed | MEASURED (micro-bench, P100, 10 picks): Scream-P100's x-in-register shape was 0.53–0.66× (slower) than our v2 kernels; our same-bits variants were ×1.03–1.11 (W1 more rows per CTA, W2 x in registers 4 rows a warp); LUT-free decode not tested | ≈ +1–2 % TGS (INFERRED) | `nc_kernels.cu` | open |
| I-022 | Launch-count reduction / fusion in the decode chain | decode speed | Fork per-launch cost model t = 4.1 µs + bytes/560 GB/s; ~20 small kernels per block (MEASURED); measure with nsys first | +1–3 % TGS (INFERRED; effort M) | `nc_kernels.cu`, `nc_engine.cu` | open |
| I-023 | Register prefetch / chunk lookahead for MQA decode attention on Volta | decode speed | Fork PA_V70_PREFETCH: attention kernel 8–10 % faster at 2K–32K, whole model ~0 (CLAIMED) | +0–1 % TGS (INFERRED; effort S) | `nc_kernels.cu` (k_mqa_attn_mqa16) | open |
| I-024 | Verify-window expert cap (ECAP) for nc MTP verify + cap/depth/min-p sweep (changes output; opt-in) | decode speed | Verify step ~1.7–2× a T=1 step (MEASURED); T=3 gives 30 picks → cap 16 = 47 % fewer expert rows; fork +16.2/+17.7 % at cap 16/20 on a 4-token window (CLAIMED) | +5–12 % TGS with MTP (INFERRED; effort S) | `nc_kernels.cu`, `nc_engine.cu` (group builders, after router top-k) | open |
| I-025 | FP16 HFMA2 dense Q8_0 prefill GEMM (k_hgc/k_hg3) + sassfix.py register-bank pass (changes output; opt-in) | prompt speed | P100 dense prefill is cuBLAS SGEMM f32: 35.4 ms vs 20.0 Hgemm vs 22.0 k_hgc (CLAIMED bench); k_hg3 12.0 TFLOPS at 125 W vs 9.3 f32 peak; sassfix +3–4 % (CLAIMED) | +10–25 % PP / TTFT (INFERRED; effort M) | `nc_kquant_kernels.cu`, build post-ptxas step (`sassfix.py`) | open |
| I-026 | Q8_0 decode GEMV: split q/s layout (one 16-B load per lane), folded-scale fmaf, per-shape layout table, x in smem for verify windows (changes output; opt-in) | decode speed | MEASURED (micro-bench, P100, all dense shapes): M=1 ×1.00–1.12 with the same bits, M=3 (MTP verify) slower ×0.70–0.98; needs a load-time repack (same VRAM) | ≈ +2–3 % TGS if used for M=1 only (INFERRED) | `nc_kquant_kernels.cu`, `nc_engine.cu` (Q8_0 loader) | open |
| I-027 | sm_70 tensor-core path for the DSA indexer scorer + MQA attention on V100 (FP16 hi/lo split) (changes output; opt-in) | decode speed | V100 stages only; decode verify of the 8 DSA layers could drop 10–30 % of attention time; P100 is the wall | +1–3 % TGS (INFERRED; effort L) | `nc_kernels.cu` (k_mqa_attn_tiled_tc, k_dsa_indexer_scores_tc) | open |
| I-044 | Smaller picture-encoder working memory (attention scores in row chunks; batched head GEMMs) so several cards can encode at 1M context | images | at 1M only one card has room (`image_encode_devices()`), so 4 new pictures encode in series: ~40 s vs ~14 s at 262k (MEASURED 2026-12-25) | 4 new pictures at 1M ~40 → ~14 s (INFERRED) | `nc_mmproj.hpp`, `nc_engine.cu` | open — waits for the operator |
| I-048 | Flash-Next: learned stop rule for the MTP chain (Scream-P100 `engine/src/stop_iso.hpp`, FNX_DRAFT_STOP_ISO) | decode speed | their Flash-Next IQ3_S +4.6 % fresh, +7.9 % after a 38.9k read (CLAIMED); needs a trace of our own drafts and drafts longer than `--spec 2` | not estimated | `generate.cpp` (t_rule), `mtp.cpp` | done 2026-12-28: E-032, live with `--spec 3`; short prompts 84.05 → 86.90 tok/s (+3.4 %), acceptance 0.834 → 0.894 |
| I-049 | Flash-Next: P100 decode attention through the prompt kernels (Scream-P100 FNX_P100_ATTN_DEC; ours: `qsa_pattn_batch`) | decode speed | their edits +3.6 / +4.8 % (CLAIMED) | not estimated | `qsa_decode_attn.cu`, `qsa_pattn.cu` | rejected 2026-12-28: P100 attention about 50 % slower at 32k; branch `feature/i049-p100-attn-dec` not merged |
| I-050 | Flash-Next: `--spec 3` again, now that multi-token verify experts are cheaper (I-046), alone and with I-035 | decode speed | `--spec 3` was −2.25 % on v0.2.17 (MEASURED); P100 Q5_0 down at 3 tokens 262 → 68 µs since (MEASURED) | not estimated | profile only | done 2026-12-28: `--spec 3` is live together with I-048 |
| I-051 | Flash-Next: coupled ("same draw") MTP drafts inside `--pipeline-windows 2` (`STRATA_SPEC_COUPLED_PIPE=1` with `STRATA_SPEC_COUPLED=1`); idea from project-maya `MAYA_GLM_SPEC_SAMPLE` (sampled drafts inside its pipelined decode, MIT), our own code | decode speed | v0.4.0 logs 2026-12-28 (MEASURED, s3iso): 542 fresh windows 26.5 ms / 1.46 tokens, 488 speculative windows 13.6 ms / 2.04 tokens; sampled drafts used to force serial decode | 47 → 56 % speculative windows would give about 85 → 93 tok/s (INFERRED) | `mtp.cpp`, `mtp.hpp`, `coupled_draft.hpp`, `generate.cpp` | measured 2026-12-29, no gain: 12 prompts, thinking, 75.1 vs 76.0 / 77.8 / 77.2 tok/s; off by default |
| I-052 | Flash-Next: repetition / presence penalties inside `--pipeline-windows 2` (`STRATA_PIPELINE_PENALTY=1`); ours, found in a code review | decode speed (requests without thinking) | a request without thinking gets `presence_penalty` 1.5 from the front end (`qwen4_dialect.py`) and fell back to serial decode ("decodes serially" in the live log, 2026-12-29); the last stage samples on the host's order, when every earlier token is final | serial decode cost about 20 % TGS in older tests (MEASURED 2026-10/11, other causes); not measured here yet | `generate.cpp` | done 2026-12-29: requests without thinking 66.5-66.9 → 87.0 tok/s (6 prompts x 512), thinking 75.4 vs 76.0-77.8, 32k prompt 2,143 tok/s, qcheck 8/8; forced text of 4,096 tokens: 85 other picks vs 88 in the serial loop with the roles swapped (40 vs 49 the first way), 189 with the penalty removed |
| I-053 | Flash-Next: a third decode window in flight on splits of four or more cards (`STRATA_PIPELINE_DEPTH=3`); idea from project-maya `win_pipe_*` (all cards busy at once, MIT), our own code | decode speed | timeline 2026-12-29 (MEASURED, 12 prompts): on-path windows 12.5 ms mean, 9.0 median, 26.1 at p90, because with two windows the first cards idle once both are near the end; each card is busy 3.3-6.0 ms a window | about +9 % TGS (INFERRED) | `generate.cpp` | measured 2026-12-29 (with I-052): on-path windows 12.4 → 9.5 ms, but 76.1 vs 76.0-77.8 tok/s with thinking (more windows undone): no gain; off by default |

## Next round plan — Mistral 5 Nano on v0.2.0 (estimates, 2026-12-25)

All gains are INFERRED (not measured), against v0.2.0 as shipped (server gate: 703 tokens 107.3 / 474 / 1.48 s;
28,302 tokens 83.2 / 2,114 / 13.4 s; 113,112 tokens 83.5 / 2,315 / 48.9 s, TGS / PP / TTFT). Time = the lead writes
the code, pushes, builds on the rig, unit-tests and runs the engine A/B ([ENGINE_METHOD.md](ENGINE_METHOD.md));
add ~1 h per release + server gate + switch. Run only on the owner's word.

| # | Experiment | Idea | TGS | PP | TTFT | Changes output? | Lead time | Confidence |
|---|---|---|---|---|---|---|---|---|
| 1 | ~~Lookup drafts with a cost gate~~ done in v0.2.4 | I-021 | 0 % fresh text; +10–40 % code edits / rewrites | 0 | 0 | no | 2–3 h | medium |
| 2 | Merge small decode kernels (~20 launches per block) | I-022 | +3–8 % | 0 | 0 | no | 6–10 h | medium |
| 3 | CUDA graphs for the 8 DSA blocks | I-004 | +1–3 % | 0 | 0 | no | 3–4 h | high |
| 4 | Expert cap in the MTP verify window | I-024 / I-035 | +5–10 % | 0 | 0 | yes (opt-in) | 3–4 h | medium |
| 5 | V100 tensor cores for the verify experts | I-002 | +3–6 % | 0 | 0 | yes (fp16) | 4–6 h | low–medium |
| 6 | FP16 HFMA2 dense prefill GEMM on P100 (26–43 % of P100 prefill time) | I-025 | 0 | +10–25 % | −10–20 % | yes (opt-in) | 6–8 h | medium |
| 7 | FP16 expert prefill tiles on P100 | I-032 | 0 | +10–20 % | −10–15 % | yes (opt-in) | 8–12 h | medium |
| 8 | Faster P100 MODE 2 W2 tile loader (win back the 1.8 % of I-020) | ours | 0 | +1–2 % at 113k | −1–2 % | no | 1–2 h | high |
| 9 | Split re-check now that the DSA blocks are cheaper | I-005 | 0 | 0–5 % | 0–5 % | no | 1 h | low |
| 10 | Take in newer upstream Strata releases | I-007 | 0–10 % | ? | ? | maybe | 3–5 h | low |
| 11 | Several chats writing at once (batching) | ours | −30–50 % per chat, +50–150 % total | 0 | worse under load | no | 4–6 h | medium |
| 12 | Tensor / expert parallel decode over all 6 cards | ours | +30–100 % | 0 | 0 | no | 3–5 days | low (P2P broken on this host) |

| Round | Experiments | Expected | Time |
|---|---|---|---|
| A (same output) | 1 + 3 + 8 | TGS +1–3 % fresh, +10–40 % code work; long PP +1–2 % | ~1 day with release |
| B (same output) | 2 + 9 | TGS +3–8 %, PP 0–5 % | ~1–1.5 days |
| C (opt-in, output changes slightly) | 4 + 6 (+ 7) | TGS +5–10 %, PP +15–35 %, TTFT −15–25 % | ~2 days |
| Big bet | 12 | TGS maybe +30–100 %, may fail | ~1 week |

If A + B + C all work (INFERRED): 703 tokens ~115–125 / ~520–580 / ~1.25–1.35 s; 28k ~90–100 / ~2,500–2,850 /
~10–11.5 s; 113k ~90–100 / ~2,700–3,100 / ~37–42 s.

## Open — Flash-Next (main engine)

| ID | Idea | Area | Why (evidence) | Expected gain | Files likely touched | Status |
|---|---|---|---|---|---|---|
| I-028 | Cache / staging switches bundle: FNX_PF_STAGE_USED, FNX_CLOCK_K=3, FNX_QSA_STAGE, FNX_MTP_NORM_STREAMS | prompt + decode speed | FNX_PF_STAGE_USED +6–20 % on 404–640-token reads, FNX_CLOCK_K=3 bundle edits +10 %, MTP-norm after 36k read +7.4 % (CLAIMED); same first tokens KL 0; FNX_* names not in our tree | +3–8 % on edits / deep writing, 0–5 % short PP (INFERRED; effort S–M) | `engine/src/prefill/prefill.cpp`, `engine/src/core/` expert cache, `engine/src/kernels/cuda/qsa*`, `engine/src/program/generate.cpp` | open |
| I-029 | Decode row-kernel shape for gate\|up rows (lane owns a row, tables only in smem; IQ4_XS instantiation) | decode speed | FNX_ROWS_K2560 alone 1.9–2.2× faster; four P100 fresh 81.4 → 88.2 tok/s (+8.4 %), same bits (CLAIMED); our IQ4_XS gate\|up rows are 2560 values = 10 blocks, same shape | +5–10 % TGS on the P100 stages if on the critical path (INFERRED; effort M) | `engine/src/kernels/cuda/iq_kernels.cu`, sm_60 expert dispatch | open |
| I-030 | Sampled-threshold selection for QSA / long-prompt selection | prompt speed | FNX_QSA_SEL +14.2 % deep reads; k_topk_list_T2 5–6× top-k; k_samp* 4k scores 85 → 11 µs (CLAIMED); applied to QSA past 64k | +3–10 % PP at ≥64k if selection is on the critical path (INFERRED; effort M) | `engine/src/kernels/cuda/qsa_select.cu`, `qsa.cu`, `qsa_prompt_attn.cu` | open |
| I-031 | sassfix.py register-bank pass on the sm_60 HFMA2 kernels | decode speed | A third of their HFMA2 conflicted; k_gemm +4 % read at 185 W, q4e +2.5 %, m5n k_hg3 11.4 → 12.0 TFLOPS; logits and replies identical (CLAIMED) | +2–5 % on reads / decode attention (INFERRED; effort S–M) | build post-ptxas step; `engine/src/kernels/cuda/qsa_attn_sm60.cuh`, `qsa_prompt_attn.cu`, `prefill/gemm.cu`, `strata_pascal_dp4a.cuh` | open |
| I-033 | Check whether our sm_70 fused_gr.cu already covers STRATA_HC_V100 (one read of w_down per window) | decode speed | Fork: HC down 1.61 → 1.22 ms/window, ms/token 15.9 → 15.1, rel RMS 2e-7 (CLAIMED); our gr_down_multi_kernel already reads across T rows | ~+0.5–1 % decode end-to-end if a gap exists (INFERRED; effort S) | `engine/src/kernels/cuda/fused_gr.cu` (read first) | open |
| I-034 | STRATA_PA_V70_PREFETCH: next-chunk register double buffer in the Volta prompt-attention kernel | prompt speed | Kernel 1.77 → 1.63 ms at 2K, 2.00 → 1.80 at 32K; whole model neutral 1,093 → 1,090 (CLAIMED) | ≈0–1 % PP (INFERRED; effort S) | `engine/src/kernels/cuda/qsa_prompt_attn.cu` | open |
| I-035 | STRATA_VERIFY_ECAP direct port: verify-window expert cap (changes output; opt-in) | decode speed | Fork +16.2/+17.7 % at cap 16/20 (spec 4, 2×V100 IQ3_XXS), live +11.5 % (CLAIMED); our --spec 2 → 2 rows, cap 16 drops 4 of the draft row's 10 picks (20 % fewer expert rows) | +3–8 % decode (INFERRED; effort S) | `engine/src/kernels/cuda/verify_kernels.cu`, `engine/src/core/verify.cpp`, `engine/include/strata/kernels/verify_kernels.hpp`, `engine/src/program/generate.cpp` | code in v0.3.0, never enabled or measured; owner order 2026-12-28: do not use it now, try it next time |
| I-036 | Volta default-switch delta from the fork's sm_70 table (GU_SWIGLU, QSA_ROWS, ATTN_DAILY, GR_UP75, EXPDEC, GR_DOWN_TG, DEQUANT_WIDE) (changes output; opt-in) | decode speed | Fork's Volta stack 83.1 vs 74.6 tok/s, +11.4 % (CLAIMED); ours sets those switches on Ampere/Ada/Hopper or not at all; upstream may have dropped them for Volta deliberately | 0–10 % decode, must be measured (INFERRED; effort S) | `engine/src/core/nv_defaults.cpp` (env A/B first) | open |
| I-037 | STRATA_PF_WMMA_LEAN bundle: ids-gather + weight table in gemm_iq_f16_grouped, MT=2 tile, empty-fragment skip, no Xs/Hh/dq ring (changes output; opt-in) | prompt speed | Fork +4.0 % 8K, +2.2 % 32K, +1.7 % 64K, prompt loan 3.24 → 2.73 GiB/stage (CLAIMED); our kernel takes pre-gathered FP16 X | +2–4 % prompt speed at 8k–64k (INFERRED; effort M) | `engine/src/kernels/cuda/iq_kernels.cu`, `engine/src/prefill/prefill.cpp` | open |
| I-054 | STRATA_HC_FAST: faster hyper-connection decode read (upstream PR #11085, open since 2026-12-23; opt-in `STRATA_HC_FAST=1`) | decode speed | bit-exact (claimed, with an `hc_fast_parity` test); hyper-connection read was 3.9 of 18.5 ms a window; mean tok/s +3.0 % on a file-rewrite task and +4.5 % on an essay (CLAIMED; MEASURED by the author on one RTX 3090 Ti); not built or measured on P100 / V100 | not measured here (author: +3.0 to +4.5 % on one RTX 3090 Ti) | `engine/src/kernels/cuda/fused_gr.*` (new files and CMake list) | open — CLAIMED, not measured here |

## Done

| ID | Idea | Release | Result |
|---|---|---|---|
| I-047 | Flash-Next: Q6_K decode GEMV for P100 with the nc engine's 16-byte ring loads and FP32 math (from E-009) | v0.3.0 (E-027), 2026-12-28 | 2560 × 10240: 105.9 → 67.9 µs (1 column), 172.2 → 117.2 µs (3); 2560 × 512 at 1 column slower (9.6 → 13.0 µs); relative error 8e-8; no whole-model writing gain proven |
| I-046 | Flash-Next: Q5_0 down experts (33 of 48 layers) on the decode-once 8-lane staged kernels, by a `Split<6>` decoder with centred codes | v0.3.0 (E-026), 2026-12-28 | 12 experts × 3 tokens: 262 → 68 µs (V100 72 → 33 µs); bit-identical; no whole-model writing gain proven |
| I-045 | Flash-Next: FP32 tile form of the int8 prompt-expert kernels for P100 (tile code 6); idea from I-006 / E-014 | v0.3.0 (E-024), 2026-12-28 | one layer, IQ3_XXS / Q5_0, 4,096 tokens: 153.4 (FP16 + cuBLAS) → 87.1 ms; bit-identical to the dp4a tiles |
| I-032 | P100 FP16-tile prompt expert GEMM design + 96-row jobs | v0.3.0 (E-025), 2026-12-28 | the same layer: 87.1 → 53.0 ms; error against the FP32 reference 1.44 %; opt-in `STRATA_I8_HALF2=1`, on in profile-025 |
| I-021 | Copy (lookup) drafts behind a measured cost gate, on by default with MTP | v0.2.4 (E-023), 2026-12-25 | 1M live flags, temp 1.0, n=4: code rewrite 117.0 → **161.2 tok/s (+37.8 %)**, edit 77.1 → **100.7 (+30.6 %)**, essay 91.8 → 94.7 (+3.2 %, noise) |
| I-043 | Image requests hand each text / image segment to the engine whole under `--prefill-pipe` (ours, hotfix) | v0.2.3 (E-022), 2026-12-25 | long image chats: text read 680–820 → ~2,770 tok/s; live profile-023 113k text 87.3 / 2,397.6 / 47.2 s (TGS / PP / TTFT) |
| I-042 | Fast image encoding: GPU patch embed / merger / encoder blocks, weights read once, parallel per-card encode, encoded-image cache (ours, hotfix) | v0.2.1 (E-021), 2026-12-25 | operator screenshot: 1 new image TTFT 88 → 15.8 s; 4 new images > 300 → 22.7 s; repeated images 10.0 s; same encoder output |
| I-020 | Column-major expert DOWN with relu² zero skip in decode / verify; MTP verify through the batched kernels | v0.2.0 (E-016), 2026-12-25 | decode MTP depth 2 temp 1.0 76.00 → **91.78 tok/s (+20.8 %)**, drafter off 70.19 → 73.17 (+4.2 %), n=4; 113k prefill −1.8 % |
| I-038 | Q8_0 down projections (dense FFN, shared expert) via a column copy with relu² zero skip (new idea, ours) | v0.2.0 (E-017), 2026-12-25 | on/off: drafter off +1.6 %, MTP depth 2 +6.3 % (n=3, acceptance-noisy); P100 K 12,288 M 1 203 → 45 µs |
| I-001 | DSA indexer + top-k for long prompts: part 1 tiled scorer (v0.1.0), part 2 sampled-threshold top-k | v0.1.0 (E-015) + v0.2.0 (E-018), 2026-12-25 | part 1: 113k PP +14 %; part 2: 113k PP 2,446.8 → **2,673.4 tok/s (+9.3 %)** |
| I-016 | Sparse MQA prefill attention with 16-key tiles (P100 / V100) | v0.2.0 (E-019), 2026-12-25 | 113k PP 2,534.1 → **2,673.4 tok/s (+5.5 %)**; kernel 19.17 → 10.90 ms |
| I-039 | Prefill pipe chunk plan re-fitted for the tiled kernels: r 62 → 600, floor 512 → 256 (ours) | v0.2.0 (E-020), 2026-12-25 | 703 / 7,210 / 28,302 / 113,112 tokens: 407 / 1,454 / 1,781 / 2,673 → **463 / 1,574 / 2,392 / 2,798 tok/s** |
| I-006 | Faster P100 MXFP4 prefill expert kernel: tiled fp32 grouped kernel | v0.1.0 (E-014), 2026-12-25 | PP 7,210 / 28,302 / 113,112 tokens: 1,092.9 / 1,243.2 / 1,138.2 → **1,441.3 / 1,490.7 / 1,573.1 tok/s (+31.9 / +19.9 / +38.2 %)**; micro-bench ×3.86 on P100, ×2.08 on V100; decode unchanged |
| I-015 | MTP draft head over a measured token list (`--mtp-draft-vocab PATH`) | v0.1.0 (E-013), 2026-12-25 | +8.4 % TGS (MTP depth 2, temp 1.0: 73.70 → 79.87 tok/s median, n=4; 32,768 ids cover 99.81 %); drafter off and PP unchanged |
| I-101 | Pipelined prefill across the six cards | v0.0.1 (E-004, E-005) | 28k: 323 → 928 tok/s |
| I-102 | Port the main engine's pipe chunk plan | v0.0.1 (E-006) | 28k: 928 → 1,223 tok/s |
| I-103 | Remove host syncs from decode | v0.0.1 (E-007) | 28 → 0 host waits per token; +2–4 % |
| I-104 | P100 kernels without `dp4a` (exact fp32) | v0.0.1 (E-009) | +9.9 % TGS, more exact |
| I-105 | Sampling candidates on the GPU for MTP | v0.0.1 (E-011) | +6.6 % TGS with MTP at temp 1.0 |

## Rejected (measured)

| ID | Idea | Measurement | Date |
|---|---|---|---|
| I-008 | Row-piece hand-off between stages (main engine) | the 512-token chunk hand-off is ~4 ms; remaining gain ≪ 1 % | 2026-12-24 |
| I-009 | `NCX_TOPK_WARP=1` (one-warp top-k) | −4 % TGS | 2026-12-24 |
| I-010 | `--chunk-cap 2048` | neutral; kept as an option (E-010) | 2026-12-24 |
| I-011 | One more block on a V100 (split `5,11,17,22,32`) | does not fit: 12.75 GiB of experts spill to host RAM, TGS −10 % | 2026-12-24 |
| I-012 | FP16 per-expert cuBLAS for P100 prompt experts (main engine) | ~1.5 × slower than the grouped kernel at chunk 512 | 2026-12-24 |
| I-013 | MTP depth 3 | 66–75 tok/s, swings with acceptance; not better than depth 2 | 2026-12-24 |
| I-014 | KV cache `q8_0` / `q4_0` | slower than `bf16` on these cards | 2026-12-24 |
| I-003 | Cheaper output head on the last V100 | output.weight is already Q8_0 (855.6 MB); its 0.99 ms per token is ≈ 96 % of the V100's bandwidth, so a Q8_0 repack gains nothing; the MTP draft heads are already cut by I-015 | 2026-12-24 |
| I-017 | Host CPU clock + token table in RAM | the host governor is already `performance` with cores at 3,500 MHz; the token table is already read into host RAM at load (`nc_engine.cu:3950`) | 2026-12-24 |
| I-040 | Tiled prefill experts only at ≥ 24 tokens per expert (short prompts) | 703 tokens 411 → 292 tok/s, 7,210 1,454 → 899: the tiles win even at a few tokens per expert | 2026-12-25 |
| I-041 | Multi-token (MTP verify) Q8_0 GEMV with direct loads, no shared-memory ring | P100 ×0.96–1.04 vs the ring kernel on the big shapes (×1.15 only on small K 1,536 shapes): no gain | 2026-12-25 |
| I-005 | Better prefill stage balance by moving blocks (`--split-blocks`) | 4 one-block moves: none beats `5,11,17,23,32` at both 7k and 28k (best +2.2 % at 28k but −5.3 % at 7k); the slowest stage holds two DSA blocks | 2026-12-25 |

## Idea sources and credits

Sources (file:line in the source repository; Scream-P100 `m5n_*` files live in `engine-m5n/src/`, Strata-V100 paths are relative to its repo root):

- I-001 -> Scream-P100 m5n_pf.cuh:568-640, m5n_pf.cuh:1908-1976, m5n_pf.cuh:642-853, m5n_att.cuh:100-247; Strata-V100 src/kernels/cuda/qsa_select.cu:1096-…, 2951-2960
- I-016 -> Scream-P100 m5n_pf.cuh:970-1104 (k_attn5_s:980, k_attn5_e:1031, k_attn5_v:1056; k_attn_T4:901)
- I-017 -> Scream-P100 engine-m5n/tools/cpu_clock_while_busy.py:1-14, m5n.cu:3909-3923
- I-018 -> Scream-P100 m5n_kern.cuh:993, m5n_kern.cuh:1729, m5n_win.cuh:404-512, m5n_kern.cuh:1222-1299
- I-019 -> Scream-P100 m5n_kern.cuh:1329-1345, m5n_kern.cuh:1347-1377, m5n_kern.cuh:1391-1417, m5n_kern.cuh:1420-1449, m5n.cu:1242-1262
- I-020 -> Scream-P100 m5n_kern.cuh:1457-1537 (dnc_core:1460, k_exp_dnc:1528), m5n.cu:752, m5n.cu:778, m5n_pf.cuh:1453-1521
- I-021 -> Scream-P100 engine-m5n/README.md:211-221, engine-m5n/README.md:445
- I-022 -> Strata-V100 docs/NVIDIA_V100.md:498-513 (per-launch cost model; STRATA_FUSE_DECODE #1097)
- I-023 -> Strata-V100 src/kernels/cuda/qsa_prompt_attn.cu:1562-1565, 2533-2541, 1961
- I-024 -> Strata-V100 src/kernels/cuda/verify_kernels.cu:1844-1929 (ecap_redirect_kernel:1860), src/core/verify.cpp:1962-1974, include/strata/kernels/verify_kernels.hpp:120-124, src/program/generate.cpp:6044-6062, src/kernels/ecap_parity.cpp, docs/NVIDIA_V100.md:1822-1886 (tuning :288-340)
- I-025 -> Scream-P100 m5n_pf.cuh:2057-2162 (k_hgc), m5n_pf3.cuh:1-131 (k_hg3), m5n.cu:1875-1885, engine-mg/tools/sassfix.py:1-10, engine-q4e/src/q4e_g3.cuh:1-45
- I-006 -> Scream-P100 m5n_pf.cuh:1600-1698, m5n_pf.cuh:2162-2281, m5n_pf.cuh:2285-2367, m5n_pf.cuh:2370-2468, m5n_pf.cuh:2471-2547, m5n_pf.cuh:2550-2664, m5n.cu:2279-2285, m5n_pf.cuh:1453-1521; Strata-V100 src/kernels/cuda/iq_kernels.cu (dq_iq3_*_half), docs/NVIDIA_V100.md:630-648, src/prefill/moe_fp16tc.cu:64-125
- I-026 -> Scream-P100 m5n_kern.cuh:1125-1195 (q8w:1134, q8dot16:1139, k_mv3q:1155), m5n_win.cuh:306-367, m5n_win.cuh:87-144, m5n.cu:179, m5n.cu:487, m5n.cu:999-1030
- I-002 -> Strata-V100 src/ds4/ds4_iq.cu:1081-1218 (set_tc_kernel), src/ds4/ds4_iq.cu:1399-1422 (tc_ok), src/ds4/ds4_iq.cu:1609-1654; alternative src/kernels/cuda/qpn2_nvfp4.cu:1-302, docs/NVFP4.md:285-427
- I-027 -> Strata-V100 src/kernels/cuda/qsa_prompt_attn.cu:1562-1565, 2533-2541 (prompt_attn_v70_kernel precedent)
- I-028 -> Scream-P100 docs/SWITCHES.md:31,34,38,45,50,52,56,90,92,93,199, docs/HISTORY.md:47-49, docs/GUIDE.md:337-358
- I-029 -> Scream-P100 engine/src/p100_moe_rows.cuh:1-8, 837-860, engine/src/p100_moe_rows_k2560.cuh:1-29, docs/SWITCHES.md:50, 199
- I-030 -> Scream-P100 m5n_pf.cuh:642-853 (k_topk_list_T2:761), m5n_att.cuh:100-247, engine-q4e/src/q4e_pf_read.cuh, engine-q4e/src/q4e_pf.cuh, docs/HISTORY.md:465
- I-031 -> Scream-P100 engine-mg/tools/sassfix.py:1-10, engine-mg/README.md:199-213
- I-032 -> Scream-P100 engine/src/p100_iq_gemm.cuh:1-14, engine/src/p100_moe.cu:1-3, engine/src/p100_over.hpp:1-8, docs/GUIDE.md:337-345, docs/HISTORY.md:26, 42
- I-033 -> Strata-V100 src/kernels/cuda/fused_gr.cu:1279-1440 (hc_v100_on:1420), docs/NVIDIA_V100.md:553-560
- I-034 -> Strata-V100 src/kernels/cuda/qsa_prompt_attn.cu:1562-1565, 2533-2541, 1961
- I-035 -> Strata-V100 src/kernels/cuda/verify_kernels.cu:1844-1929 (ecap_redirect_kernel:1860), src/core/verify.cpp:1962-1974, include/strata/kernels/verify_kernels.hpp:120-124, src/program/generate.cpp:6044-6062, src/kernels/ecap_parity.cpp, service/strata-v100.service.d/98-verify-ecap.conf
- I-036 -> Strata-V100 src/core/nv_defaults.cpp:36-69
- I-037 -> Strata-V100 src/kernels/cuda/iq_kernels.cu:5581-6465 (kernel 5607-5814), src/prefill/prefill.cpp:1472-1483, 1521, 1843, 1932, 2821, 4680, docs/NVIDIA_V100.md:1600-1644
- I-054 -> upstream Strata PR #11085 (open; head 0a60d5e1950a), new `fused_gr.*` and its CMake entry, `hc_fast_parity` test

Credits:

- Idea/technique from Megla123/Scream-P100 (MIT, Megla123), engine-m5n/src/m5n_kern.cuh (LUT-free MXFP4 decode, column-major DOWN, fixed-order sums, Q8_0 dense GEMV)
- Idea/technique from Megla123/Scream-P100 (MIT, Megla123), engine-m5n/src/m5n_pf.cuh, m5n_pf3.cuh (FP16 HFMA2 dense and expert prefill kernels, DSA indexer/attention, sampled top-k), m5n_win.cuh, m5n_att.cuh
- Idea/technique from Megla123/Scream-P100 (MIT, Megla123), engine-mg/tools/sassfix.py (register-bank pass), engine-q4e/src/q4e_g3.cuh (k_gemm3)
- Idea/technique from Megla123/Scream-P100 (MIT, Megla123), engine/src/p100_iq_gemm.cuh, p100_moe_rows.cuh, p100_moe_rows_k2560.cuh (P100 prompt and row expert kernels)
- Idea/technique from jmnargi/Strata-V100 (MIT, Niko1221 and the Strata contributors; fork changes by Jonathan Nargi and contributors), src/kernels/cuda/verify_kernels.cu (ecap_redirect_kernel, verify_ecap), src/core/verify.cpp, include/strata/kernels/verify_kernels.hpp
- Idea/technique from jmnargi/Strata-V100 (MIT, Niko1221 and the Strata contributors; fork changes by Jonathan Nargi and contributors), src/kernels/cuda/qsa_select.cu (STRATA_TOPK_COMPACT), qsa_prompt_attn.cu (prompt_attn_v70_kernel, PA_V70_PREFETCH), src/kernels/cuda/iq_kernels.cu (gemm_iq_f16_grouped, WMMA lean)
- Idea/technique from jmnargi/Strata-V100 (MIT, Niko1221 and the Strata contributors; fork changes by Jonathan Nargi and contributors), src/core/nv_defaults.cpp (sm_70 table), src/prefill/prefill.cpp (wmma_lean), src/kernels/cuda/fused_gr.cu (hc_v100)
- Idea/technique from jmnargi/Strata-V100 (MIT, Niko1221 and the Strata contributors; fork changes by Jonathan Nargi and contributors), src/inkling2/inkling2_engine.cu + src/kernels/cuda/native_mmvq.cu (STRATA_Q8_HEAD_PACK)
- Idea/technique from Project Maya (MIT, Peasant Smith and the Project Maya contributors), src/ds4/ds4_iq.cu (set_tc_kernel), via jmnargi/Strata-V100
- Idea/technique from dnv2003/v100-skinny (Apache-2.0, dnv2003), kernels/skinny_kernels.cu (QPN2 mma8n8k4 dataflow), via jmnargi/Strata-V100 — Apache-2.0 notice, attribution and statement of changes required if this route is taken
- Idea/technique from upstream Strata PR #11085 (Niko1221/Strata, MIT), STRATA_HC_FAST, new `fused_gr.*` (not merged upstream yet)

Our kernels so far are our own code written from these ideas. A file that ports code from either repository must carry
the matching header line:

- `Portions from Scream-P100 (https://github.com/Megla123/Scream-P100), MIT License, Copyright (c) 2026 Megla123.`
- `Adapted from jmnargi/Strata-V100 (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors; fork changes by Jonathan Nargi and contributors).`
