# Ideas tracker

Every idea for this fork gets an ID here before work starts. An idea becomes a `feature/<name>` branch, is measured
A/B on the rig, and lands in a release ([RELEASES.md](RELEASES.md)) — or is rejected with the measurement that killed it.

Status: **open** (not started) · **active** (a feature branch exists) · **done** (in a release) · **rejected** (measured, no gain).

## Open

| ID | Idea | Area | Why (evidence) | Expected gain | Files likely touched | Status |
|---|---|---|---|---|---|---|
| I-001 | Faster DSA indexer for long prompts (> 64k tokens) | prompt speed | 113k prompt: 988 tok/s vs 1,605 on the previous engine; the indexer scans every earlier key per token | long-prompt PP toward the 28k level | `nc_engine.cu` (DSA mixer), `nc_kernels.cu` | open |
| I-002 | V100 tensor-core kernels for the MXFP4 verify experts (T = 2…6) | decode speed | the MTP verify step costs ~1.7–2 × a normal step | +5–10 % TGS with MTP | `nc_kernels.cu` | open |
| I-003 | Cheaper output head on the last V100 | decode speed | `lm_head` GEMV 0.99 ms per token = ~6 % of a token, plus ~2.7 heads per MTP step | +3–6 % TGS | `nc_engine.cu`, `nc_kquant_kernels.cu` | open |
| I-004 | CUDA graphs for the 8 DSA blocks | decode speed | DSA blocks run eagerly because their kernels take the position as an argument | +1–3 % TGS | `nc_engine.cu`, `nc_kernels.cu` | open |
| I-005 | Better stage balance in prefill | prompt speed | the two busiest P100 stages take ~21 s of a 28k prefill, the V100s ~10 s (they wait); V100s have ~1.2 GiB free | +5–15 % PP if VRAM allows | `--split-blocks`, placement in `nc_engine.cu` | open |
| I-006 | Faster P100 MXFP4 prefill expert kernel: tiled fp32 grouped kernel (64 tokens of one expert x 64 rows a CTA, weights decoded once per tile into smem, 4 x 4 fma per thread) | prompt speed | 64k-prompt profile: the 8-token grouped kernels are ~69 % of the busiest P100 stage at ~13 % of fp32 peak; micro-bench x3.86 on P100 (51 % of peak), x2.08 on V100 | MEASURED (ab-nc, same session vs develop): PP 7,210 / 28,302 / 113,112 tokens = 1,092.9 / 1,243.2 / 1,138.2 → **1,441.3 / 1,490.7 / 1,573.1 tok/s (+31.9 / +19.9 / +38.2 %)**; decode unchanged | `nc_kernels.cu`, `nc_kernels.cuh`, `nc_engine.cu`, `nc_unit_test.cpp` | active (`feature/nc-mxfp4-tile-prefill`, next release) |
| I-007 | Take in upstream Strata releases after v0.2.41 | maintenance | upstream moves fast; fixes and new models | — | merge of an upstream tag (MAINTAINING.md §3) | open |
| I-015 | MTP draft head over a measured token list (`--mtp-draft-vocab PATH`) | decode speed | each MTP draft runs the full 262,144-row head (~1 ms on the last V100); 32,768 measured ids cover 99.81 % of 4 M tokens of code + docs | MEASURED +8.4 % TGS (MTP depth 2, temp 1.0: 73.70 → 79.87 median, n=4); drafter off and PP unchanged | `nc_engine.hpp`, `nc_engine.cu`, `nc_main.cpp`, `tools/manhattan/draft_vocab.py` | active (`feature/nc-mtp-draft-vocab`, next release) |

## Done

| ID | Idea | Release | Result |
|---|---|---|---|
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
