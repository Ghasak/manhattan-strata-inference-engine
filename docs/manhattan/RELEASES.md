# Release tracker

Every release of Manhattan Strata gets one row in the table and one section below it. A release is a
`release/vX.Y.Z` (or `hotfix/vX.Y.Z`) branch merged into `master` and tagged `vX.Y.Z` (see [BRANCHING.md](BRANCHING.md)).
The `gitflow-guard` check refuses a release whose version has no row and no `## vX.Y.Z` section here, or does not match
[`MANHATTAN_VERSION`](../../MANHATTAN_VERSION).

Versioning: **vMAJOR.MINOR.PATCH**, our own numbers (independent of upstream's). PATCH = fixes and hotfixes;
MINOR = a new enhancement or a move to a newer upstream base; MAJOR = a change that breaks the run flags or the config
format. The upstream base is recorded in every row.

| Version | Date | Upstream base | Model(s) | Headline | Enhancements | Rig build / profile | Status |
|---|---|---|---|---|---|---|---|
| [v0.5.1](#v051) | 2027-01-02 | Strata v0.2.49 (`3a78c82f`) | as v0.5.0 | Documents and figures for v0.5.0; no engine change | — | none (the rig runs v0.5.0) | released |
| [v0.5.0](#v050) | 2027-01-02 | Strata v0.2.49 (`3a78c82f`) | Qwen3.8-Flash-Next UD-IQ4_XS + NemoChonk-Nano-95B-A7B | Upstream Strata v0.2.45 to v0.2.49 merged; learned draft stop rule and penalties inside the pipeline get their first tag | E-031 … E-033 | build-027 / profile-032 (Flash-Next) | **live** (since 2027-01-02) |
| [v0.4.0](#v040) | 2026-12-28 | Strata v0.2.44 (`464a7bde`) | Qwen3.8-Flash-Next UD-IQ4_XS + NemoChonk-Nano-95B-A7B | Upstream Strata v0.2.42 to v0.2.44 merged, all our changes kept; repeatable upstream sync tool and log | E-029, E-030 | build-024 / profile-026 (Flash-Next), profile-027 (NemoChonk) | superseded (live 2026-12-28; its code + E-032 + E-033, build-026 / profile-030, is the rollback) |
| [v0.3.1](#v031) | 2026-12-28 | Strata v0.2.41 (`b931c306`) | as v0.3.0 | Documents, README speed figures, all-core builds; no engine change | — | none (the rig runs v0.3.0) | released |
| [v0.3.0](#v030) | 2026-12-28 | Strata v0.2.41 (`b931c306`) | Qwen3.8-Flash-Next UD-IQ4_XS (main engine) + NemoChonk-Nano-95B-A7B (unchanged) | Flash-Next prompts on P100: FP16 / FP32 expert tiles; Q5_0 and Q6_K decode kernels; one build with both engines | E-024 … E-028 | build-023 / profile-025 | superseded (live 2026-12-28 from 00:57 JST) |
| [v0.2.4](#v024) | 2026-12-25 | Strata v0.2.41 (`b931c306`) | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | Copy (lookup) drafts behind a measured cost gate, on by default with MTP | E-023 | build-022 / profile-024 | superseded |
| [v0.2.3](#v023) | 2026-12-25 | Strata v0.2.41 (`b931c306`) | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | Hotfix: image chats use whole-segment pipelined prefill; 1M context | E-022 | build-021 / profile-023 | superseded by v0.2.4 |
| [v0.2.1](#v021) | 2026-12-25 | Strata v0.2.41 (`b931c306`) | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | Hotfix: fast image encoding (GPU patch embed / merger / encoder blocks, parallel per-card encode, image cache) | E-021 | build-019 / profile-021 | superseded by v0.2.3 |
| [v0.2.0](#v020) | 2026-12-25 | Strata v0.2.41 (`b931c306`) | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | Faster decode (W2 column layout, Q8_0 down projections) and long prompts (sampled top-k, sparse MQA, re-fitted pipe) | E-016 … E-020 | build-018 / profile-020 | superseded (second rollback) |
| [v0.1.0](#v010) | 2026-12-25 | Strata v0.2.41 (`b931c306`) | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | Faster prompts (tiled expert + indexer kernels) and decode (draft-word list) | E-013 … E-015 | build-017 (built, not run live) | released |
| [v0.0.1](#v001) | 2026-12-24 | Strata v0.2.41 (`b931c306`) | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | First release: 6-card P100 + V100 support for the nc engine | E-001 … E-012 | build-016 / profile-019 | superseded |

---

## v0.5.1

*2027-01-02 · tag `manhattan-v0.5.1` · release from `develop` (`release/v0.5.1`) · upstream base Strata v0.2.49 (`3a78c82f`).*

No file under `engine/` or `terminal/` differs from v0.5.0, so the rig keeps running build-027. README and guides now describe v0.5.0. Figures 1 to 3
are redrawn (two engines, both card splits, the real v0.5.0 branches); figure 9 (v0.5.0 against the build before) and figure 10 (writing-speed
steps) are new. The measurements and ship notes of v0.5.0 are added below.

## v0.5.0

*2027-01-02 · tag `manhattan-v0.5.0` · release from `develop` (`release/v0.5.0`) · upstream base Strata v0.2.49 (`3a78c82f`).*

**Why:** more reliable chats from upstream, and a tag for the engine changes the rig has run since 2026-12-28 without one. 1,176 upstream
commits merged; four files conflicted. What upstream brings and how each conflict was resolved: [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md#v0249).

| ID | Change | Area | Files | Switch |
|---|---|---|---|---|
| E-031 | Upstream Strata v0.2.49: thinking restored only into its exact conversation (replaces E-012), NemoChonk tool-call repairs, fair waiting line, thinking-end fixes, copy-draft re-probe | front end, main engine | see the sync log | — |
| E-032 | I-048: learned stop rule for the MTP draft chain, used with `--spec 3`; idea from Megla123/Scream-P100 (MIT). Measured 2026-12-28: short prompts +3.4 % writing speed | main engine | `spec/stop_iso.hpp`, `window_rule.hpp`, `generate.cpp`, `tools/manhattan/stop_iso_fit.py` | opt-in `STRATA_MTP_STOP_ISO=<table>` |
| E-033 | I-052: presence / repetition penalties inside the overlapped two-window loop. Measured 2026-12-29: requests without thinking 66.5–66.9 → 87.0 tok/s | main engine | `generate.cpp` | opt-in `STRATA_PIPELINE_PENALTY=1` |

Also in the code, off by default, measured without a gain: I-051 (`STRATA_SPEC_COUPLED_PIPE=1`), I-053 (`STRATA_PIPELINE_DEPTH=3`).

**Changed defaults from upstream:** `think_eos_ban` (Flash-Next) and `tool_markup_retry` (NemoChonk) are on unless the config turns them off.

### Shipped (2027-01-02)

Live since 15:41 JST as build-027 / profile-032: the settings of the build before, plus `"think_eos_ban": false` to keep the old behaviour. About 6.5
minutes offline. Gates: 801 front-end tests without a failure (17 skipped); `native_i8_parity` and `nc_unit_test` pass on a P100 and a V100; text,
picture and tool-call requests answered correctly; 24,568 of 24,576 experts on the cards.

### Measured (live server, the build before → v0.5.0, same prompts and seeds, 256 out, one pass each)

| Requests | Prompt read, tok/s | First token, s | Writing, tok/s | Draft acceptance |
|---|---|---|---|---|
| about 680 tokens, no thinking (4) | 400 → 399 | 1.72 → 1.73 | 77.1 → 78.5 | 0.777 → 0.785 |
| about 680 tokens, thinking (4) | 426 → 430 | 1.61 → 1.60 | 76.2 → 75.7 | 0.830 → 0.824 |
| 27,997 tokens (2) | 2,056 → 2,081 | 13.67 → 13.51 | 72.8 → 84.2 | 0.787 → 0.898 |
| 97,885 tokens (1) | 2,494 → 2,583 | 39.37 → 38.02 | 74.4 → 70.2 | 0.821 → 0.809 |
| temperature 0 (6) | 356 → 369 | 1.91 → 1.85 | 84.8 → 82.9 | 0.845 → 0.838 |
| all 17 pooled | 1,727 → 1,771 | 4.92 → 4.80 | 78.6 → 79.3 | 0.815 → 0.826 |

The build before is v0.4.0 code + E-032 + E-033 (build-026). No gain is claimed: writing follows draft luck, and the P100s were 8 to 17 °C cooler in the
second run. A parked chat answers again after 0.557 s (0.567 s before).

At temperature 0 neither build repeats its own text, so equal text cannot be proven. In one of three prompts both v0.5.0 runs left both older runs at
the same character. That may be chance or a last-digit difference; it was not investigated.

**Limits:** upstream claims no speed-up for these two models. NemoChonk was not run with this release: one math step (GDP sums) is written in a
new order, so its last bits may differ.

## v0.4.0

*2026-12-28 · tag `manhattan-v0.4.0` · release from `develop` (`release/v0.4.0`) · upstream base Strata v0.2.44 (`464a7bde`).*

**Why:** the first move to a newer upstream base. 138 upstream commits are merged; seven files conflicted and our changes stay in all of them.
What upstream brings and how each conflict was resolved: [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md#v0244).

| ID | Change | Area | Files | Switch |
|---|---|---|---|---|
| E-029 | Upstream Strata v0.2.44: fixes for stopped requests, tool calls, streaming and answer routing | both engines, front end | see the sync log | — |
| E-030 | `upstream-sync.sh` (`check`, `start`, `verify`, `log`), its self-test, the sync log, and a `gitflow-guard` rule that asks for the log entry | tools | `tools/manhattan/upstream-sync.sh`, `tools/gitflow/check.sh`, `docs/manhattan/UPSTREAM_SYNC.md` | — |

**Changed default (NemoChonk):** a sampled request without a seed now gets a random seed (before: 42).

**Limits:** no test was run on the cards for this release (owner's order), so its speed is not measured; the figures in the README are v0.3.0's.

## v0.3.1

*2026-12-28 · tag `manhattan-v0.3.1` · release from `develop` (`release/v0.3.1`) · upstream base Strata v0.2.41 (`b931c306`).*

No file under `engine/` or `terminal/` differs from v0.3.0, so the rig keeps running build-023. README and guides describe v0.3.0, with
figures 5 to 8; `build-all.sh` uses all CPU cores and compiles the sm_60 and sm_70 passes of a file in parallel (`nvcc --threads 2`; this
flag has not been used for a full build yet).

## v0.3.0

*2026-12-28 · tag `manhattan-v0.3.0` · release from `develop` (`release/v0.3.0`) · upstream base Strata v0.2.41 (`b931c306`).*

**Why:** the first release that works on the main `strata` engine, for Qwen3.8-Flash-Next on 4 × P100 + 2 × V100. One build
(`tools/manhattan/build-all.sh`) now holds both engines; `rig/dm-model flashnext | mistral` switches the served model. No file of the
nc (Mistral) engine or of the front end differs from v0.2.4.

### Enhancements

| ID | Change | Area | Files | Measured effect (P100-16, 2026-12-27) | Switch |
|---|---|---|---|---|---|
| E-024 | I-045: FP32 tile form of the int8 prompt-expert kernels on sm_60, bit-identical to the dp4a tiles | prompt speed | `i8p_pascal.cuh`, `i8_expert.cuh`, `iq_kernels.cu` | one layer, IQ3_XXS / Q5_0, 4,096 tokens: 153.4 (FP16 + cuBLAS) → 87.1 ms | on; `STRATA_I8_P100=0` |
| E-025 | I-032: FP16 (HFMA2) tile form, technique from Megla123/Scream-P100 (MIT); FP16 rounding | prompt speed | `i8p_half2.cuh` | the same layer: 87.1 → 53.0 ms; error against the FP32 reference 1.44 % (tile 6: 1.43 %) | opt-in `STRATA_I8_HALF2=1` |
| E-026 | I-046: Q5_0 down experts on the decode-once 8-lane kernels, bit-identical | decode speed | `iq_kernels.cu` | 12 experts × 3 tokens: 262 → 68 µs (V100 72 → 33 µs); no whole-model gain proven | on; `STRATA_Q50_SPLIT=0` |
| E-027 | I-047: P100 Q6_K decode GEMV (16-byte ring loads, FP32) | decode speed | `q6k_p100.cuh`, `native_mmvq.cu` | 2560 × 10240: 105.9 → 67.9 µs (1 column), 172.2 → 117.2 µs (3); 2560 × 512 at 1 column is slower (9.6 → 13.0 µs); relative error 8e-8 | on; `STRATA_Q6_P100=0` |
| E-028 | `build-all.sh` (both engines), `rig/dm-model` | tools | `tools/manhattan/` | — | — |

`STRATA_VERIFY_ECAP` (I-035, adapted from jmnargi/Strata-V100, MIT) is in the code, off, and was never measured here: it changes the output.

### Whole model (MEASURED, server, temp 1.0 / top_p 0.95, 256 out, cards at 60 C or less before each long read, fans 3,000 RPM)

| Prompt tokens | v0.2.4 build, profile-017 settings | this code + the switches below, without E-027 | Gain |
|---|---|---|---|
| 757 (n = 6, median) | 360 tok/s, TTFT 2.12 s | 455 tok/s, 1.69 s | +26 % |
| 28,544 (n = 2) | 1,266 tok/s, 22.6 s | 1,819 tok/s, 15.8 s | +44 % |
| 98,282 (n = 2) | 1,684 tok/s, 58.5 s | 2,454 tok/s, 40.2 s | +46 % |

Switches that already existed and are now set in profile-025: `STRATA_HGEMM_SM60=3`, `STRATA_SELECT_SIMT=1`, `STRATA_TOPK_ACTIVE_ANY=1`,
`STRATA_TOPK_STREAM=0`, `--prefill-pipe 1200`; the profile also makes the prompt buffers smaller (`--prefill`), measured in the shipped table below. A P100 falls from 1,328 to about 600 MHz near 80 C and then holds back the whole pipeline.

### Shipped speeds (MEASURED, server, test port, temp 1.0 / top_p 0.95, 256 out, medians; cards at 60 C or less before each long read)

Shipped settings of profile-025, all kernels on (E-024 … E-027): `--prefill 3072`, `--prefill-pipe 1200`, `STRATA_HGEMM_SM60=3`,
`STRATA_SELECT_SIMT=1`, `STRATA_TOPK_ACTIVE_ANY=1`, `STRATA_TOPK_STREAM=0`, `STRATA_I8_HALF2=1`. Old arm: v0.2.4 code with the old settings.

| Prompt tokens | v0.2.4 code, old settings | v0.3.0 code, shipped settings | Gain |
|---|---|---|---|
| 758 (n = 6, median) | 360 tok/s, TTFT 2.12 s | **456 tok/s**, **1.68 s** | +27 % PP, −21 % TTFT |
| 28,545 (n = 2) | 1,266 tok/s, 22.60 s | **2,145 tok/s**, **13.36 s** | +69 % PP, −41 % TTFT |
| 98,283 (n = 2) | 1,684 tok/s, 58.50 s | **2,610 tok/s**, **37.77 s** | +55 % PP, −35 % TTFT |

Prompt sizes as printed by the bench; the old arm read 756 / 28,543 / 98,281 tokens. 2048-token prompt buffers (`--prefill 2048`, arm-cap2k)
were faster at 28k (2,207 tok/s, 12.99 s) and slower at 98k (2,521 tok/s, 39.10 s): not chosen. Writing speed at temperature 1.0 moves
with draft acceptance and has no proven whole-model gain; E-026 and E-027 are micro-benchmarked kernel wins only.

### Ship (2026-12-28)

- **Live since 2026-12-28 00:57:52 JST** as build-023 / profile-025 on the rig: **Qwen3.8-Flash-Next UD-IQ4_XS** on the main `strata`
  engine, 4 × P100 + 2 × V100, context 262,144, one writer with 20 parked chats in RAM (100 GiB, parked from 1,024 tokens).
- Shipped settings: `--prefill 3072`, `--prefill-pipe 1200`, `STRATA_HGEMM_SM60=3`, `STRATA_SELECT_SIMT=1`, `STRATA_TOPK_ACTIVE_ANY=1`,
  `STRATA_TOPK_STREAM=0`, `STRATA_I8_HALF2=1`.
- `bin/strata` of build-023 comes from commit `55c0f087b`, whose `engine/` folder equals the tag `manhattan-v0.3.0` (`be20e6c0b`).
- 20-chat parking test on the live engine: 20 of 20 passed (return TTFT median 0.62 s, first read 2.47 s). Answer check: 8 of 8.
- Rollback: `dm-model mistral` (profile-024 on build-022, v0.2.4).

### Known limits

- `native_grouped_parity` fails 48 cases on a P100, all IQ3_S / IQ4_XS; v0.2.4 fails the same 48. Flash-Next does not use that pair.
- Writing speed at temperature 1.0 moves with draft acceptance; no whole-model writing gain is proven.

## v0.2.4

*2026-12-25 · tag `manhattan-v0.2.4` · release from `develop` (`release/v0.2.4`) · upstream base Strata v0.2.41 (`b931c306`).*

**Why:** at the live 1M settings decode is ~92 tok/s on fresh text but the model often repeats text that is already
in the chat (code rewrites, edits, quoted files). MTP depth 2 guesses at most 2 tokens a step; a copy of the chat can
propose up to 5 and is usually right.

### Enhancements

| ID | Change | Area | Files | Measured effect | Switch |
|---|---|---|---|---|---|
| E-023 | I-021: copy (suffix lookup) drafts offered next to MTP drafts on every decode step; a host-side gate measures each step kind's wall time per verify-row count and a decayed per-token acceptance (MTP, lookup by match length) and verifies the copy only when it gives more expected tokens per ms; re-probes a turned-down bucket every 16th offer. Output exact (greedy) / exactly distributed (speculative sampling) | decode | `nc_lookup_gate.hpp` (new), `nc_engine.cu`, `nc_engine.hpp`, `nc_main.cpp`, `nc_unit_test.cpp`, `tools/manhattan/rig/gate_ab.sh` | see A/B below | `STRATA_NC_LOOKUP_GATE=0` |

### A/B (MEASURED, AB-04a, CLI, live 1M flags, MTP depth 2, temp 1.0 / top_p 0.95, 384 tokens, n = 4, vs build-021 / v0.2.3)

| Prompt | v0.2.3 tok/s (median) | v0.2.4 tok/s (median) | Delta | Copy drafts accepted |
|---|---|---|---|---|
| essay (fresh text) | 91.8 | 94.7 | +3.2 % (noise) | 14–74 % (gate turns most offers down) |
| code rewrite (6,000-char file, one rename) | 117.0 | 161.2 | **+37.8 %** | 98.7 %, 5.54 tok/step |
| edit one function | 77.1 | 100.7 | **+30.6 %** | 79–92 % |

Unit tests PASS on P100-16 and V100 (`test_lookup_gate`); `STRATA_NC_LOOKUP_GATE=0` = v0.2.3 speed (117.1 / 116.2 tok/s on
the code prompt). Greedy chat check (AB-05): v0.2.3 run 1 vs run 2 already differ at a near-tie (byte 141, the known
atomicAdd behaviour); v0.2.4 run 1 is byte-identical to v0.2.3 run 2.

### Not in this release

DSA-01 (`feature/nc-dsa-dec-multi`, MTP-verify indexer scorer reading each key once + multi-CTA top-k): kernel 1.11–1.26×
faster at T = 3 and decode +7.6 % at 400k tokens (AB-05), but its own unit test FAILS (top-k set differs from the one-CTA
kernel: 260–269 indices on bit-identical scores) — held back until that is understood.

## v0.2.3

*2026-12-25 · tag `manhattan-v0.2.3` · hotfix from `master` (`hotfix/v0.2.3`) · upstream base Strata v0.2.41 (`b931c306`).
Note: tag `manhattan-v0.2.2` was created by mistake on the v0.2.1 merge commit (`ac2bd08e7`) before its PR merged;
tags cannot be moved, so that number is skipped (no v0.2.2 release).*

**Problem (MEASURED, live, 2026-12-25 17:40–17:53):** long chats with images (70–80k tokens, 8 images, all images
from the cache) read the prompt at 680–820 tok/s, while text-only chats read at 2,000+ tok/s; decode 82–98 tok/s
(normal). Cause (upstream serve code): an image request cut every text segment into `max_chunk` (4,096) pieces, each a
separate short 6-stage pipeline fill + drain, instead of handing the whole segment to the pipelined prefill as the
text-only path does.

### Enhancements

| ID | Change | Area | Files | Measured effect | Switch |
|---|---|---|---|---|---|
| E-022 | Image requests hand each text / image segment to the engine whole under `--prefill-pipe` (PP progress kept through the chunk callback) | images / PP | `nc_main.cpp` | see the gate below | — |

### Ship (2026-12-25)

- **profile-022** = profile-021 + `--ctx 1048576` with the old split `5,11,17,23,32`: only 93.8 % of the experts fit in VRAM
  at 1M, so `switch.sh` rolled back to profile-021 by itself. Never live.
- **profile-023 (live since 18:18:00 JST)** = profile-021 with only `exe` (build-021), `--ctx 262144 -> 1048576`,
  `--split-blocks 5,11,17,23,32 -> 6,12,18,25,33` (14,848 / 14,848 experts in VRAM at 1M), `log`, `_ticket`, `_note`.
  Parking unchanged: `--conversation-cache-mib 102400`, `--conversation-cache-slots 20`, `--conversation-cache-min-tokens 1024`.

### Gate (MEASURED, bench.py, temp 1.0 / top_p 0.95, 256 out; TGS / PP / TTFT)

| Prompt | v0.2.0 / profile-020 | v0.2.3 test c1m_a (:18091) | v0.2.3 / profile-023 live (:8091) |
|---|---|---|---|
| 703 | 107.3 / 473.9 / 1.48 s | 114.3 / 456.2 / 1.55 s | 110.3 / 469.1 / 1.50 s |
| 28,302 | 83.2 / 2,114.0 / 13.39 s | 81.1 / 2,062.4 / 13.72 s | 76.9 / 2,065.4 / 13.70 s |
| 113,112 | 83.5 / 2,315.4 / 48.85 s | 69.9 / 2,502.7 / 45.20 s | 87.3 / 2,397.6 / 47.18 s |

TGS at temp 1.0 moves with MTP acceptance (113k: 45 % on c1m_a, 65 % live).
Long image chat (98,659 tokens, 4 new screenshots): text part read at ~2,770 tok/s (was 680–820 before E-022).

### Known limit

At 1M context each card has less free VRAM; `image_encode_devices()` then finds room for the picture encoder on one card
only, so 4 new pictures in one request encode one by one (~40 s; ~14 s in parallel at 262k). One new picture costs
~10–13 s either way; repeated pictures come from the image cache. The encoder log phase `h2d` includes GPU compute
(the synchronous weight copy waits for the previous GEMMs). Next idea: I-044 (smaller encoder working memory). E-022 = idea I-043.

---

## v0.2.1

*2026-12-25 · tag `manhattan-v0.2.1` · hotfix from `master` (`hotfix/v0.2.1`) · upstream base Strata v0.2.41 (`b931c306`)*

**Problem (MEASURED, live, 2026-12-25 16:40):** a chat client sent 4 screenshots per turn; each turn spent 160–340 s
"reading the prompt" while the GPUs sat idle and one CPU core ran at 100 %. Cause: the Pixtral vision encoder
(`nc_mmproj.hpp`, upstream code, the same in v0.0.1) ran the patch embedding (6.7 G multiply-adds) and the patch merger
(9 G) as double-precision loops on one CPU core, all elementwise steps on one core, copied every activation between host
and card for every linear and attention head, re-read the weights for every image, and re-encoded every image on every
turn. Same-session check with the operator's 2000 × 1397 screenshot: v0.2.0 88 s and v0.0.1 89 s to the first token
(1 image); v0.2.0 > 300 s with 4 images.

### Enhancements

| ID | Change | Area | Files | Measured effect | Switch |
|---|---|---|---|---|---|
| E-021 | Fast image encoding: patch embedding + patch merger as fp32 GEMMs on the card; the encoder blocks with all activations resident on the card (RMSNorm / RoPE / SiLU / residual kernels, heads read in place); block weights read once (f32 host cache, ~1.6 GB); elementwise host steps on up to 16 threads; images not seen before are encoded at the same time, one card each (most free VRAM first); the last 16 encoded images are cached by content hash; per-image phase timers in the `[mmproj]` log line | images / TTFT | `nc_mmproj.hpp`, `nc_engine.cu`, `nc_engine.hpp`, `nc_main.cpp` | operator's screenshot (1540 × 1092 after resize, 2,183 vision tokens), HTTP server, temp 1.0: 1 new image TTFT **88 s → 15.8 s**; 4 new images **> 300 s → 22.7 s**; the same 4 images again **10.0 s**; encoder output rms identical (0.0619 vs 0.0619); answer still reads 「自由なお人どすなあ」 (Kyoto dialect) | — |

Unit tests PASS on P100 and V100. Text decode / prefill code is unchanged from v0.2.0.

### Known limits

Prefix reuse still stops at the first image of a conversation (upstream rule), so the text after the images is read
again on each turn; one new image still costs ~12.5 s of GPU time on a P100 (fp32 attention over ~8,600 patches).
Next ideas: reuse across identical images (content hash), opt-in lower image size cap.

---

## v0.2.0

*2026-12-25 · tag `manhattan-v0.2.0` · upstream base Strata v0.2.41 (`b931c306`) · released through `release/v0.2.0`*

**Model:** NemoChonk-Nano-95B-A7B (Mistral 5 Nano), CHiPS-Abliterated **UD-Q4_K_XL** GGUF + `mmproj-BF16.gguf`
(vision) + `mtp-…-Q8_0.gguf` (MTP drafter) + Mistral `tekken.json` tokenizer. Engine: `strata-nemochonk`
(the `nc` engine in `engine/src/nemochonk/`). Upstream base unchanged: Strata v0.2.41.

**Rig:** 4 × Tesla P100 (one 12 GB, three 16 GB) + 2 × Tesla V100-PCIE-16GB, CUDA 12.9, split `5,11,17,23,32`,
all 14,848 experts in VRAM. Baseline: v0.1.0 (build-017). Live: build-018 / profile-020 since 2026-12-25 12:26 JST (rollback: profile-019 / build-016).

### Enhancements

| ID | Change | Area | Files | Measured effect | Switch |
|---|---|---|---|---|---|
| E-016 | Expert W2 column layout + relu² zero skip in decode/verify; MTP verify through the batched per-task kernels; W1 v2 loads before the x barrier | decode speed | `nc_kernels.cu`, `nc_kernels.cuh`, `nc_engine.cu`, `nc_unit_test.cpp` | CLI decode, MTP depth 2, temp 1.0: 76.00 → 91.78 tok/s (+20.8 %, n=4); drafter off: 70.19 → 73.17 (+4.2 %); 113k prefill −1.8 % (P100 MODE 2 tile loader) | on by default; `STRATA_NC_W2T=0`, `STRATA_NC_VERIFY_BATCHED=0` turn them off |
| E-017 | Q8_0 down projections (dense FFN K 12,288 + shared expert K 4,096) through a column copy with relu² zero skip in decode/verify on sm < 80, built at load in leftover VRAM (0.05–0.14 GiB per card) | decode speed | `nc_kquant_kernels.cu`, `nc_kernels.cuh`, `nc_engine.cu`, `nc_unit_test.cpp` | On/off toggle: drafter off 74.43 → 75.62 tok/s (+1.6 %); MTP depth 2 94.04 → 99.95 tok/s (+6.3 %, acceptance-noisy, n=3); micro-bench P100 K12288 M1 203.2 → 44.7 µs | on by default; `STRATA_NC_Q8T=0` turns it off |
| E-018 | Sampled-threshold DSA top-k for prefill and MTP verify; fallback to full radix | prompt speed | `nc_kernels.cu`, `nc_kernels.cuh`, `nc_unit_test.cpp` | 113k prefill toggle: 2,446.8 → 2,673.4 tok/s (+9.3 %) | on by default; `STRATA_NC_TOPK_SAMPLED=0` turns it off |
| E-019 | Sparse MQA prefill attention with 16-key tiles for P100 / V100 | prompt speed | `nc_kernels.cu`, `nc_kernels.cuh`, `nc_unit_test.cpp` | 113k toggle: 2,534.1 → 2,673.4 tok/s (+5.5 %); micro-bench P100 19.17 → 10.90 ms | on by default; `STRATA_NC_MQA_LPK=0` turns it off |
| E-020 | Prefill pipe chunk plan re-fitted for the tiled kernels: r 62 → 600, floor 512 → 256 | prompt speed | `nc_engine.cu` | At 703 / 2,048 / 7,210 / 28,302 tokens: 407 / 907 / 1,454 / 1,781 → 463 / 907 / 1,574 / 2,392 tok/s; 113k: r 350 gave 2,798–2,802 vs 2,673; r 600 at 113k: 2,797.9 tok/s | on by default; env `STRATA_PF_PIPE_R`, `STRATA_PF_PIPE_FLOOR` |

### Ideas behind this release

From [IDEAS.md](IDEAS.md): I-020 (expert W2 column layout, E-016), I-038 (Q8_0 down projections, E-017, new idea,
ours), part 2 of I-001 (sampled top-k, E-018), I-016 (sparse MQA prefill attention, E-019) and I-039 (re-fitted pipe
chunk plan, E-020, ours). Tried and dropped during v0.2.0: tiled experts only at ≥ 24 tokens per expert, multi-token
direct-load Q8_0 GEMV without smem ring, and 4 split alternatives (none beats `5,11,17,23,32`).

### Where each gain came from

| Gain | Idea | Source repository |
|---|---|---|
| Writing speed | expert W2 column layout, relu² zero skip, batched verify (E-016) | Scream-P100 (Megla123, MIT), column-major DOWN with relu² skip (`k_exp_dnc`) |
| Writing speed | Q8_0 down projections (E-017) | ours (new idea I-038) |
| Reading speed at long prompts | sampled top-k (E-018) | Scream-P100 (Megla123, MIT), sampled top-k (`m5n_pf.cuh`); also in Strata-V100 (jmnargi, MIT), `qsa_select.cu` |
| Reading speed at long prompts | sparse MQA prefill attention with 16-key tiles (E-019) | Scream-P100 (Megla123, MIT), `k_attn5` |
| Reading speed and first token at 28k | prefill pipe chunk plan re-fitted (E-020) | ours (re-fitted) |

### Files touched (v0.1.0 → v0.2.0)

| File | Lines + / − | Enhancements |
|---|---|---|
| `engine/src/nemochonk/nc_engine.cu` | +86 / −11 | E-016, E-017, E-020 |
| `engine/src/nemochonk/nc_kernels.cu` | +550 / −20 | E-016, E-018, E-019 |
| `engine/src/nemochonk/nc_kernels.cuh` | +43 / −2 | E-016 … E-019 |
| `engine/src/nemochonk/nc_kquant_kernels.cu` | +166 / −0 | E-017 |
| `engine/src/nemochonk/nc_unit_test.cpp` | +466 / −0 | E-016 … E-019 (tests) |
| docs (`MANHATTAN_VERSION`, `docs/manhattan/RELEASES.md`, `docs/manhattan/IDEAS.md`, `README.md`) | this release | — |

### Measured (rig, 2026-12-25)

Engine CLI, same session, `--mtp-draft-vocab` on both sides. Baseline = v0.1.0 (build-017); candidate = v0.2.0 (build-018).

| Test | v0.1.0 | v0.2.0 candidate |
|---|---|---|
| Decode, MTP depth 2, temp 1.0 (n=4) | 81.52 tok/s | **92.39 tok/s** (+13.3 %) |
| Decode, drafter off | 72.84 tok/s | **76.06 tok/s** (+4.4 %) |
| Prefill, 703 tokens | 410 tok/s | **463 tok/s** |
| Prefill, 7,210 tokens | 1,448 tok/s | **1,574 tok/s** |
| Prefill, 28,302 tokens | 1,742 tok/s | **2,392 tok/s** (+37 %) |
| Prefill, 113,112 tokens | 2,375 tok/s | **2,798 tok/s** (+17.8 %) |
| TTFT, 703 tokens | 1.71 s | **1.52 s** |
| TTFT, 28,302 tokens | 16.2 s | **11.8 s** |

The v0.1.0 baseline had the luckier MTP acceptance (53 % vs 50 %).

#### Server gate (HTTP, bench/bench.py, temp 1.0 / top_p 0.95, 256 out, same session: v0.0.1 live on :8091, then the v0.2.0 candidate on :18091 with `--mtp-draft-vocab`) — PASS

TGS tok/s / PP tok/s / TTFT s:

| Prompt | v0.0.1 live | v0.2.0 |
|---|---|---|
| 703 tokens (n=3) | 98.9 / 423.8 / 1.659 s | **107.3** / **473.9** / **1.483 s** |
| 28,302 tokens (n=2) | 65.6 / 1,241.0 / 22.81 s | **83.2** / **2,114.0** / **13.39 s** |
| 113,112 tokens (n=1) | 52.6 / 1,085.3 / 104.2 s | **83.5** / **2,315.4** / **48.85 s** |

Change vs v0.0.1: 703 tokens TGS +8 % / PP +12 % / TTFT −11 %; 28,302 tokens TGS +27 % / PP +70 % / TTFT −41 %; 113,112 tokens TGS +59 % / PP ×2.13 / TTFT −53 %. TGS moves with MTP acceptance at temperature 1.0 (703: 74.8 % base vs 63.9 % candidate; 113k: 52.6 % vs 59.6 %), so the short-prompt TGS gain is understated and the 113k one overstated; the engine A/B above is the fair decode number.

| Gates | Result |
|---|---|
| Smoke | text pass · picture pass |
| 4-chat parking | 3 / 3 codes, restore 13.7–14.6 ms, evictions 0 |
| Engine log | 0 errors; 14,848 / 14,848 experts in VRAM |

### Tried and dropped

| Change | Measured result | Decision |
|---|---|---|
| Tiled experts only at ≥ 24 tokens per expert | 703 tokens: 411 → 292 tok/s | dropped |
| Multi-token direct-load Q8_0 GEMV without smem ring | P100 ±4 % | dropped |
| Skip of empty attention tiles | no change | kept (harmless) |
| Split sweep, 4 alternatives | none beats `5,11,17,23,32` | unchanged |

### Known limits

Greedy text can still flip at near-ties. The W2 column layout makes P100 prefill W2 tiles ~1 % slower. The engine
still runs one chat at a time (parallel 1).

---

---

## v0.1.0

*2026-12-25 · tag `manhattan-v0.1.0` · upstream base Strata v0.2.41 (`b931c306`) · released through `release/v0.1.0`*

**Model:** NemoChonk-Nano-95B-A7B (Mistral 5 Nano), CHiPS-Abliterated **UD-Q4_K_XL** GGUF + `mmproj-BF16.gguf`
(vision) + `mtp-…-Q8_0.gguf` (MTP drafter) + Mistral `tekken.json` tokenizer. Engine: `strata-nemochonk`
(the `nc` engine in `engine/src/nemochonk/`). Upstream base unchanged: Strata v0.2.41.

**Rig:** 4 × Tesla P100 (one 12 GB, three 16 GB) + 2 × Tesla V100-PCIE-16GB, CUDA 12.9, split `5,11,17,23,32`,
all 14,848 experts in VRAM.

### Enhancements

| ID | Change | Area | Files | Measured effect | Switch |
|---|---|---|---|---|---|
| E-013 | MTP draft head over a measured token list: 32,768 token ids built by `tools/manhattan/draft_vocab.py` from 4 M tokens of code + docs, covering 99.81 % | decode speed | `nc_engine.hpp`, `nc_engine.cu`, `nc_main.cpp`, `tools/manhattan/draft_vocab.py` | CLI decode (MTP depth 2, temp 1.0): 73.70 → 79.87 tok/s (+8.4 %, median n=4); PP unchanged (1,090.8 vs 1,090.3 tok/s) | `--mtp-draft-vocab PATH` |
| E-014 | Tiled fp32 grouped MXFP4 prefill expert kernel for P100 / V100: 64 tokens × 64 rows per block, weights decoded once into shared memory, 4 × 4 fma per thread, exact fp32 | prompt speed | `nc_kernels.cu`, `nc_kernels.cuh`, `nc_engine.cu`, `nc_unit_test.cpp` | CLI PP at 7,210 / 28,302 / 113,112 tokens: 1,092.9 / 1,243.2 / 1,138.2 → 1,441.3 / 1,490.7 / 1,573.1 tok/s (+31.9 / +19.9 / +38.2 %); micro-bench ×3.86 on P100, ×2.08 on V100; decode unchanged | on by default; `STRATA_NC_MXFP4_TILE=0` turns it off |
| E-015 | Tiled fp32 DSA indexer prefill scorer: 32 queries × 64 keys per block | prompt speed | `nc_kernels.cu`, `nc_kernels.cuh`, `nc_engine.cu`, `nc_unit_test.cpp` | 113k PP +14.2 % (3 / 3 alternating pairs), 28k +3.1 %; kernel ~5× faster | on by default; `STRATA_NC_DSA_TILE=0` turns it off |

### Ideas behind this release

From [IDEAS.md](IDEAS.md): I-006 (tiled MXFP4 prefill expert kernel, E-014), I-015 (draft-word list, E-013) and
part 1 of I-001 (tiled prefill scorer, E-015).

### Where each gain came from

| Gain | Idea | Source repository |
|---|---|---|
| Reading speed + first token | tiled expert kernel, tiled indexer scorer | Scream-P100 (Megla123, MIT) |
| Writing speed | draft-word list | upstream Strata (Niko1221, MIT), main engine |
| Agreed on the first fix, no merged gain yet | — | Strata-V100 (jmnargi, MIT) |

### Files touched (v0.0.1 → v0.1.0)

| File | Lines + / − | Enhancements |
|---|---|---|
| `engine/src/nemochonk/nc_kernels.cu` | +244 / −3 | E-014, E-015 |
| `engine/src/nemochonk/nc_unit_test.cpp` | +126 / −2 | E-014, E-015 |
| `docs/manhattan/IDEAS.md` | +81 / −4 | I-001, I-006, I-015, credits |
| `tools/manhattan/ab-nc.sh` | +79 / −0 | A/B runs (E-013 … E-015) |
| `tools/manhattan/draft_vocab.py` | +73 / −0 | E-013 |
| `engine/src/nemochonk/nc_engine.cu` | +61 / −4 | E-013, E-014 |
| `engine/src/nemochonk/nc_kernels.cuh` | +9 / −3 | E-014, E-015 |
| `tools/manhattan/rig.env` | +9 / −0 | A/B runs (E-013 … E-015) |
| `engine/src/nemochonk/nc_engine.hpp` | +3 / −0 | E-013 |
| `engine/src/nemochonk/nc_main.cpp` | +2 / −0 | E-013 |
| docs + figures (`README.md`, `docs/manhattan/RELEASES.md`, `tools/manhattan/figures/make_figures.py`, `docs/manhattan/figures/*.svg`, `MANHATTAN_VERSION`) | this release | — |

### Measured (rig, 2026-12-25)

HTTP front end, `bench/bench.py`, temperature 1.0 / top_p 0.95, 256 output tokens, same session: v0.0.1 live on
:8091 vs the v0.1.0 candidate on :18091 with `--mtp-draft-vocab`. TGS tok/s / PP tok/s / TTFT s:

| Prompt | v0.0.1 | v0.1.0 candidate |
|---|---|---|
| 703 tokens (n=3) | 98.9 / 424.0 / 1.658 s | **101.4** / **442.0** / **1.591 s** |
| 28,302 tokens (n=2) | 68.7 / 1,240.8 / 22.81 s | **69.3** / **1,430.2** / **19.82 s** |
| 113,112 tokens (n=1) | 50.9 / 1,031.1 / 109.7 s | 69.4 / **1,970.7** / **57.4 s** |

The 113k TGS jump is one run with a different MTP acceptance (0.49 vs 0.77); do not read it as a decode gain.

| Gates | Result |
|---|---|
| Smoke | text pass · picture pass |
| 4-chat parking | 3 / 3, restore 14 ms |
| Engine log | 0 errors |

### Known limits

Greedy text can differ at near-ties (`atomicAdd` order, as in v0.0.1). The tiles are exact fp32, but the summation
order differs, so long greedy text is not byte-identical to v0.0.1. Decode ideas from Scream-P100 (I-019, I-026)
measured too small and are parked.

---

## v0.0.1

*2026-12-24 · tag `v0.0.1` · upstream base Strata v0.2.41 (`b931c306`) · released through `release/v0.0.1` · earlier name of the same engine code: `manhattan-v0.2.41-r1`*

**Model:** NemoChonk-Nano-95B-A7B (Mistral 5 Nano), CHiPS-Abliterated **UD-Q4_K_XL** GGUF (2 shards, 53.4 GB) +
`mmproj-BF16.gguf` (vision) + `mtp-…-Q8_0.gguf` (MTP drafter) + Mistral `tekken.json` tokenizer. Engine: `strata-nemochonk`
(the `nc` engine in `engine/src/nemochonk/`).

**Rig:** 4 × Tesla P100 (one 12 GB, three 16 GB) + 2 × Tesla V100-PCIE-16GB, CUDA 12.9, split `5,11,17,23,32`,
all 14,848 experts in VRAM. Rig build `build-016` (built from commit `09684ef57`, the same engine and front-end code as
this tag), profile-019.

### Enhancements

| ID | Change | Area | Files | Measured effect | Switch |
|---|---|---|---|---|---|
| E-001 | Host-RAM conversation parking for nc `--serve` | memory / latency | `nc_engine.cu`, `nc_engine.hpp`, `nc_main.cpp` | back to a 2.4k-token chat: 0.28–0.36 s first token (2.9 s cold) | `--conversation-cache-mib/-slots/-min-tokens` |
| E-002 | `--split-blocks` for N GPUs | placement | `nc_engine.cu`, `nc_engine.hpp`, `nc_main.cpp` | lets the 40 blocks fit 12 + 16 GB cards with every expert in VRAM | flag |
| E-003 | P2P canary probe | correctness | `nc_engine.cu` | fixes garbage output on hosts where peer copies deliver zeros | automatic |
| E-004 | Pipelined N-GPU prefill | prompt speed | `nc_engine.cu`, `nc_engine.hpp`, `nc_main.cpp` | 28,302 tokens: 323 → 928 tok/s (chunk 4096) | `--prefill-pipe` |
| E-005 | Pipeline event-device + state-reset fixes | correctness | `nc_engine.cu` | fixes "invalid resource handle" and a hang on the 2nd prompt | — |
| E-006 | Pipe chunk plan (from the main engine) | prompt speed | `nc_engine.cu`, `nc_engine.hpp`, `nc_main.cpp` | 28,302 tokens: 928 → 1,223 tok/s; 113k: 1,049 | `STRATA_PF_PIPE_R` |
| E-007 | `--decode-fast` (device MoE dispatch, async hand-off, block graphs) | decode speed | `nc_engine.cu`, `nc_engine.hpp`, `nc_kernels.cu`, `nc_kernels.cuh`, `nc_main.cpp` | host waits per token 28 → 0; decode +2–4 % | `--decode-fast` |
| E-008 | Review fixes | safety | `nc_engine.cu`, `nc_kernels.cu` | no bad park, no stale state after a failed restore / prefill | — |
| E-009 | P100 decode kernels (exact fp32 Q8_0 GEMV, MXFP4 v2, split-K router) | decode speed | `nc_kernels.cu`, `nc_kquant_kernels.cu` | decode 65.0 → 71.4 tok/s (+9.9 %); more exact math | `STRATA_NC_P100_Q8`, `_MXFP4_V2`, `_F32_SPLIT` |
| E-010 | `--chunk-cap N` | option | `nc_main.cpp` | neutral (kept as an option) | flag |
| E-011 | GPU min_p candidates for MTP speculative sampling | decode speed | `nc_engine.cu`, `nc_kernels.cu`, `nc_kernels.cuh`, `nc_sampling.hpp` | MTP depth 2 at temp 1.0: 69.6 → 74.2 tok/s (+6.6 %) | `STRATA_NC_SPEC_GPU`, `_SPEC_CHECK` |
| E-012 | Thinking restored only into its own conversation | correctness | `terminal/serve/server.py`, `terminal/serve/test_restore_reasoning.py` | fixes chat B receiving chat D's thinking | — |

### Ideas behind this release

From [IDEAS.md](IDEAS.md): pipelined prefill (I-101), the main engine's chunk plan (I-102), removing host syncs from
decode (I-103), P100 kernels without `dp4a` (I-104), GPU-side sampling (I-105). Tried and rejected during v0.0.1:
I-008 … I-014.

### Files touched (v0.2.41 → v0.0.1)

| File | Lines + / − | Enhancements |
|---|---|---|
| `engine/src/nemochonk/nc_engine.cu` | +1,166 / −67 | E-001 … E-008, E-011 |
| `engine/src/nemochonk/nc_kquant_kernels.cu` | +380 / −0 | E-009 |
| `engine/src/nemochonk/nc_kernels.cu` | +335 / −8 | E-007, E-008, E-009, E-011 |
| `engine/src/nemochonk/nc_main.cpp` | +73 / −12 | E-001, E-002, E-004, E-006, E-007, E-010 |
| `engine/src/nemochonk/nc_sampling.hpp` | +52 / −31 | E-011 |
| `engine/src/nemochonk/nc_kernels.cuh` | +28 / −0 | E-007, E-011 |
| `engine/src/nemochonk/nc_engine.hpp` | +19 / −0 | E-001, E-002, E-004, E-006, E-007 |
| `terminal/serve/server.py` | +38 / −7 | E-012 |
| `terminal/serve/test_restore_reasoning.py` | +40 / −0 | E-012 |
| docs + tools (`MANHATTAN.md`, `README.md`, `README.upstream.md`, `docs/manhattan/*`, `tools/manhattan/*`, `tools/gitflow/*`, `.github/workflows/manhattan-gitflow.yml`, `MANHATTAN_VERSION`) | new | — |

### Measured (rig, 2026-12-24)

| Test | Result |
|---|---|
| HTTP front end, 703-token prompt: decode / prompt read / first token | 99.5 tok/s / 425 tok/s / 1.66 s |
| HTTP front end, 28,302 tokens: decode / prompt read / first token | 64.4 / 1,241 / 22.8 s |
| HTTP front end, 113,112 tokens: decode / prompt read / first token | 53.5 / 988 / 114 s |
| Same code built from GitHub vs the pre-fork build (same session) | prompt read 1,091 / 1,243 vs 1,092 / 1,243 tok/s; decode within noise |
| Gates | `nc_unit_test` PASS (P100 + V100) · Paris check · same greedy text · spec-check 448 / 448 identical · front-end tests 6 / 6 · 4-chat parking 3 / 3 |

### Known limits

Prompts above ~64k tokens read slower than the rig's previous engine (I-001). Greedy text can flip at near-ties between
runs (upstream `atomicAdd` order).

---

## How to add a release

1. `git checkout -b release/vX.Y.Z develop` (or `hotfix/vX.Y.Z master`).
2. Set `MANHATTAN_VERSION` to `X.Y.Z`; add the table row and a `## vX.Y.Z` section (model, upstream base, enhancements
   with IDs, ideas, files touched with `git diff --numstat`, measured results, known limits); move finished ideas in
   [IDEAS.md](IDEAS.md) to *done*; re-run `tools/manhattan/figures/make_figures.py` if the numbers changed.
3. Pull request into `master`; after the merge tag the merge commit `manhattan-vX.Y.Z` (the plain `vX.Y.Z` names belong to upstream tags in this fork) and publish a GitHub release; pull request
   the same branch into `develop`.
