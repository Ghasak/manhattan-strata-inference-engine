# Manhattan Strata — technical notes

Fork statement and license: [`MANHATTAN.md`](../../MANHATTAN.md). How changes and upstream releases are taken in:
[`MAINTAINING.md`](MAINTAINING.md), working method [`ENGINE_METHOD.md`](ENGINE_METHOD.md). Design notes of the two largest patches: [`design/`](design/).

## 1. The rig this fork is tuned for

| Item | Value |
|---|---|
| Compute cards | 4 × Tesla P100-PCIE (one 12 GB, three 16 GB, sm_60) + 2 × Tesla V100-PCIE-16GB (sm_70) |
| Host link | PCIe through a Linux container; GPU peer-to-peer reports success but copies zeros, so every GPU hand-off goes through pinned host memory |
| Toolchain | CUDA 12.9, CMake + Ninja, `CMAKE_CUDA_ARCHITECTURES=60-real;70-real`, `STRATA_EXPERIMENTAL_SM60=ON` |
| Card order | `CUDA_DEVICE_ORDER=PCI_BUS_ID`; the four P100s first, the two V100s last (the last card carries the output head and the MTP drafter) |
| Models | Live (v0.5.0): Qwen3.8-Flash-Next **UD-IQ4_XS** on the main `strata` engine, 262,144 context, one writer with 20 parked chats. Second model (one switch away): NemoChonk-Nano-95B-A7B (Mistral 5 Nano) CHiPS-Abliterated **UD-Q4_K_XL** GGUF (2 shards, 53.4 GB) + `mmproj-BF16.gguf` (vision) + `mtp-…-Q8_0.gguf` (drafter) + `tekken.json` / `params.json` (tokenizer) on `strata-nemochonk`, 1,048,576 context on the v0.4.0 build (not run with the v0.5.0 front end yet) |

On this layout Mistral keeps all 14,848 of its experts in VRAM (no host-RAM experts); Flash-Next keeps 24,568 of its 24,576
experts on the cards (48 blocks × 512).

## 2. Build

```sh
tools/manhattan/build-all.sh <out-dir>       # both engines: bin/strata + bin/strata-nemochonk; all CPU cores, nvcc --threads 2
tools/manhattan/build-nc.sh <out-dir>        # the Mistral (nc) engine only; needs a clean checkout; writes <out-dir>/bin + BUILD_INFO.md
```

`build-all.sh` builds both engines into one directory on all CPU cores (`nvcc --threads 2`): `bin/strata` for Qwen3.8-Flash-Next
(main engine, global `--use_fast_math` + `-march=native` as build-007) and `bin/strata-nemochonk` + `nc_unit_test` for Mistral.
`build-nc.sh` runs CMake on `engine/src/nemochonk` with `60-real;70-real` and `-DSTRATA_EXPERIMENTAL_SM60=ON`, builds
`strata-nemochonk` and `nc_unit_test`, and records the git commit, `git describe`, compiler and SHA-256 of both binaries.
Both refuse a checkout with uncommitted changes (`ALLOW_DIRTY=1` overrides for experiments only) and an existing out dir.
On the rig, `tools/manhattan/rig/dm-model flashnext | mistral | status` switches the served model (one symlink + restart, back
to the old profile if the new one does not come up).

## 3. Run (engine flags used on the rig)

Live (v0.5.0) is Qwen3.8-Flash-Next on the main `strata` engine (262,144 context, one writer with 20 parked chats); Mistral
5 Nano on `strata-nemochonk` is the second model, one switch away. Both are run by the same upstream front end:
`python -m serve.server --engine strata --config <config.json> --port <port>` from `terminal/`, with `"exe"` = the built
binary and `"args"` = the list below (the front end adds `--serve`).

Main engine, Flash-Next (the live profile; paths shown as `<strata>/…` and `<models>/…`):

```
strata --serve
  --pack <strata>/packs/sc117abl-ud-iq4_xs-v31
  --native <models>/…/Qwen3.8-Flash-Next-abliterated-UD-IQ4_XS-00001-of-00004.gguf
  --resident-budget-gib 34 --expert-profile <strata>/data/expert-profile.bin --expert-cache auto
  --prefill 3072 --prefill-pipe 1200 --spec 3 --spec-min-p 0
  --mtp-hnorm stream --mtp <strata>/mtp/rt --mtp-q4 all
  --kv int8 --max-context 262144 --memory-limit-mib 153600 --vision --vram-reserve-mib 700
  --kv-resident 32768 --pipeline-windows 2
  --conversation-cache-mib 102400 --conversation-cache-slots 20
  --conversation-cache-min-free-mib 1024 --conversation-cache-min-tokens 1024
  --ple-row-cache 8388608 --ple-inflight 512
```

The profile sets `"gpu": [0, 1, 3, 4, 2, 5]` and `"layer_split": "7,14,21,28,38"`, adds these env switches to the earlier
main-engine defaults: `STRATA_HGEMM_SM60=3`, `STRATA_SELECT_SIMT=1`, `STRATA_TOPK_ACTIVE_ANY=1`, `STRATA_TOPK_STREAM=0`,
`STRATA_I8_HALF2=1`, `STRATA_SPEC_COST=0`, `STRATA_MTP_STOP_ISO=<table file>`, `STRATA_PIPELINE_PENALTY=1`, and sets
`"think_eos_ban": false` (upstream v0.2.49 has it on by default).

NemoChonk / Mistral 5 Nano (`strata-nemochonk`, 1,048,576 context, split `6,12,18,25,33`):

```
strata-nemochonk --serve --model <models>/…-UD-Q4_K_XL-00001-of-00002.gguf --gpu-ids 0,1,2,3,4,5
  --ctx 1048576 --kv bf16 --vram-reserve-gb 0.375
  --mtp 1 --mtp-gguf <models>/mtp-…-Q8_0.gguf --mtp-depth 2 --mtp-adaptive 1 --mtp-sample 1
  --mtp-draft-vocab <models>/…/draft-vocab-32k.ids
  --mmproj <models>/mmproj-BF16.gguf
  --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
  --cuda-graph 1 --split-blocks 6,12,18,25,33 --prefill-pipe 1 --decode-fast 1
```

with `"arch": "nemochonk"`, `"gpu"` = the card order and `"gpu_order": "as_given"`. Sampling: temperature 1.0, top_p 0.95,
min_p 0.005 (main engine: top_k 20, min_p 0).

### Flags, switches and config keys

| Flag / env / config key | Default | Meaning |
|---|---|---|
| `--conversation-cache-mib N` / `--conversation-cache-slots N` / `--conversation-cache-min-tokens N` | 0 (off) / 12 / 1024 | park inactive chats in pinned host RAM and restore them on the next matching prompt |
| `--split-blocks CSV` | auto | N−1 cut points for N GPUs (40 blocks) |
| `--prefill-pipe 0\|1` | auto (1 on > 1 GPU) | pipelined prefill across the GPU stages |
| `STRATA_PF_PIPE_R` | 62 | chunk-plan cost ratio (0 = keep the buffer chunk) |
| `--decode-fast 0\|1` | auto | device-built MoE dispatch + async hand-off for decode / verify (needs every expert in VRAM) |
| `--chunk-cap N` | — | prefill scratch ceiling that keeps the pipe chunk plan |
| `STRATA_NC_P100_Q8=0` | on | P100 Q8_0 decode GEMV off (back to the int8 DP4A path) |
| `STRATA_NC_MXFP4_V2=0` | on | MXFP4 batched v2 kernels off |
| `STRATA_NC_F32_SPLIT=0` | on | split-K F32 router GEMV off (V100) |
| `STRATA_NC_SPEC_GPU=0` | on | GPU min_p candidates for MTP sampling off (full logit rows to the host) |
| `STRATA_NC_SPEC_CHECK=1` | off | build every sampling distribution both ways and log any difference |
| `STRATA_I8_P100=0` | on (P100 cards) | main engine: P100 FP32 tile form of the int8 prompt-expert kernels (tile code 6); `=0` goes back to the old path |
| `STRATA_I8_HALF2=1` | off | main engine: P100 FP16 (HFMA2) tile form (tile code 7; FP16 rounding); on in the live profile |
| `STRATA_Q50_SPLIT=0` | on | Q5_0 down experts on the 8-lane decode kernels; `=0` keeps the per-entry kernels |
| `STRATA_Q6_P100=0` | on (P100 cards) | P100 Q6_K decode GEMV (16-byte ring loads, FP32); `=0` turns it off |
| `STRATA_MTP_STOP_ISO=<file>` | off | learned stop rule for the MTP draft chain (tables file, used with `--spec 3`) |
| `STRATA_PIPELINE_PENALTY=1` | off | presence / repetition penalties inside the overlapped two-window loop (requests without thinking) |
| `STRATA_SPEC_COUPLED_PIPE=1` | off | coupled drafts inside `--pipeline-windows 2` (needs `STRATA_SPEC_COUPLED=1`); off by default, measured no gain (I-051) |
| `STRATA_PIPELINE_DEPTH=3` | 2 | a third decode window in flight (four or more cards, `--pipeline-windows 2`); off by default, measured no gain (I-053) |
| `think_eos_ban` (config key) | true | upstream v0.2.49: an end token sampled inside the thinking is banned for one step and the model writes one more token; `"think_eos_ban": false` turns it off |
| `tool_markup_retry` (config key) | true | upstream v0.2.49: a reply that ends in tool-call markup that is no call (an undeclared name, a cut call, an unreadable block) is written again once; `"tool_markup_retry": false` (or `STRATA_TOOL_MARKUP_RETRY=0`) turns it off |

## 4. Measured results on the rig

### 2027-01-02 — v0.5.0, the build before → after (Flash-Next, live server)

Before = build-026 (v0.4.0 code + E-032 + E-033); after = v0.5.0 (build-027). Same prompts and seeds, 256 tokens out, one
pass each:

| Rows | Prompt tok/s | First token s | Writing tok/s |
|---|---|---|---|
| short ~680 tokens, no thinking (4) | 400 → 399 | 1.72 → 1.73 | 77.1 → 78.5 |
| short ~680 tokens, thinking (4) | 426 → 430 | 1.61 → 1.60 | 76.2 → 75.7 |
| 27,997 tokens (2) | 2,056 → 2,081 | 13.67 → 13.51 | 72.8 → 84.2 |
| 97,885 tokens (1) | 2,494 → 2,583 | 39.37 → 38.02 | 74.4 → 70.2 |
| temperature 0 (6) | 356 → 369 | 1.91 → 1.85 | 84.8 → 82.9 |
| all 17 pooled | 1,727 → 1,771 | 4.92 → 4.80 | 78.6 → 79.3 |

The speed is the same within noise; no gain is claimed. Writing speed
follows draft luck (one pass each), and the P100s were 8–17 °C cooler in the after run, which helps reading. A parked chat
answers again in 0.557 s (0.567 s before). Older numbers (v0.3.0, v0.2.x, v0.0.1): [RELEASES.md](RELEASES.md).

### 2026-12-24 — v0.0.1, Mistral 5 Nano

Same-session A/B on the CLI (256 generated tokens; decode numbers are tokens per second):

| Change | Before | After |
|---|---|---|
| Pipelined prefill + chunk plan, 28,302-token prompt | 323 tok/s (serial) | 1,223 tok/s |
| P100 decode kernels, MTP off | 65.0 | 71.4 (+9.9 %) |
| P100 decode kernels, MTP depth 2, temp 1.0 | 64.8 | 70.2 (+8.4 %) |
| GPU MTP-sampling candidates, MTP depth 2, temp 1.0 | 69.6 | 74.2 (+6.6 %) |

Through the HTTP front end (temperature 1.0, top_p 0.95, 256 out, no cache), next to the rig's previous engine
(Strata v0.2.23 with Qwen3.8-Flash-Next UD-IQ4_XS on the same six cards):

| Prompt | This fork: TGS / PP / time to first token | Previous engine |
|---|---|---|
| 703 tokens | **99.5** / 425 / **1.66 s** | 72.6 / 365 / 2.08 s |
| 28,302 tokens | 64.4 / 1,241 / 22.8 s | 59.5 / 1,245 / 22.9 s |
| 113,112 tokens | 53.5 / 988 / 114 s | 64.8 / 1,605 / 71 s |

Conversation parking: 4 chats of ~2.4k tokens, then back to 3 of them — all 3 restored from host RAM in 14–81 ms,
first token 0.28–0.36 s (2.9 s cold), each with its own content.

Prompt speed moves by ~10 % with card temperature (boost clocks drop as the cards warm).

## 5. Gates every change passed

- `nc_unit_test` on one P100 and one V100: `ALL UNIT TESTS: PASS`.
- `native_i8_parity` (the main engine's int8 prompt-expert tiles) on one P100 and one V100: `native_i8_parity: all ok` (2027-01-02).
- A one-word chat check ("capital of France" → "Paris") and the same greedy text with the new kernels on and off.
- New kernels: micro-benchmarked against an fp64 host reference before integration (max relative error 1e-7, the old
  int8 path 5e-3); each has an env kill switch that reproduces the previous build's speed.
- `STRATA_NC_SPEC_CHECK=1`: 448 / 448 sampling distributions bit-identical to the host path.
- Front end (`terminal/`), 2027-01-02: `serve.test_server`, `serve.test_restore_reasoning`, `serve.test_reasoning_isolation`
  and every `serve.test_nemochonk*` module — 801 tests, 0 failures, 17 skipped.

## 6. Known limits

- Long prompts are no longer a limit: the v0.2.0 server gate read 113,112 tokens at 2,315 tok/s against 1,085 tok/s for
  v0.0.1, and v0.5.0 read 97,885 tokens at 2,583 tok/s (one pass).
- Greedy output can differ between runs at near-ties: the grouped MXFP4 kernels sum experts with `atomicAdd`
  (upstream behaviour). Compare a change against repeats of the same build, not a single run. At temperature 0 neither
  build repeats its own text, so equal greedy text is not proven; in one of three prompts both v0.5.0 runs left both
  older runs at the same character. That may be chance or a last-digit difference; not investigated.
- Speculative drafting pays off only with patch "GPU min_p candidates"; with it, depth 1 and 2 tie and depth 3 swings.
- `native_grouped_parity` fails 48 cases on a P100, all IQ3_S / IQ4_XS (the same on v0.2.4); Flash-Next does not use that pair.
- Writing speed at temperature 1.0 moves with draft acceptance; no whole-model writing gain is proven for the v0.3.0 kernels.
- NemoChonk (Mistral 5 Nano) was not run with v0.5.0: one math step is written in a new order, so its last bits may differ.
