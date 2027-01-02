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
| Models | Live (v0.5.0): Qwen3.8-Flash-Next **UD-IQ4_XS** on the main `strata` engine, 262,144 context, one writer with 20 parked chats. Rollback (v0.2.4): NemoChonk-Nano-95B-A7B (Mistral 5 Nano) CHiPS-Abliterated **UD-Q4_K_XL** GGUF (2 shards, 53.4 GB) + `mmproj-BF16.gguf` (vision) + `mtp-…-Q8_0.gguf` (drafter) + `tekken.json` / `params.json` (tokenizer) on `strata-nemochonk` |

Every expert stays in VRAM on this layout (14,848 / 14,848, no host-RAM experts).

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

Live (v0.5.0) is Qwen3.8-Flash-Next on the main `strata` engine (262,144 context, one writer with 20 parked chats); the flags
below are the `strata-nemochonk` (Mistral 5 Nano) run.

```
strata-nemochonk --serve --model <models>/…-UD-Q4_K_XL-00001-of-00002.gguf --gpu-ids 0,1,2,3,4,5
  --ctx 262144 --kv bf16 --vram-reserve-gb 0.375
  --mtp 1 --mtp-gguf <models>/mtp-…-Q8_0.gguf --mtp-depth 2 --mtp-adaptive 1 --mtp-sample 1
  --mmproj <models>/mmproj-BF16.gguf
  --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
  --cuda-graph 1 --split-blocks 5,11,17,23,32 --prefill-pipe 1 --decode-fast 1
```

The front end is upstream's: `python -m serve.server --engine strata --config <config.json> --port <port>` from
`terminal/`, with `"arch": "nemochonk"`, `"exe"` = the built binary, `"args"` = the list above, `"gpu"` = the card order
and `"gpu_order": "as_given"`. Sampling on the rig: temperature 1.0, top_p 0.95, min_p 0.005.

### Flags and switches added by this fork

| Flag / env | Default | Meaning |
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

## 4. Measured results on the rig (2026-12-24)

The current v0.3.0 Flash-Next numbers are in [RELEASES.md](RELEASES.md) and the top-level [README](../../README.md); the results
below are the v0.0.1 Mistral 5 Nano runs.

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
- A one-word chat check ("capital of France" → "Paris") and the same greedy text with the new kernels on and off.
- New kernels: micro-benchmarked against an fp64 host reference before integration (max relative error 1e-7, the old
  int8 path 5e-3); each has an env kill switch that reproduces the previous build's speed.
- `STRATA_NC_SPEC_CHECK=1`: 448 / 448 sampling distributions bit-identical to the host path.
- `python -m unittest serve.test_restore_reasoning` (6 tests; the new one fails on the old code).

## 6. Known limits

- Prompts above ~64k tokens are slower than on the previous engine (the DSA indexer scans every earlier key per token).
- Greedy output can differ between runs at near-ties: the grouped MXFP4 kernels sum experts with `atomicAdd`
  (upstream behaviour). Compare a change against repeats of the same build, not a single run.
- Speculative drafting pays off only with patch "GPU min_p candidates"; with it, depth 1 and 2 tie and depth 3 swings.
