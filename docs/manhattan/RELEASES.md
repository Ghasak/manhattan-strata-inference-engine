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
| [v0.0.1](#v001) | 2026-12-24 | Strata v0.2.41 (`b931c306`) | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) | First release: 6-card P100 + V100 support for the nc engine | E-001 … E-012 | build-016 / profile-019 | **live** |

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
3. Pull request into `master`; after the merge tag the merge commit `vX.Y.Z` and publish a GitHub release; pull request
   the same branch into `develop`.
