# Manhattan Strata — a fork of Strata for NVIDIA Pascal (P100) + Volta (V100)

This repository is a **fork of [Strata](https://github.com/Niko1221/Strata)** by Niko1221 and the Strata contributors.
It keeps Strata's code and history and adds work for the main `strata` engine (**Qwen3.8-Flash-Next**, live since v0.3.0) and
for the **NemoChonk / Mistral 5 Nano** engine (`strata-nemochonk`, the `nc` engine in `engine/src/nemochonk/`, the second model,
one command away), so both run well on a **mixed 4 × Tesla P100 (sm_60) + 2 × Tesla V100 (sm_70)** rig — cards the upstream
release does not target.

It is not an official Strata release and it is not affiliated with or endorsed by the Strata authors. Upstream Strata
is the place for everything that is not specific to this hardware.

## License

Strata is released under the **MIT License** (see [`LICENSE`](LICENSE), "Copyright (c) 2026 Niko1221 and Strata
contributors"). That license, its copyright notice and every third-party notice (`notices/`,
`engine/src/nemochonk/NOTICE.md`, the other `NOTICE` / licence files in the tree) are kept unchanged and apply to this
fork. The changes added in this fork are:

    Copyright (c) 2026 Ghasak
    Released under the same MIT License as Strata (the text in LICENSE).

## What is different from upstream

The first release, **`v0.0.1`**, on branch **`master`** (the default branch) = upstream tag **`v0.2.41`** (`b931c306`) + one commit per change (latest release: **`v0.5.0`**, 2027-01-02):

| Commit subject | Area |
|---|---|
| nc serve: host-RAM conversation parking | `nc_engine.cu`, `nc_main.cpp` |
| nc: `--split-blocks` CSV for N-GPU block placement | placement |
| nc: prove each P2P link with a canary copy before using it | multi-GPU on hosts where P2P silently copies zeros |
| nc: pipelined N-GPU prefill (`--prefill-pipe`) + event-device / state-reset fixes + chunk plan | prompt speed |
| nc: `--decode-fast` (device-built MoE dispatch, async hand-off, whole-block CUDA graphs) | decode speed |
| nc: review fixes (park copy errors, failed restore / prefill state, empty verify groups) | safety |
| nc: P100 (sm_60) decode kernels (exact fp32 Q8_0 GEMV, MXFP4 batched v2, split-K router) | decode speed |
| nc: `--chunk-cap N` | option |
| nc: MTP speculative sampling builds min_p candidates on the GPU | decode speed at temperature > 0 |
| serve: restore a remembered thinking only into its own conversation | correctness (a cross-chat mix-up) |

`git log v0.2.41..v0.0.1` lists them with full descriptions. Upstream `main` is mirrored as `upstream-main` in this fork.
The last row (the serve patch, E-012) was replaced in v0.5.0 by upstream's own fix for the same fault: thinking text comes
back only into its exact conversation (upstream #11459, E-031).

Releases (each one built and gated on the rig) are tracked in [`docs/manhattan/RELEASES.md`](docs/manhattan/RELEASES.md):
**`v0.5.0`** is live since 2027-01-02 15:41 JST — Qwen3.8-Flash-Next on 4 × P100 + 2 × V100, 262,144 context, upstream base
**Strata v0.2.49**. **`v0.4.0`** (upstream Strata v0.2.44) and **`v0.3.0`** (the first release on the main `strata` engine) came
before it on 2026-12-28. Mistral 5 Nano (NemoChonk-Nano-95B-A7B on `strata-nemochonk`) is the second model, one command away.
The first release **`v0.0.1`** = Strata v0.2.41 + 12 change commits (11 nc engine, 1 serve front end), first tagged
`manhattan-v0.2.41-r1`. Branching follows git-flow: [`docs/manhattan/BRANCHING.md`](docs/manhattan/BRANCHING.md).

## What this fork still adds today on top of Strata v0.2.49

| What | Where | Enhancements |
|---|---|---|
| The `nc` engine for Mistral 5 Nano on 4 × P100 + 2 × V100: 6-card support, P100 / V100 kernels, pipelined prefill, conversation parking in host RAM, copy (lookup) drafts, fast image encoding | `engine/src/nemochonk/` | E-001 … E-011, E-013 … E-023 |
| P100 prompt-expert tiles for the main engine: FP32 tile (on) and FP16 HFMA2 tile (opt-in) | `i8p_pascal.cuh`, `i8p_half2.cuh`, `iq_kernels.cu` | E-024, E-025 |
| Q5_0 down experts on the 8-lane decode kernels; P100 Q6_K decode GEMV | `iq_kernels.cu`, `q6k_p100.cuh`, `native_mmvq.cu` | E-026, E-027 |
| Learned stop rule for the MTP draft chain, used with `--spec 3` | `spec/stop_iso.hpp`, `window_rule.hpp`, `generate.cpp`; `tools/manhattan/stop_iso_fit.py` | E-032 |
| Presence / repetition penalties inside the overlapped two-window decode loop | `generate.cpp` | E-033 |
| Tools: one build for both engines (`build-all.sh`) and the `dm-model` model switch; the upstream sync tool and log; rig scripts; the idea and release trackers; the git-flow guard | `tools/manhattan/`, `tools/gitflow/`, `docs/manhattan/` | E-028, E-030 |

Details, flags, the build recipe, measured numbers and how to take in new upstream releases:
**[`docs/manhattan/README.md`](docs/manhattan/README.md)**, **[`docs/manhattan/MAINTAINING.md`](docs/manhattan/MAINTAINING.md)** and the ideas tracker **[`docs/manhattan/IDEAS.md`](docs/manhattan/IDEAS.md)**.
