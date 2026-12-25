# Manhattan Strata

**A fork of [Strata](https://github.com/Niko1221/Strata) that runs the NemoChonk / Mistral 5 Nano engine on NVIDIA
Tesla P100 (sm_60) + V100 (sm_70) cards.** Tuned and measured on one rig with 4 × P100 + 2 × V100.

[![release](https://img.shields.io/github/v/release/Ghasak/manhattan-strata-inference-engine?label=release&color=257de0)](https://github.com/Ghasak/manhattan-strata-inference-engine/releases)
[![license](https://img.shields.io/badge/license-MIT-257de0)](LICENSE)
[![fork of](https://img.shields.io/badge/fork%20of-Niko1221%2FStrata-666666)](https://github.com/Niko1221/Strata)
[![branching](https://img.shields.io/badge/branching-git--flow-666666)](docs/manhattan/BRANCHING.md)

| | |
|---|---|
| **Current release** | [v0.2.0](docs/manhattan/RELEASES.md#v020) — 2026-12-25 |
| **Upstream base** | Strata v0.2.41 (`b931c306`) |
| **Model** | NemoChonk-Nano-95B-A7B (Mistral 5 Nano), UD-Q4_K_XL GGUF + vision (`mmproj`) + MTP drafter |
| **Cards** | 4 × Tesla P100 (12 / 16 GB) + 2 × Tesla V100-16GB, all 14,848 experts in VRAM |
| **Headline** | 113k-token prompt read at **2,315 tok/s** (×2.13 vs v0.0.1), first token **48.9 s** (was 104 s); 28k: **2,114 tok/s**, decode **83 tok/s** (HTTP front end, temp 1.0) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig1-system-dark.svg">
  <img src="docs/manhattan/figures/fig1-system-light.svg" alt="Figure 1: request path from clients through the serve front end and the strata-nemochonk engine to six GPUs, with host-RAM conversation parking" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig2-gpus-dark.svg">
  <img src="docs/manhattan/figures/fig2-gpus-light.svg" alt="Figure 2: the 40 blocks over four P100 and two V100 cards, with a pinned host bridge between stages" width="100%">
</picture>

## Release tracker

| Version | Date | Upstream base | Model | Headline | Enhancements | Status |
|---|---|---|---|---|---|---|
| [v0.2.0](docs/manhattan/RELEASES.md#v020) | 2026-12-25 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | Faster decode (expert + dense relu² zero skip) and long prompts (sampled top-k, tiled attention, re-fitted pipe plan) | E-016 … E-020 | live |
| [v0.1.0](docs/manhattan/RELEASES.md#v010) | 2026-12-25 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | Faster prompts (tiled expert + indexer kernels) and decode (draft-word list) | E-013 … E-015 | candidate |
| [v0.0.1](docs/manhattan/RELEASES.md#v001) | 2026-12-24 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | First release: 6-card P100 + V100 support | E-001 … E-012 | live |

Every release lists its model, enhancements, ideas, files touched and measurements in
**[docs/manhattan/RELEASES.md](docs/manhattan/RELEASES.md)**.

## What v0.1.0 and v0.2.0 add to Strata

| ID | Enhancement | Measured effect |
|---|---|---|
| E-013 | MTP draft head over a measured token list (`--mtp-draft-vocab`) | +8.4 % decode at temperature 1.0 (MTP depth 2) |
| E-014 | Tiled fp32 MXFP4 prefill expert kernel (P100 / V100) | prompt read +19.9 … +38.2 % at 28k–113k tokens |
| E-015 | Tiled fp32 DSA indexer prefill scorer | 113k prompt read +14.2 % |
| E-001 | Host-RAM conversation parking for the nc engine | back to a parked chat in 0.3 s instead of 2.9 s |
| E-002 · E-003 | `--split-blocks` for N GPUs · P2P canary probe | runs on mixed 12 / 16 GB cards; no garbage on hosts with broken P2P |
| E-004 · E-005 · E-006 | Pipelined prefill + fixes + chunk plan | 28k-token prompt: 323 → 1,223 tok/s |
| E-007 | `--decode-fast` (device MoE dispatch, async hand-off, CUDA graphs) | 0 host waits per token |
| E-008 | Review fixes | safe failure paths |
| E-009 | P100 decode kernels (exact fp32 instead of emulated `dp4a`) | +9.9 % decode |
| E-010 | `--chunk-cap` | option |
| E-011 | GPU sampling candidates for MTP | +6.6 % decode at temperature 1.0 |
| E-012 | Thinking restored only into its own conversation | fixes a cross-chat mix-up |

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig4-speed-dark.svg">
  <img src="docs/manhattan/figures/fig4-speed-light.svg" alt="Figure 4: decode and prompt-read speed of v0.2.0 vs the rig's previous engine at 703, 28,302 and 113,112 tokens" width="100%">
</picture>

| Prompt | v0.2.0 decode / prompt read / first token | v0.0.1 |
|---|---|---|
| 703 tokens (n=3) | **107.3** / **473.9** / **1.483 s** | 98.9 / 423.8 / 1.659 s |
| 28,302 tokens (n=2) | **83.2** / **2,114.0** / **13.39 s** | 65.6 / 1,241.0 / 22.81 s |
| 113,112 tokens (n=1) | **83.5** / **2,315.4** / **48.85 s** | 52.6 / 1,085.3 / 104.2 s |

Same session, HTTP front end, temperature 1.0 / top_p 0.95, 256 output tokens. Decode speed moves with the MTP acceptance
at temperature 1.0 (one run per long size); the fair decode number is the engine A/B in RELEASES.md (MTP depth 2:
+13 % vs v0.1.0, +20.8 % for E-016 alone).

## Ideas tracker (open)

| ID | Idea | Expected gain |
|---|---|---|
| I-002 | V100 tensor-core kernels for the MTP verify experts | +5–10 % decode with MTP |
| I-004 | CUDA graphs for the 8 DSA blocks | +1–3 % decode |
| I-005 | Better prefill stage balance | +5–15 % prompt read |
| I-007 | Take in upstream Strata releases after v0.2.41 | fixes, new models |
| I-016 … I-037 | Ideas from Scream-P100 and Strata-V100 ([IDEAS.md](docs/manhattan/IDEAS.md)) | prompt + decode speed |

Done and rejected ideas, with their measurements: **[docs/manhattan/IDEAS.md](docs/manhattan/IDEAS.md)**.

## Build and run

```sh
git clone https://github.com/Ghasak/manhattan-strata-inference-engine.git && cd manhattan-strata-inference-engine
git checkout manhattan-v0.2.0
tools/manhattan/build-nc.sh /opt/builds/manhattan-v0.2.0     # CUDA 12.9, sm_60 + sm_70; writes bin/ + BUILD_INFO.md
```

Run flags, the front-end config and every new flag or kill switch: **[docs/manhattan/README.md](docs/manhattan/README.md)**.

## How we work

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig3-gitflow-dark.svg">
  <img src="docs/manhattan/figures/fig3-gitflow-light.svg" alt="Figure 3: git-flow branching of this fork: master, hotfix, release, develop, feature and upstream-main" width="100%">
</picture>

git-flow ([A successful Git branching model](https://nvie.com/posts/a-successful-git-branching-model/)), enforced on
GitHub: `master` holds tagged releases only, `develop` the next release, work happens in `feature/<name>`, releases in
`release/vX.Y.Z`, urgent fixes in `hotfix/vX.Y.Z`; every merge into `master` or `develop` is a pull request that must pass
the `gitflow-guard` check. Changes are made on a workstation, pushed here, and the rig builds and runs tagged releases from
GitHub. Rules: **[docs/manhattan/BRANCHING.md](docs/manhattan/BRANCHING.md)**.

## Documentation

| File | What it holds |
|---|---|
| [MANHATTAN.md](MANHATTAN.md) | the fork statement, license and the list of changes vs upstream |
| [docs/manhattan/RELEASES.md](docs/manhattan/RELEASES.md) | release tracker: model, enhancements, ideas, files touched, measurements per version |
| [docs/manhattan/IDEAS.md](docs/manhattan/IDEAS.md) | ideas tracker: open, done, rejected (with measurements) |
| [docs/manhattan/BRANCHING.md](docs/manhattan/BRANCHING.md) | git-flow rules and how they are enforced |
| [docs/manhattan/ENGINE_METHOD.md](docs/manhattan/ENGINE_METHOD.md) | the engine working method: who writes code, tests, measuring rules, rig safety, release and ship steps, new-model checklist |
| [docs/manhattan/MAINTAINING.md](docs/manhattan/MAINTAINING.md) | workflow, taking in upstream releases, gates before a build goes live |
| [docs/manhattan/README.md](docs/manhattan/README.md) | rig, build, run flags, new flags and kill switches, results, limits |
| [docs/manhattan/design/](docs/manhattan/design/) | design notes of the pipelined prefill and the fast decode |
| [tools/manhattan/](tools/manhattan/) | `build-nc.sh` (build), `figures/make_figures.py` (these figures) |
| [tools/gitflow/](tools/gitflow/) | the git-flow check, its self-test and the local hook |
| [README.upstream.md](README.upstream.md) | upstream Strata's own README (all other models, platforms and features) |

## License

MIT, as upstream: [LICENSE](LICENSE) ("Copyright (c) 2026 Niko1221 and Strata contributors") and all third-party notices
(`notices/`, `engine/src/nemochonk/NOTICE.md`) apply unchanged. Changes made in this fork: Copyright (c) 2026 Ghasak,
under the same MIT License. Not affiliated with or endorsed by the Strata authors.
