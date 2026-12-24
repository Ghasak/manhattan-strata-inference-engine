# Manhattan Strata

**A fork of [Strata](https://github.com/Niko1221/Strata) that runs the NemoChonk / Mistral 5 Nano engine on NVIDIA
Tesla P100 (sm_60) + V100 (sm_70) cards.** Tuned and measured on one rig with 4 × P100 + 2 × V100.

[![release](https://img.shields.io/github/v/release/Ghasak/manhattan-strata-inference-engine?label=release&color=257de0)](https://github.com/Ghasak/manhattan-strata-inference-engine/releases)
[![license](https://img.shields.io/badge/license-MIT-257de0)](LICENSE)
[![fork of](https://img.shields.io/badge/fork%20of-Niko1221%2FStrata-666666)](https://github.com/Niko1221/Strata)
[![branching](https://img.shields.io/badge/branching-git--flow-666666)](docs/manhattan/BRANCHING.md)

| | |
|---|---|
| **Current release** | [v0.0.1](docs/manhattan/RELEASES.md#v001) — 2026-12-24 |
| **Upstream base** | Strata v0.2.41 (`b931c306`) |
| **Model** | NemoChonk-Nano-95B-A7B (Mistral 5 Nano), UD-Q4_K_XL GGUF + vision (`mmproj`) + MTP drafter |
| **Cards** | 4 × Tesla P100 (12 / 16 GB) + 2 × Tesla V100-16GB, all 14,848 experts in VRAM |
| **Headline** | short prompts: **99.5 tok/s** decode, **1.66 s** to the first token (HTTP front end, temp 1.0) |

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
| [v0.0.1](docs/manhattan/RELEASES.md#v001) | 2026-12-24 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | First release: 6-card P100 + V100 support | E-001 … E-012 | live |

Every release lists its model, enhancements, ideas, files touched and measurements in
**[docs/manhattan/RELEASES.md](docs/manhattan/RELEASES.md)**.

## What v0.0.1 adds to Strata

| ID | Enhancement | Measured effect |
|---|---|---|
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
  <img src="docs/manhattan/figures/fig4-speed-light.svg" alt="Figure 4: decode and prompt-read speed of v0.0.1 vs the rig's previous engine at 703, 28,302 and 113,112 tokens" width="100%">
</picture>

| Prompt | v0.0.1 decode / prompt read / first token | Previous engine (Strata v0.2.23, Qwen3.8-Flash-Next) |
|---|---|---|
| 703 tokens | **99.5** / **425** / **1.66 s** | 72.6 / 365 / 2.08 s |
| 28,302 tokens | **64.4** / 1,241 / 22.8 s | 59.5 / 1,245 / 22.9 s |
| 113,112 tokens | 53.5 / 988 / 114 s | **64.8** / **1,605** / **71 s** |

Long prompts (> 64k tokens) are the open gap — idea **I-001**.

## Ideas tracker (open)

| ID | Idea | Expected gain |
|---|---|---|
| I-001 | Faster DSA indexer for prompts > 64k tokens | long-prompt read speed toward the 28k level |
| I-002 | V100 tensor-core kernels for the MTP verify experts | +5–10 % decode with MTP |
| I-003 | Cheaper output head on the last V100 | +3–6 % decode |
| I-004 | CUDA graphs for the 8 DSA blocks | +1–3 % decode |
| I-005 | Better prefill stage balance | +5–15 % prompt read |
| I-006 | Faster P100 MXFP4 prefill expert kernel | +10–20 % prompt read |
| I-007 | Take in upstream Strata releases after v0.2.41 | fixes, new models |

Done and rejected ideas, with their measurements: **[docs/manhattan/IDEAS.md](docs/manhattan/IDEAS.md)**.

## Build and run

```sh
git clone https://github.com/Ghasak/manhattan-strata-inference-engine.git && cd manhattan-strata-inference-engine
git checkout v0.0.1
tools/manhattan/build-nc.sh /opt/builds/manhattan-v0.0.1     # CUDA 12.9, sm_60 + sm_70; writes bin/ + BUILD_INFO.md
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
