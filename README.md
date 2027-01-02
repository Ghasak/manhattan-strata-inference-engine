# Manhattan Strata

**A fork of [Strata](https://github.com/Niko1221/Strata) that runs the main `strata` engine for Qwen3.8-Flash-Next and the NemoChonk / Mistral 5 Nano engine (`strata-nemochonk`) on NVIDIA Tesla P100 (sm_60) + V100 (sm_70) cards.** Tuned and measured on one rig with 4 × P100 + 2 × V100.

[![release](https://img.shields.io/github/v/release/Ghasak/manhattan-strata-inference-engine?label=release&color=257de0)](https://github.com/Ghasak/manhattan-strata-inference-engine/releases)
[![license](https://img.shields.io/badge/license-MIT-257de0)](LICENSE)
[![fork of](https://img.shields.io/badge/fork%20of-Niko1221%2FStrata-666666)](https://github.com/Niko1221/Strata)
[![branching](https://img.shields.io/badge/branching-git--flow-666666)](docs/manhattan/BRANCHING.md)

| | |
|---|---|
| **Current release** | [v0.5.0](docs/manhattan/RELEASES.md#v050) — 2027-01-02 (upstream Strata v0.2.49 merged; live) |
| **Upstream base** | Strata v0.2.49 (`3a78c82f`), see the [sync log](docs/manhattan/UPSTREAM_SYNC.md) |
| **Models** | Live: Qwen3.8-Flash-Next UD-IQ4_XS on the main `strata` engine (262,144 context, one writer + 20 parked chats in RAM). Rollback: NemoChonk-Nano-95B-A7B (Mistral 5 Nano), UD-Q4_K_XL GGUF + vision (`mmproj`) + MTP drafter on `strata-nemochonk` |
| **Cards** | 4 × Tesla P100 (12 / 16 GB) + 2 × Tesla V100-16GB |
| **Headline** | Flash-Next 98k-token prompt read at **2,610 tok/s**, first token **37.77 s** (v0.2.4: 1,684 tok/s, 58.50 s); 28.5k: **2,145 tok/s**, **13.36 s**; 758 tokens: **456 tok/s**, first token **1.68 s** (HTTP, temp 1.0 / top_p 0.95, shipped settings) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig1-system-dark.svg">
  <img src="docs/manhattan/figures/fig1-system-light.svg" alt="Figure 1: request path from clients through the serve front end and the strata-nemochonk engine to six GPUs, with host-RAM conversation parking" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig2-gpus-dark.svg">
  <img src="docs/manhattan/figures/fig2-gpus-light.svg" alt="Figure 2: the 40 blocks over four P100 and two V100 cards, with a pinned host bridge between stages" width="100%">
</picture>

## Flash-Next on the main `strata` engine (live, v0.3.0)

Qwen3.8-Flash-Next UD-IQ4_XS runs on all six cards from the main `strata` engine: context 262,144, one writer with 20 parked chats
in RAM (100 GiB, parked from 1,024 tokens). Shipped settings: `--prefill 3072`, `--prefill-pipe 1200`, `STRATA_HGEMM_SM60=3`,
`STRATA_SELECT_SIMT=1`, `STRATA_TOPK_ACTIVE_ANY=1`, `STRATA_TOPK_STREAM=0`, `STRATA_I8_HALF2=1`. 20-chat parking test on the live
engine: 20 of 20; answer check: 8 of 8.

### Speed

| Prompt tokens | v0.2.4 code, old settings | v0.3.0 shipped settings | Change |
|---|---|---|---|
| 758 (n = 6, median) | 360 tok/s, TTFT 2.12 s | **456 tok/s**, **1.68 s** | +27 % PP, −21 % TTFT |
| 28,545 (n = 2) | 1,266 tok/s, 22.60 s | **2,145 tok/s**, **13.36 s** | +69 % PP, −41 % TTFT |
| 98,283 (n = 2) | 1,684 tok/s, 58.50 s | **2,610 tok/s**, **37.77 s** | +55 % PP, −35 % TTFT |

HTTP front end on the test port, shipped settings, all kernels on, temperature 1.0 / top_p 0.95, 256 output tokens, medians;
cards at 60 °C or less before each long read. Writing speed at temperature 1.0 moves with draft acceptance and has no proven
whole-model gain; 2048-token prompt buffers were faster at 28k (2,207 tok/s) and slower at 98k (2,521 tok/s), so they were not
chosen.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig5-flashnext-prompt-dark.svg">
  <img src="docs/manhattan/figures/fig5-flashnext-prompt-light.svg" alt="Figure 5: Flash-Next prompt-read speed, v0.2.4 against v0.3.0, at 758, 28,545 and 98,283 tokens" width="100%">
</picture>

*Figure 5. Flash-Next prompt-read speed: v0.2.4 code with the old settings against v0.3.0 with the shipped settings at 758, 28,545 and 98,283 tokens (medians).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig6-flashnext-ttft-dark.svg">
  <img src="docs/manhattan/figures/fig6-flashnext-ttft-light.svg" alt="Figure 6: Flash-Next time to first token, v0.2.4 against v0.3.0, at 758, 28,545 and 98,283 tokens" width="100%">
</picture>

*Figure 6. Time to first token for the same Flash-Next runs: 2.12 s → 1.68 s at 758 tokens, 22.60 s → 13.36 s at 28,545 and 58.50 s → 37.77 s at 98,283.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig7-flashnext-steps-dark.svg">
  <img src="docs/manhattan/figures/fig7-flashnext-steps-light.svg" alt="Figure 7: how the 98k-token Flash-Next prompt read speed grew in steps — 1,684 to 2,454 (+46 %) to 2,610 tok/s (+6 %)" width="100%">
</picture>

*Figure 7. How the 98k-token Flash-Next prompt-read speed grew in steps — 1,684 → 2,454 (+46 %) → 2,610 tok/s (+6 %), each step bundling several changes.*

### What v0.3.0 adds for Flash-Next

| ID | Enhancement | Measured effect |
|---|---|---|
| E-024 | FP32 tile form of the int8 prompt-expert kernels on P100, bit-identical to the dp4a tiles | one layer, IQ3_XXS / Q5_0, 4,096 tokens: 153.4 (FP16 + cuBLAS) → 87.1 ms |
| E-025 | FP16 (HFMA2) tile form (technique from Megla123/Scream-P100, MIT); opt-in, on in the shipped profile | the same layer: 87.1 → 53.0 ms; error against the FP32 reference 1.44 % |
| E-026 | Q5_0 down experts on the decode-once 8-lane kernels, bit-identical | 12 experts × 3 tokens: 262 → 68 µs (V100 72 → 33 µs); no whole-model gain proven |
| E-027 | P100 Q6_K decode GEMV (16-byte ring loads, FP32) | 2560 × 10240: 105.9 → 67.9 µs (1 column), 172.2 → 117.2 µs (3); no whole-model gain proven |
| E-028 | `tools/manhattan/build-all.sh` builds both engines into one directory; `tools/manhattan/rig/dm-model` switches the served model | — |

The prompt-expert path on a P100, one layer (IQ3_XXS / Q5_0, 4,096 tokens):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig8-p100-expert-kernel-dark.svg">
  <img src="docs/manhattan/figures/fig8-p100-expert-kernel-light.svg" alt="Figure 8: one layer's prompt experts on a P100 (IQ3_XXS / Q5_0 at 2,048, 4,096 and 8,192 tokens) — old FP16 + cuBLAS path, FP32 tiles, FP16 tiles" width="100%">
</picture>

*Figure 8. One layer's prompt experts on a P100 (IQ3_XXS / Q5_0 at 2,048, 4,096 and 8,192 tokens): the old FP16 + cuBLAS path, the E-024 FP32 tiles and the E-025 FP16 tiles (at 4,096 tokens 153.4 → 87.1 → 53.0 ms).*

`STRATA_VERIFY_ECAP` (I-035, technique from jmnargi/Strata-V100, MIT) is in the code, off, and was never measured here: it changes the output.

## Release tracker

| Version | Date | Upstream base | Model | Headline | Enhancements | Status |
|---|---|---|---|---|---|---|
| [v0.5.0](docs/manhattan/RELEASES.md#v050) | 2027-01-02 | Strata v0.2.49 | Qwen3.8-Flash-Next UD-IQ4_XS + NemoChonk-Nano-95B-A7B | Upstream v0.2.45 to v0.2.49 merged; learned draft stop rule, penalties inside the pipeline | E-031 … E-033 | **live** |
| [v0.4.0](docs/manhattan/RELEASES.md#v040) | 2026-12-28 | Strata v0.2.44 | Qwen3.8-Flash-Next UD-IQ4_XS + NemoChonk-Nano-95B-A7B | Upstream v0.2.42 to v0.2.44 merged, our changes kept; upstream sync tool and log | E-029, E-030 | released |
| [v0.3.1](docs/manhattan/RELEASES.md#v031) | 2026-12-28 | Strata v0.2.41 | as v0.3.0 | Documents, speed figures, all-core builds; no engine change | — | released |
| [v0.3.0](docs/manhattan/RELEASES.md#v030) | 2026-12-28 | Strata v0.2.41 | Qwen3.8-Flash-Next UD-IQ4_XS (main engine) + NemoChonk-Nano-95B-A7B | Flash-Next prompts on P100: FP32 / FP16 expert tiles, Q5_0 and Q6_K decode kernels; one build with both engines | E-024 … E-028 | rollback |
| [v0.2.4](docs/manhattan/RELEASES.md#v024) | 2026-12-25 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | Copy (lookup) drafts behind a measured cost gate | E-023 | rollback |
| [v0.2.3](docs/manhattan/RELEASES.md#v023) | 2026-12-25 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | Hotfix: image chats use whole-segment pipelined prefill; 1M context | E-022 | superseded |
| [v0.2.1](docs/manhattan/RELEASES.md#v021) | 2026-12-25 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | Hotfix: fast image encoding | E-021 | superseded |
| [v0.2.0](docs/manhattan/RELEASES.md#v020) | 2026-12-25 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | Faster decode and long prompts | E-016 … E-020 | superseded |
| [v0.1.0](docs/manhattan/RELEASES.md#v010) | 2026-12-25 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | Faster prompts and decode | E-013 … E-015 | superseded |
| [v0.0.1](docs/manhattan/RELEASES.md#v001) | 2026-12-24 | Strata v0.2.41 | NemoChonk-Nano-95B-A7B | First release: 6-card P100 + V100 support | E-001 … E-012 | superseded |

Every release lists its model, enhancements, ideas, files touched and measurements in
**[docs/manhattan/RELEASES.md](docs/manhattan/RELEASES.md)**.

## Mistral 5 Nano (`strata-nemochonk`) — rollback v0.2.4

Mistral 5 Nano runs on the `nc` engine (`strata-nemochonk`), 1M-token context, UD-Q4_K_XL + vision (`mmproj`) + MTP drafter.
The speed numbers and figure below belong to **this** model and engine on **v0.2.0** (profile-020, HTTP front end, 2026-12-25,
temperature 1.0 / top_p 0.95, 256 output tokens); they are not comparable with the Flash-Next numbers above (different model,
engine and settings).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/manhattan/figures/fig4-speed-dark.svg">
  <img src="docs/manhattan/figures/fig4-speed-light.svg" alt="Figure 4: decode and prompt-read speed of v0.2.0 vs the rig's previous engine at 703, 28,302 and 113,112 tokens" width="100%">
</picture>

*Figure 4. Mistral 5 Nano on `strata-nemochonk` (v0.2.0, 2026-12-25): decode and prompt-read speed against the rig's previous engine at 703, 28,302 and 113,112 tokens.*

| Prompt | v0.2.0 decode / prompt read / first token | Previous engine |
|---|---|---|
| 703 tokens (n=3) | **107.3** / **473.9** / **1.483 s** | 98.9 / 423.8 / 1.659 s |
| 28,302 tokens (n=2) | **83.2** / **2,114.0** / **13.39 s** | 65.6 / 1,241.0 / 22.81 s |
| 113,112 tokens (n=1) | **83.5** / **2,315.4** / **48.85 s** | 52.6 / 1,085.3 / 104.2 s |

Decode speed moves with the MTP acceptance at temperature 1.0 (one run per long size); the fair decode number is the engine A/B
in RELEASES.md (MTP depth 2: +13 % vs v0.1.0, +20.8 % for E-016 alone).

### What v0.0.1 – v0.2.4 add for Mistral 5 Nano

| ID | Enhancement | Measured effect |
|---|---|---|
| E-023 | Copy (lookup) drafts behind a measured cost gate (v0.2.4) | code rewrite 117.0 → **161.2 tok/s** (+37.8 %), edit 77.1 → **100.7** (+30.6 %), fresh text +3.2 % (noise) |
| E-022 | Image requests hand each segment whole to the pipelined prefill (v0.2.3) | long image chats: text read 680–820 → ~2,770 tok/s |
| E-021 | Fast image encoding: GPU encoder blocks, weights read once, parallel per-card encode, image cache (v0.2.1) | 1 new image TTFT 88 → 15.8 s; 4 new images > 300 → 22.7 s |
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

## Ideas tracker (open)

| ID | Idea | Expected gain |
|---|---|---|
| I-002 | V100 tensor-core kernels for the MTP verify experts | +5–10 % decode with MTP |
| I-004 | CUDA graphs for the 8 DSA blocks | +1–3 % decode |
| I-007 | Take in upstream Strata releases after v0.2.41 | fixes, new models |
| I-044 | Smaller picture-encoder working memory (Mistral at 1M) | 4 new pictures at 1M ~40 → ~14 s |
| I-048 … I-050 | Flash-Next next time: learned draft stop rule, P100 decode attention, `--spec 3` | decode speed |
| I-018 … I-037 | Other open ideas from Scream-P100 and Strata-V100 ([IDEAS.md](docs/manhattan/IDEAS.md)) | prompt + decode speed |

Done and rejected ideas, with their measurements: **[docs/manhattan/IDEAS.md](docs/manhattan/IDEAS.md)**.

## Build and run

```sh
git clone https://github.com/Ghasak/manhattan-strata-inference-engine.git && cd manhattan-strata-inference-engine
git checkout manhattan-v0.3.0
tools/manhattan/build-all.sh /opt/builds/manhattan-v0.3.0     # both engines, all CPU cores, nvcc --threads 2; writes bin/ + BUILD_INFO.md
```

`tools/manhattan/rig/dm-model flashnext | mistral | status` switches the served model (one symlink + restart, back to the old
profile if the new one does not come up). Run flags, the front-end config and every new flag or kill switch:
**[docs/manhattan/README.md](docs/manhattan/README.md)**.

## Credits

Techniques borrowed from two MIT projects: [notices/SCREAM-P100-MIT.txt](notices/SCREAM-P100-MIT.txt)
([Megla123/Scream-P100](https://github.com/Megla123/Scream-P100)) for the P100 FP16 tile technique and the prompt-expert ideas,
and [notices/STRATA-V100-MIT.txt](notices/STRATA-V100-MIT.txt) ([jmnargi/Strata-V100](https://github.com/jmnargi/Strata-V100))
for `STRATA_VERIFY_ECAP` (in code, off, never measured here).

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
| [docs/manhattan/MAINTAINING.md](docs/manhattan/MAINTAINING.md) | workflow, taking in upstream releases, gates before a build goes live, rig lessons |
| [docs/manhattan/UPSTREAM_SYNC.md](docs/manhattan/UPSTREAM_SYNC.md) | log of every upstream Strata release taken in, and the tool that does it (`tools/manhattan/upstream-sync.sh`) |
| [docs/manhattan/README.md](docs/manhattan/README.md) | rig, build, run flags, new flags and kill switches, results, limits |
| [docs/manhattan/design/](docs/manhattan/design/) | design notes of the pipelined prefill and the fast decode |
| [tools/manhattan/](tools/manhattan/) | `build-all.sh` / `build-nc.sh` (build), `rig/dm-model` (switch the served model), `figures/make_figures.py` (these figures) |
| [notices/](notices/) | licence notices of the third-party techniques used in this fork |
| [tools/gitflow/](tools/gitflow/) | the git-flow check, its self-test and the local hook |
| [README.upstream.md](README.upstream.md) | upstream Strata's own README (all other models, platforms and features) |

## License

MIT, as upstream: [LICENSE](LICENSE) ("Copyright (c) 2026 Niko1221 and Strata contributors") and all third-party notices
(`notices/`, `engine/src/nemochonk/NOTICE.md`) apply unchanged. Changes made in this fork: Copyright (c) 2026 Ghasak,
under the same MIT License. Not affiliated with or endorsed by the Strata authors.
