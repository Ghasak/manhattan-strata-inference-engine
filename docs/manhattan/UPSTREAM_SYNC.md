# Upstream sync log

Every time this fork takes in a release of upstream Strata ([Niko1221/Strata](https://github.com/Niko1221/Strata)), it is done with one
tool and gets one entry here. Newest first.

| Upstream | Merged | From | Commits | Conflicts | Merge commit |
|---|---|---|---|---|---|
<!-- rows -->
| [v0.2.49](#v0249) | 2027-01-02 | v0.2.44 | 1176 | 4 | `2fa928232` |
| [v0.2.44](#v0244) | 2026-12-28 | v0.2.41 | 138 | 7 | `36072f59c` |

## How to do a sync

```
 upstream tag ──► check ──► start ──► resolve by hand ──► verify ──► log ──► build + gates ──► PR to develop
```

| Step | Command | What it does |
|---|---|---|
| 1 | `tools/manhattan/upstream-sync.sh check` | fetches; shows the new release, the files changed by both sides and the files that would conflict. Changes no file |
| 2 | `tools/manhattan/upstream-sync.sh start` | refreshes the mirror `upstream-main`, makes `feature/upstream-vX.Y.Z` from `develop`, merges the tag, handles both README files |
| 3 | edit the listed files, `git add -u && git commit` | keep our change and add upstream's beside it. If upstream fixed the same thing, take upstream's version and say so in the log |
| 4 | `tools/manhattan/upstream-sync.sh verify` | fails if conflict marks are left, a file of ours is gone, or a file only we changed was altered; lists each line of ours that changed |
| 5 | `tools/manhattan/upstream-sync.sh log` | writes the entry below from git (dates, commits, conflicts); replace each `TODO` |
| 6 | build and gates | [MAINTAINING.md](MAINTAINING.md) §4 |
| 7 | pull request to `develop` | the `gitflow-guard` check refuses `feature/upstream-vX.Y.Z` without a finished entry here |

Rules: **merge, never rebase** (a rebase would rewrite tagged releases). Merge the release **tag**, not the moving `main`. A clean merge is not
proof: also read upstream's changes in the files both sides changed. The tool's own test is `tools/manhattan/test_upstream_sync.sh`.

<!-- entries -->

## v0.2.49

*2027-01-02 · from v0.2.44 (`464a7bde8`) to v0.2.49 (`3a78c82f1`) · 1176 commits · 4099 files changed, 931716 insertions(+), 147729 deletions(-) · merge `2fa928232`*

**What it brings us** (4 x P100 + 2 x V100; Qwen3.8-Flash-Next on the main engine, NemoChonk / Mistral on the nc engine):

| Change | For | On by default |
|---|---|---|
| Thinking text comes back only into its exact conversation: digest of all earlier turns, tools and caller (`40caa7f12`, `e7e5c9a9a`, #11459). Replaces our E-012 | both | yes |
| Tool calls with a stray `}` or an unescaped quote in the arguments are repaired (`fcb33a708`, `b93b13d14`) | NemoChonk | yes |
| Waiting requests are served in arrival order; only unread tokens count when a long read gives way (`bbb7eddf7`, `db02747cb`) | both | yes |
| A quoted or literal `</think>` no longer ends the thinking early (`40caa7f12`, `48344a5b4`) | Flash-Next | yes |
| Copy (lookup) drafts are probed again after 24 declined offers, and their acceptance starts fresh per request (`f9d15a26f`, `eabe265b5`, `d12889f91`) | Flash-Next | yes |
| Refill after a lent prompt buffer no longer skips the slot whose first bytes were cleared (`71d0c1038`) | Flash-Next | yes |
| **Changed default:** an end token inside the thinking is banned for a step (`think_eos_ban`, `48344a5b4`) | Flash-Next | yes; config `"think_eos_ban": false` |
| **Changed default:** one retry after unreadable tool markup, now also here (`tool_markup_retry`, `40caa7f12`) | NemoChonk | yes; config `"tool_markup_retry": false` |
| The GDP recurrence sums are written as explicit fused multiply-adds (`45ea81fe1`); last bits may differ | NemoChonk | yes, no switch |

No speed-up for our two models is claimed. Most of the release is for other models (Qwen4, Hy4.1, DeepSeek, Glimmer, Inkling, Ling), other
hardware, the desktop app and the separate `ncx` engine, which still takes one or two cards only. Upstream has nothing like our I-048 (learned stop
rule) or I-052 (penalties inside the pipeline), so both stay.

**Conflicts:**

| File | How it was resolved |
|---|---|
| `README.md` | ours; upstream's page is in `README.upstream.md` |
| `engine/src/program/generate.cpp` | our per-window verifier (I-053) kept; upstream's compiled-engine binding added to it |
| `terminal/serve/server.py` | upstream's thinking restore (#11459); our E-012 patch is removed, it fixed the same fault |
| `terminal/serve/test_restore_reasoning.py` | the tests of both sides; ours now checks upstream's code |

**Our lines that changed:** 33

**Tests:** front end, on a workstation: `test_server`, `test_restore_reasoning`, `test_reasoning_isolation` and every `test_nemochonk*` module, 801 tests,
no failure, 17 skipped. On the cards: see the release notes.

**Released in:** [v0.5.0](RELEASES.md#v050)

## v0.2.44

*2026-12-28 · from v0.2.41 (`b931c3063`) to v0.2.44 (`464a7bde8`) · 138 commits · 462 files changed, 53434 insertions(+), 6482 deletions(-) · merge `36072f59c`*

**What it brings us** (4 x P100 + 2 x V100; Qwen3.8-Flash-Next on the main engine, NemoChonk / Mistral 5 Nano on the nc engine):

| Change | For | On by default |
|---|---|---|
| A request stopped by the user no longer leaves half-finished state in the session, so the next reply matches an uninterrupted run (`e08288313`) | Flash-Next | yes |
| Copy (lookup) drafts that looked slow after a few cold tries are tried again sooner (`1080bd06f`) | Flash-Next | yes |
| A tool argument that contains `<parameter>` text is no longer cut short (`765a276b2`) | Flash-Next | yes |
| The answer goes to the answer field when the prompt has already closed the thinking part (`a01307683`) | both | yes |
| Streaming uses standard HTTP/1.1 chunks, and a client that hangs up is noticed once and cleanly (`564d85431`, `96d5c5ee2`) | both | yes |
| Not-a-number values in tool arguments no longer make broken JSON (`8f301fa62`) | both | yes |
| Tool calls with a missing `]` are repaired; a thinking budget and forced tool calls work through `hold` (`4085328c3`, `ac6a12846`) | NemoChonk | yes |
| **Changed default:** a sampled request without a seed gets a random seed; before, the engine used 42 (`c2d9fb78b`, `1e4384073`) | NemoChonk | yes |

Nothing here is a speed-up for our two models. Most of the release is for other hardware or models: Hy4.1-Flash, Intel, AMD and Apple
kernels, the desktop app, and the separate `ncx` engine. New Q2_K / Q3_K prompt tiles are compiled only in the q4-lite build and our files do not
use those formats. Ideas worth a later look for nc: batched sampling on the card (ncx P20) and a clear message when the context does not fit (ncx P08).

Upstream does **not** fix what our E-012 fixes (thinking text restored into the wrong chat), so E-012 stays.

**Conflicts:**

| File | How it was resolved |
|---|---|
| `README.md` | ours; upstream's page is in `README.upstream.md` |
| `engine/src/kernels/cuda/iq_kernels.cu` | our P100 tile codes 6 / 7 kept, upstream's `i8_tile8_allowed()` rule taken |
| `engine/src/kernels/native_i8_parity.cpp` | our tile 7 row and upstream's Q2_K / Q3_K rows |
| `engine/src/nemochonk/nc_engine.cu` | our lookup cost gate kept, upstream's draft limit for `hold` added |
| `engine/src/nemochonk/nc_main.cpp` | our conversation-cache fields kept, `READY` now also says `hold` |
| `engine/src/nemochonk/nc_unit_test.cpp` | the tests of both sides |
| `terminal/serve/server.py` | our chat fingerprint line, then upstream's `_encode_prompt()` |

**Our lines that changed:** 2 (the tile choice in `iq_kernels.cu` and the tile list in `native_i8_parity.cpp`; both now hold our part and upstream's)

**Tests:** front end, on the rig's Python: 23 of 25 chosen test files pass; `test_server` (348 passed so far) and `test_nemochonk_serve_e2e` (25 of 27)
reached a 100 s limit beside the build, with no failure up to there. **On the cards: nothing was tested** (owner's order): no kernel parity, no
`nc_unit_test`, no answer or speed comparison with v0.3.0.

**Released in:** [v0.4.0](RELEASES.md#v040)
