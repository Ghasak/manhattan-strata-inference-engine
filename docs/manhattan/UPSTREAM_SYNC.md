# Upstream sync log

Every time this fork takes in a release of upstream Strata ([Niko1221/Strata](https://github.com/Niko1221/Strata)), it is done with one
tool and gets one entry here. Newest first.

| Upstream | Merged | From | Commits | Conflicts | Merge commit |
|---|---|---|---|---|---|
<!-- rows -->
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
