# Maintaining Manhattan Strata

How engine code is changed, tested, released and shipped (the working method, for every change and every new model):
**[ENGINE_METHOD.md](ENGINE_METHOD.md)**.

Branches, merges and releases follow git-flow: **[BRANCHING.md](BRANCHING.md)** (enforced on GitHub). Releases are
recorded in **[RELEASES.md](RELEASES.md)**, ideas in **[IDEAS.md](IDEAS.md)**.

## 1. Where things live

| Item | Meaning |
|---|---|
| `master` | released states only, tagged `manhattan-vX.Y.Z` (first: `v0.0.1`; from v0.1.0 the `manhattan-` prefix, because upstream tags `v0.1.0` … `v0.2.49` live in the fork too); the default branch |
| `develop` | the next release |
| `feature/*`, `release/vX.Y.Z`, `hotfix/vX.Y.Z` | short-lived, merged by pull request |
| `upstream-main` | mirror of `Niko1221/Strata` `main` |
| remotes | `origin` = this fork, `upstream` = `https://github.com/Niko1221/Strata.git` |
| `manhattan-v0.2.41-r1` | older tag name of the code released as `v0.0.1` (kept, never moved) |

## 2. The workflow (one direction only)

```
 workstation: feature branch ──PR──► develop ──release branch──► master + tag manhattan-vX.Y.Z ──► rig: fetch ► build ► gate ► switch
```

1. Change code only in a working copy of this repository, never directly on the rig.
2. One commit per change, with what it does, why, and how it was measured. A speed change keeps an env kill switch that
   restores the old path, and is measured A/B in the same session (same card heat).
3. The rig runs **tagged releases from `master`**. A feature branch may be built on the rig for testing, but it does not
   become the boot default until it is released.
4. On the rig: `git fetch --tags && git checkout manhattan-vX.Y.Z`, build with `tools/manhattan/build-all.sh <new dir>` into a new,
   never-reused build directory (`build-all.sh` builds both engines — `bin/strata` for Qwen3.8-Flash-Next and `bin/strata-nemochonk`
   for Mistral — on all CPU cores with `nvcc --threads 2`; `build-nc.sh` builds the Mistral engine only), run the gates (§4), then
   point the service at the new build with a new profile. Switch the served model with
   `tools/manhattan/rig/dm-model flashnext | mistral | status` (one symlink + restart; back to the old profile if the new one does
   not come up).

Never commit private data: host names, IP addresses, gateway URLs, keys, e-mail addresses, chat content.

## 3. Taking in a new upstream release (a feature)

Use the tool; steps, rules and the log of every sync are in **[UPSTREAM_SYNC.md](UPSTREAM_SYNC.md)**:

```sh
tools/manhattan/upstream-sync.sh check      # what is new, what would conflict (changes no file)
tools/manhattan/upstream-sync.sh start      # feature branch + merge of the newest upstream tag
#   resolve the listed files, then: git add -u && git commit
tools/manhattan/upstream-sync.sh verify     # nothing of ours was lost
tools/manhattan/upstream-sync.sh log        # the log entry; replace each TODO
```

Then build with `build-all.sh`, run the gates in §4 and open the pull request to `develop`.

Before merging, check whether upstream already fixed something one of our commits fixes (then keep upstream's version).
An upstream move is at least a MINOR release; record the new base in [RELEASES.md](RELEASES.md).

## 4. Gates before a build goes live

| Gate | Pass |
|---|---|
| `nc_unit_test` on one P100 and one V100 (`CUDA_VISIBLE_DEVICES=<one card>`) | `ALL UNIT TESTS: PASS` |
| `native_i8_parity` (the main engine's int8 prompt-expert tiles) on one P100 and one V100 | `native_i8_parity: all ok` |
| Chat check: `--chat "What is the capital of France? Answer in one word." --reasoning none --temp 0 --gen 16` | `Paris` |
| Greedy text, new build vs the previous build (`--temp 0 --gen 256`, two runs each) | same text (near-ties may flip; compare against the same build's repeat) |
| Speed A/B vs the previous build, same session: drafter off greedy, MTP depth 2 at temp 1.0, and `--bench --pp 7210,28302` | not slower |
| Front-end tests in `terminal/`: `test_server`, `test_restore_reasoning`, `test_reasoning_isolation` and every `test_nemochonk*` module (the set run for v0.5.0) | OK (v0.5.0: 801 tests, 0 failures, 17 skipped) |
| On the service: `/health` 200 from the new process, all experts in VRAM, parking line in the log, a text and a picture request, a 4-chat parking round trip | pass |

## 5. Lessons from the rig

- Wait for the cards to cool before each long read: a hot P100 falls from 1,328 MHz to about 600 and slows the whole pipeline.
- Keep the per-layer-embedding (PLE) shard on NVMe: on SAS it gave 99 rows per second and about 22 tokens per second of writing.
- Never run a build beside a timed test.
- Give the kernel checks a long time limit: a 120 s limit stopped a good check on 2027-01-02 and cost a retry. `native_i8_parity`
  and `nc_unit_test` were run with `timeout 900` at the v0.5.0 ship.
- Use a CMake new enough for CUDA 20 (the system CMake 3.25 is too old; it failed the CUDA compiler check on 2027-01-02). Pass
  it and Ninja through `CMAKE=<path>` and `NINJA=<path>`; `build-all.sh` and `build-nc.sh` read both from the environment.
