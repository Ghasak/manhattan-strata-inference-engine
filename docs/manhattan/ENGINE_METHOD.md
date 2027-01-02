# Engine method — how this fork's engine code is changed, tested, released and shipped

This is the working method used for v0.0.1 → v0.2.0 (Mistral 5 Nano on 4 × P100 + 2 × V100) and v0.3.0 (Qwen3.8-Flash-Next on
the main `strata` engine). Use it for every future change, and for every new model. It sits on top of [BRANCHING.md](BRANCHING.md) (git-flow, enforced) and
[MAINTAINING.md](MAINTAINING.md) (where things live). Trackers: [IDEAS.md](IDEAS.md), [RELEASES.md](RELEASES.md).

```
idea ─► IDEAS.md row ─► feature branch ─► lead writes code + unit test ─► push ─► rig: build in new dir ─► unit test
     ─► micro-bench ─► engine A/B (same session) ─► per-feature on/off toggle ─► PR to develop ─► release branch
     ─► PR to master + tag manhattan-vX.Y.Z ─► rig build from the tag ─► server gate ─► new profile ─► switch (auto rollback)
```

---

## 1. Roles (who does what)

| Work | Who | Rule |
|---|---|---|
| Engine code (`engine/`, kernels, planner, flags) | **the lead engineer, personally** | No helper agent writes or edits engine code. The lead reads every line it ships. |
| Unit tests and micro-benches for that code | the lead | Written in the same change as the code. |
| Profiling runs, flag sweeps, long benches | helper agents may run them | They run the lead's scripts and report raw numbers; the lead re-reads the deciding lines. |
| Builds from a tag (release builds) | helper agent or lead | Only with `tools/manhattan/build-all.sh` (both engines) or `tools/manhattan/build-nc.sh` (the nc engine only) into a new directory — never a reused one. |
| Docs, trackers, release-note drafts, record keeping | helper agents | The lead reviews and commits. Numbers come from raw logs, never from memory. |
| Switching the live service | the lead | Only with an automatic-rollback script (§9), only after the gate passes and the owner says ship. |

Why: a speed change in a CUDA kernel can be wrong in ways a quick test does not show (sum order, edge shapes,
empty groups, masked rows). The person who ships it must understand it.

---

## 2. From idea to branch

1. **Find the bottleneck first.** Profile before writing code (§6.4). Write down which stage and which kernels cost
   the time, in % of the busiest card. Do not optimise a kernel that is < 5 % of the slowest stage.
2. **Add an `I-0xx` row to [IDEAS.md](IDEAS.md)** with: the idea, area (prompt / decode), the evidence, the expected
   gain (marked INFERRED), the files it will touch, and the **source** (repository + file + licence) if it comes from
   another project. Credits go in the "Idea sources and credits" section. Ideas are re-implemented in our own code,
   never copied.
3. **Branch from `develop`** without tracking, and always push with an explicit refspec:
   ```sh
   git fetch origin && git checkout --no-track -b feature/<name> origin/develop
   git push -u origin feature/<name>:feature/<name>
   ```
   (A branch that tracks `origin/develop` would push to `develop`; the ruleset refuses it.)
4. One idea per feature branch. Several branches can be tested together on a throw-away integration branch
   (`feature/<round>-int`), but each idea is merged into `develop` by its own pull request.

---

## 3. How the code is written

| Rule | Detail |
|---|---|
| Smallest change that does the job | Reuse the existing kernels, helpers and patterns; no new abstractions or options nobody asked for. |
| One kill switch per feature | `STRATA_NC_<NAME>=0` turns the new path off and restores the old one exactly. Default **on** only after it is measured faster. |
| Exact math by default | Same weights, same products, fp32 accumulate. State in a comment when only the **summation order** differs (greedy text may then flip at near-ties, as `atomicAdd` already does). |
| Output-changing ideas are opt-in | fp16 accumulate, expert caps, approximations: default **off**, marked "(changes output; opt-in)" in IDEAS.md and in the code comment. |
| Guard every shape | The new path runs only for the shapes it was written and tested for (e.g. `latent == 768`, `inter % 1024 == 0`, `sm < 80`); everything else falls back to the old path. Tensor-core cards (sm ≥ 80) keep their paths unless measured. |
| Never break other cards | P100 (sm_60) and V100 (sm_70) are both in the rig; test on both. |
| Memory | Extra VRAM only from leftover space after experts and KV are placed (same reserve rule as the BF16 prefill cache); log what was taken. Never push experts out of VRAM. |
| Comments | Start with `// I-0xx (lead patch YYYY-MM-DD):`, say **why**, and record the micro-bench result. |
| Layout changes | If a weight is stored differently (e.g. column layout), every reader of that weight must handle it — check host copies, CPU fallbacks, peer cards, cold/LRU streaming — and enable the layout only when none of those readers exist. |

---

## 4. Unit tests (in `engine/src/nemochonk/nc_unit_test.cpp`)

Every new kernel gets a test in the same commit, registered in `main()`:

- compare against the CPU reference or against the old GPU kernel (cosine + max-abs vs max-ref);
- cover the edge cases: empty group slots (`count == 0`), partly filled tiles, masked / `-1` index entries, a fully
  masked row, the fallback path (e.g. scratch too small), short rows, ties;
- optional timing bench behind an env variable (`NC_UT_<NAME>_BENCH=1`), which `main()` runs and then exits, so the
  same binary is both the test and the micro-bench.

Run it on **one P100 and one V100** (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<idx>`); both must print
`ALL UNIT TESTS: PASS`.

---

## 5. Building on the rig

- Never edit engine code on the rig. The rig only fetches from GitHub.
- Feature branches: a git worktree under the test area, e.g.
  `git fetch origin feature/x:refs/remotes/origin/feature/x && git worktree add -f <test-area>/wt-x origin/feature/x`.
- Build both engines with `tools/manhattan/build-all.sh <new dir>`: `bin/strata` (main engine, Qwen3.8-Flash-Next; global
  `--use_fast_math` and `-march=native` as build-007) and `bin/strata-nemochonk` + `nc_unit_test` (Mistral, via `build-nc.sh`),
  plus `native_i8_parity`, `mmvq_il_parity` and `SHA256SUMS`; CUDA 12.9, `60-real;70-real`, all CPU cores (`JOBS` overrides),
  `nvcc --threads 2`. `tools/manhattan/build-nc.sh <new dir>` builds the Mistral engine only. **Build directories are never
  reused** (both scripts refuse an existing dir). Never run a build beside a timed test.
- Release builds come only from a tag: `git checkout manhattan-vX.Y.Z`, build into
  `…/builds/strata-build-NNN-manhattan-vX.Y.Z-<sha>-sm60-sm70-cuda129-<stamp>`.
- Use exact paths in scripts: a glob such as `strata-build-018-*` also matches the `.build` scratch dir next to it.

---

## 6. Measuring (the rules that make a number trustworthy)

### 6.1 General
- **Same session, same cards, same flags.** Baseline and candidate are run back to back; a number from another day is
  only context.
- Every reported result carries: TGS, PP, TTFT, prompt size, output length, temperature / top_p, number of runs (n),
  and MTP acceptance. Tag numbers MEASURED / CLAIMED / INFERRED.
- Sampling for decode tests: temperature 1.0, top_p 0.95 (production defaults). Also run greedy with the drafter off
  — it is the stable decode number.
- MTP acceptance at temperature 1.0 swings ±10 points between runs; one low-acceptance run can move a median.
  Compare tok/step and acceptance, not only tok/s.
- Wait for the cards to cool before each long read: a hot P100 falls from 1,328 MHz to about 600 and slows the whole pipeline.
  Never run a build beside a timed test: the build uses all CPU cores and moves the numbers.

### 6.2 Decode A/B — `tools/manhattan/ab-nc.sh`
```sh
REPS=4 BASE_ARGS="--mtp-draft-vocab $DV" CAND_ARGS="--mtp-draft-vocab $DV" \
  tools/manhattan/ab-nc.sh <base build> <cand build> <out dir>
```
Unit tests on one P100 + one V100, a one-word check, greedy text twice, decode alternating base / cand, prefill.
Same build twice with `CAND_ENV="STRATA_NC_X=0"` = the clean on/off toggle for one feature.

### 6.3 Prefill — `tools/manhattan/rig/pp_multi.sh` (not the prefill part of ab-nc)
Cards heat up during a long prefill; the second run of a pair is slower (measured: ~12 % at 113k). So prefill is
measured in **ABBA order with a cool-down** before each run:
```sh
tools/manhattan/rig/pp_multi.sh <out> 703,2048,7210,28302 2 65 base:<build>:X=1 cand:<build>:X=1
tools/manhattan/rig/pp_multi.sh <out> 113112 1 62 on:<build>:X=1 off:<build>:STRATA_NC_X=0
```

### 6.4 Profiling — `tools/manhattan/rig/prof_nsys.sh`
`nsys profile --cuda-graph-trace=node` (otherwise kernels inside CUDA graphs are invisible), then a per-card table of
busy time and top kernels. Decode is a **serial chain** over the 6 stages: every stage's time adds up. Prefill is a
**pipeline**: only the slowest stage matters.

### 6.5 Accept rule
A change is kept when the A/B or toggle shows a gain larger than the run-to-run spread (prefill ABBA repeats agree
within ~0.5 %; decode needs n ≥ 4), unit tests pass on both card types, and no other metric drops by more than its
gain is worth (example: I-020 costs 1.8 % at 113k prefill but gives +20 % decode → kept). Dropped and rejected ideas
are recorded with their measurement in IDEAS.md ("Rejected (measured)").

### 6.6 Tuning constants after kernel changes
Planner constants were fitted on older kernels. After big kernel changes, re-sweep them (example: the prefill pipe
ratio `r` went 62 → 600 after the tiled kernels, +34 % PP at 28k with no code change).

---

## 7. Rig safety (never skip)

| Rule | How |
|---|---|
| Never touch the cards that belong to another service (here the two P40s, nvidia-smi idx 6, 7) | Always `CUDA_DEVICE_ORDER=PCI_BUS_ID` and the GPU list from `tools/manhattan/rig.env`. |
| Never cut a live chat | Idle check (live log unchanged ≥ 120 s) before stopping the live unit. |
| Always restore the live service | Run every test session through `tools/manhattan/rig/rig_run.sh <command>`: it stops the live unit, runs the command, and on exit kills every leftover test engine, waits for empty cards, restarts the live unit and checks that **100 %** of the experts are in VRAM (restarts once if not). |
| One GPU user at a time | Never run a bench or unit test while another session uses the cards; chain sessions instead of overlapping them. Never run a build beside a timed test. |
| Keep the per-layer-embedding (PLE) shard on NVMe | On SAS the PLE shard gave 99 rows per second and about 22 tokens per second of writing. |
| Stop a session cleanly | Kill the session script, its bench script and the engine by PID; then confirm the live unit loaded with 100 % experts. A `pkill` pattern that misses the engine leaves VRAM taken and the live unit starts degraded. |
| Rollback profiles stay byte-identical | Check their md5 before and after every switch. |

---

## 8. Pull requests and releases

1. Feature PR into `develop` (check `gitflow-guard` must pass). The PR body states the idea ID, the **source
   repository** (or "ours"), the switch, and the measured numbers with n.
2. If `develop` moved: merge `origin/develop` into the feature branch first. For conflicts in `nc_unit_test.cpp`
   keep **both** sides (both test functions and both `ok &= …` lines).
3. GitHub may report a merge as failed while it succeeded: re-check the PR state before retrying.
4. Release: `release/vX.Y.Z` from `develop`; `MANHATTAN_VERSION`; [RELEASES.md](RELEASES.md) row + section
   (enhancements E-0xx with files, effect, switch; "Where each gain came from"; files touched from
   `git diff --numstat`; engine A/B; server gate; tried and dropped; known limits); [IDEAS.md](IDEAS.md) rows to
   Done / Rejected; README headline and tables; `tools/manhattan/figures/make_figures.py` DATA, re-run.
5. PR to `master`, merge, tag **`manhattan-vX.Y.Z`** (plain `vX.Y.Z` names belong to upstream tags in this fork),
   GitHub release from the RELEASES.md section, back-merge PR into `develop`.

---

## 9. Shipping to the live service

1. Build from the tag (§5).
2. **Server gate** — `tools/manhattan/rig/gate.sh <gate dir>`: the live engine on :8091 is benched first (short ×3,
   28k ×2, 113k ×1 with `bench/bench.py`), then the candidate profile on :18091: the same bench, text + picture
   smoke, **big-picture test** (a real ~2000 × 1400 screenshot as `big1.png` in the gate dir: 1 image, 4 different
   images, the same 4 again, via `tools/manhattan/rig/img_req.py`), 4-chat parking test, log error count, VRAM; then
   the live engine back. Why the big-picture test: on 2026-12-25 a small-picture smoke passed while real 4-screenshot
   turns took > 300 s (the upstream vision encoder ran on one CPU core; fixed in v0.2.1). Pass mark: 1 new image
   TTFT < 20 s, 4 new images < 30 s, repeated images < 12 s on this rig.
3. **New profile** = the live profile with ONLY `exe`, `log`, `_ticket`, `_note` changed plus any new flags —
   written by `tools/manhattan/rig/mkprof.py`, which prints and asserts the changed keys.
4. **Switch** — `tools/manhattan/rig/switch.sh <old profile dir> <new profile dir> <build dir> <gate dir>`: idle
   check, unit tests of the new build on a P100 and a V100, symlink, start, health, 100 % experts, 0 errors, text +
   picture smoke, parking metrics, old profile md5 unchanged. **Any failed check rolls back to the old profile.**
5. Update the host check tool (`dm-model-swap`) and the project records the same day.
6. Switch the served model with `tools/manhattan/rig/dm-model flashnext | mistral | status`: one symlink + restart, back to the
   old profile if the new one does not come up.

---

## 10. New model checklist (same method, any model)

1. Read the model's tensor list from the GGUF (not the model card): quant types per tensor, experts, shapes.
2. Load it on all cards with a split that keeps every expert in VRAM; record VRAM per card.
3. Baseline: CLI (`ab-nc.sh` with base = cand), server bench, smokes, parking.
4. Profile decode and prefill (§6.4); list the top kernels per card.
5. Check IDEAS.md for ideas that match the new bottlenecks (many are shape-specific: re-check the guards in §3).
6. Re-sweep planner constants (split, pipe ratio and floor, chunk) — §6.6.
7. Then the loop of §2 – §9, one idea per branch.

---

## 11. Tools

| Tool | Use |
|---|---|
| `tools/manhattan/build-all.sh` | build both engines into a new dir: `bin/strata`, `bin/strata-nemochonk`, `nc_unit_test`, parity tools, `SHA256SUMS` |
| `tools/manhattan/build-nc.sh` | build `strata-nemochonk` + `nc_unit_test` into a new dir, writes `BUILD_INFO.md` |
| `tools/manhattan/rig/dm-model` | switch the served model (`flashnext \| mistral \| status`): one symlink + restart, back to the old profile on failure |
| `tools/manhattan/rig.env` | model paths, GPU order, split, unit-test cards of this rig |
| `tools/manhattan/ab-nc.sh` | same-session decode A/B (+ unit tests, greedy text, prefill) |
| `tools/manhattan/draft_vocab.py` | build the MTP draft-head token list from a text corpus |
| `tools/manhattan/rig/rig_run.sh` | safe wrapper: stop live → run → kill leftovers → restore live with 100 % experts |
| `tools/manhattan/rig/pp_multi.sh` | prefill bench, N arms, ABBA order, cool-down |
| `tools/manhattan/rig/prof_nsys.sh` | nsys profile with graph nodes + per-card kernel table |
| `tools/manhattan/rig/gate.sh` | server gate (live vs candidate on :18091) |
| `tools/manhattan/rig/mkprof.py` | candidate profile = live profile + exe/log/notes/new flags only |
| `tools/manhattan/rig/switch.sh` | switch the live profile with automatic rollback |
| `tools/manhattan/rig/lookup_ab.sh` | MTP vs MTP + lookup drafts on a fresh and a code-rewrite prompt |
| `tools/manhattan/rig/img_req.py` | one chat request with N images + a prompt; prints TTFT, total time and the answer start |

Never commit private data: host names, IP addresses, gateway URLs, keys, e-mail addresses, chat content.
