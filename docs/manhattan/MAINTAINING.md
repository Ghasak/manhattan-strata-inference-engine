# Maintaining Manhattan Strata

## 1. Where things live

| Branch / tag | Meaning |
|---|---|
| `main` | upstream Strata `main`, untouched (GitHub "Sync fork" or `git push origin upstream/main:main`) |
| `manhattan` | **the default branch**: an upstream release tag + this fork's commits, one commit per change |
| `manhattan-v<upstream>-r<N>` | a tested state that runs on the rig (e.g. `manhattan-v0.2.41-r1`) |

Remotes in a working copy: `origin` = this fork, `upstream` = `https://github.com/Niko1221/Strata.git`.

## 2. The workflow (one direction only)

```
 edit + commit on a workstation ──push──► GitHub (this fork) ──clone / fetch──► rig: build ► gate ► switch
```

1. Change code only in a working copy of this repository, never directly on the rig.
2. One commit per change, with what it does, why, and how it was measured. A speed change keeps an env kill switch
   that restores the old path, and is measured A/B in the same session (same card heat).
3. Push to `manhattan` (or a topic branch first, merged when it passed the gates).
4. On the rig: `git fetch && git checkout <commit or tag>`, build with `tools/manhattan/build-nc.sh <new dir>` into a
   new, never-reused build directory, run the gates (§4), then point the service at the new build.
5. When a state is good on the rig, tag it `manhattan-v<upstream>-r<N>` and push the tag.

Never commit private data: host names, IP addresses, gateway URLs, keys, e-mail addresses, chat content.

## 3. Taking in a new upstream release

```sh
git fetch upstream --tags
git checkout -b manhattan-v0.2.XX v0.2.XX        # the new upstream tag
git cherry-pick v0.2.41..manhattan               # this fork's commits, in order (resolve conflicts commit by commit)
tools/manhattan/build-nc.sh /tmp/try-0.2.XX      # build; then the gates in §4 on the rig
git branch -f manhattan manhattan-v0.2.XX && git push --force-with-lease origin manhattan
```

Before cherry-picking, check whether upstream already fixed a problem one of our commits fixes (drop that commit
then). `git push origin upstream/main:main` keeps this fork's `main` equal to upstream.

## 4. Gates before a build goes live

| Gate | Pass |
|---|---|
| `nc_unit_test` on one P100 and one V100 (`CUDA_VISIBLE_DEVICES=<one card>`) | `ALL UNIT TESTS: PASS` |
| Chat check: `--chat "What is the capital of France? Answer in one word." --reasoning none --temp 0 --gen 16` | `Paris` |
| Greedy text, new build vs the previous build (`--temp 0 --gen 256`) | same text (near-ties may flip at the end, see README §6) |
| Speed A/B vs the previous build, same session: drafter off greedy and MTP depth 2 at temp 1.0, plus `--bench --pp 7210,28302` | not slower |
| `python -m unittest serve.test_restore_reasoning` in `terminal/` (front-end changes) | OK |
| On the service: `/health` 200 from the new process, all experts in VRAM, parking line in the log, a text and a picture request, a 4-chat parking round trip | pass |
