# Branching model (git-flow) — the rules of this fork

This fork follows Vincent Driessen's model, ["A successful Git branching model"](https://nvie.com/posts/a-successful-git-branching-model/),
with one extra branch for the upstream mirror. The rules below are enforced (see *Enforcement*).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig3-gitflow-dark.svg">
  <img src="figures/fig3-gitflow-light.svg" alt="Figure 3: branching model of this fork" width="100%">
</picture>

## Branches

| Branch | Lives | Created from | Merges into | What goes in |
|---|---|---|---|---|
| `master` | forever (default branch) | — | — | **only** release and hotfix merges; every merge commit is tagged `manhattan-vX.Y.Z` (from v0.1.0; `v0.0.1` kept); the rig runs tags from here |
| `develop` | forever | `master` | `release/*` | the next release: merged features |
| `feature/<name>` | until merged | `develop` | `develop` | one idea or change (an `I-…` from [IDEAS.md](IDEAS.md)); lowercase name, e.g. `feature/dsa-indexer-long-prompt` |
| `release/vX.Y.Z` | until merged | `develop` | `master` **and** `develop` | version bump, [RELEASES.md](RELEASES.md) entry, figures, small fixes only — no new features |
| `hotfix/vX.Y.Z` | until merged | `master` | `master` **and** `develop` | an urgent fix for the running release (PATCH bump) |
| `upstream-main` | forever | upstream | — | an exact mirror of `Niko1221/Strata` `main`; never committed to |

All merges into `master` and `develop` go through a pull request with a merge commit (no squash, no rebase), so every
feature and release stays visible in the history, as in the model.

## Enforcement

| Where | Rule |
|---|---|
| GitHub ruleset on `master` and `develop` | changes only by pull request · required check **`gitflow-guard`** · no force push · no deletion |
| GitHub ruleset on tags `v*` and `manhattan-v*` | release tags cannot be moved or deleted |
| Workflow `.github/workflows/manhattan-gitflow.yml` (job `gitflow-guard`) | runs `tools/gitflow/check.sh pr <head> <base>`: branch names follow the table; only `release/*` / `hotfix/*` into `master`; only `feature/*`, `release/*`, `hotfix/*` into `develop`; a release or hotfix must match `MANHATTAN_VERSION` and have its row + section in `RELEASES.md` |
| The same check, for `feature/upstream-vX.Y.Z` | [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) must have a finished `## vX.Y.Z` entry (no `TODO`) |
| Local hook `tools/gitflow/hooks/pre-commit` | no direct commits on `master`, `develop` or `upstream-main`; branch names follow the table |
| Upstream workflows (`.github/workflows/*` from Strata) | disabled in this repository's settings, so they never run here; the files stay unchanged for clean upstream merges |

Set up a new working copy once:

```sh
git clone https://github.com/Ghasak/manhattan-strata-inference-engine.git && cd manhattan-strata-inference-engine
git remote add upstream https://github.com/Niko1221/Strata.git
git config core.hooksPath tools/gitflow/hooks
bash tools/gitflow/test_check.sh        # the rules' self-test
```

## Day to day

```sh
# a feature
git checkout develop && git pull
git checkout -b feature/<name>
# … commit (one change per commit; speed changes keep an env kill switch) …
git push -u origin feature/<name>
gh pr create --base develop --title "<what>" --body "<idea ID, measurement>"
gh pr merge --merge --delete-branch                  # after gitflow-guard passes

# a release
git checkout develop && git pull && git checkout -b release/vX.Y.Z
# MANHATTAN_VERSION + docs/manhattan/RELEASES.md row and section (+ figures), commit, push
gh pr create --base master  --head release/vX.Y.Z --title "Release vX.Y.Z"
gh pr merge --merge                                   # then tag the merge commit on master:
git checkout master && git pull && git tag -a manhattan-vX.Y.Z -m "Manhattan vX.Y.Z" && git push origin manhattan-vX.Y.Z
gh release create manhattan-vX.Y.Z --notes-file <notes>
gh pr create --base develop --head release/vX.Y.Z --title "Back-merge release vX.Y.Z" && gh pr merge --merge --delete-branch

# a hotfix: the same as a release, but branch from master: git checkout -b hotfix/vX.Y.Z master
```

## The upstream mirror

```sh
git fetch upstream --tags
git push origin upstream/main:upstream-main          # mirror only, never a pull request
```

Taking a new upstream release into our code is a feature: see [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md).

> **Tag names.** The fork carries upstream's own tags `v0.1.0` … `v0.2.49`. Our release numbers start again at 0.x, so
> from v0.1.0 our release tags use the prefix `manhattan-` (`manhattan-v0.1.0`); `v0.0.1` did not collide and stays.
> `MANHATTAN_VERSION` holds the plain number (`0.1.0`).
