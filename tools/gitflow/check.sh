#!/usr/bin/env bash
# git-flow rules of this fork (docs/manhattan/BRANCHING.md). One script, used by the local pre-commit hook and by the
# manhattan-gitflow GitHub workflow (required check "gitflow-guard" on master and develop).
#   check.sh branch <name>          the name follows the model
#   check.sh pr <head> <base>       a pull request <head> -> <base> is allowed (release checks included)
#   check.sh commit                 a local commit on the current branch is allowed (pre-commit hook)
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
VERSION_FILE="$ROOT/MANHATTAN_VERSION"
RELEASES="$ROOT/docs/manhattan/RELEASES.md"
SEMVER='v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)'
fail() { echo "gitflow: $*" >&2; exit 1; }

branch_ok() {
  [[ "$1" =~ ^(master|develop|upstream-main)$ ]] && return 0
  [[ "$1" =~ ^feature/[a-z0-9][a-z0-9._-]*$ ]] && return 0
  [[ "$1" =~ ^(release|hotfix)/$SEMVER$ ]] && return 0
  return 1
}

release_ready() {   # $1 = vX.Y.Z: MANHATTAN_VERSION and the release tracker must name it
  local v=$1 re=${1//./\\.}
  [ -f "$VERSION_FILE" ] || fail "MANHATTAN_VERSION is missing"
  [ "v$(tr -d '[:space:]' < "$VERSION_FILE")" = "$v" ] || fail "MANHATTAN_VERSION ($(cat "$VERSION_FILE")) does not match $v"
  grep -qE "^## $re( |$)" "$RELEASES" || fail "docs/manhattan/RELEASES.md has no '## $v' section"
  grep -qE "^\| \[?$re\]?[ (|]" "$RELEASES" || fail "docs/manhattan/RELEASES.md tracker table has no row for $v"
}

sync_logged() {   # $1 = upstream tag: the sync log has a finished entry
  local log="$ROOT/docs/manhattan/UPSTREAM_SYNC.md"
  grep -qxF "## $1" "$log" || fail "docs/manhattan/UPSTREAM_SYNC.md has no '## $1' entry (tools/manhattan/upstream-sync.sh log)"
  ! sed -n '/^<!-- entries -->/,$p' "$log" | grep -q TODO || fail "docs/manhattan/UPSTREAM_SYNC.md still has a TODO"
}

case "${1:-}" in
  branch)
    branch_ok "${2:?branch name}" || fail "'$2' is not a git-flow name: master | develop | upstream-main | feature/<name> | release/vX.Y.Z | hotfix/vX.Y.Z"
    ;;
  pr)
    head=${2:?head branch}; base=${3:?base branch}
    branch_ok "$head" || fail "head '$head' is not a git-flow name"
    case "$base" in
      master)
        [[ "$head" =~ ^(release|hotfix)/($SEMVER)$ ]] || fail "only release/vX.Y.Z or hotfix/vX.Y.Z may merge into master (got '$head')"
        release_ready "${BASH_REMATCH[2]}"
        ;;
      develop)
        [[ "$head" =~ ^(feature/|release/|hotfix/) ]] || fail "only feature/*, release/* or hotfix/* may merge into develop (got '$head')"
        if [[ "$head" =~ ^(release|hotfix)/($SEMVER)$ ]]; then release_ready "${BASH_REMATCH[2]}"; fi
        if [[ "$head" =~ ^feature/upstream-(v[0-9.]+)$ ]]; then sync_logged "${BASH_REMATCH[1]}"; fi
        ;;
      upstream-main)
        fail "upstream-main mirrors Niko1221/Strata main; update it with 'git push origin upstream/main:upstream-main', never by pull request"
        ;;
      feature/*|release/*|hotfix/*) : ;;   # work inside a topic branch: allowed
      *) fail "base '$base' is not a git-flow branch" ;;
    esac
    ;;
  commit)
    b=$(git symbolic-ref --short -q HEAD || echo DETACHED)
    if [[ "$b" =~ ^(master|develop|upstream-main)$ ]] && [ ! -f "$(git rev-parse --git-dir)/MERGE_HEAD" ]; then
      fail "no direct commits on '$b': start a branch (git checkout -b feature/<name> develop) and open a pull request"
    fi
    [ "$b" = DETACHED ] || branch_ok "$b" || fail "branch '$b' is not a git-flow name (feature/<name>, release/vX.Y.Z, hotfix/vX.Y.Z)"
    ;;
  *) echo "usage: check.sh branch <name> | pr <head> <base> | commit" >&2; exit 64 ;;
esac
echo "gitflow: ok"
