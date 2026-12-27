#!/usr/bin/env bash
# Take a new upstream Strata release into this fork, the same way every time (docs/manhattan/UPSTREAM_SYNC.md).
#   upstream-sync.sh check           fetch; what is new, and which files would conflict (changes no file)
#   upstream-sync.sh start [vX.Y.Z]  branch feature/upstream-vX.Y.Z from origin/develop and merge the tag (default: the newest)
#   upstream-sync.sh verify          after the merge commit: nothing of ours is lost; lists our lines that changed
#   upstream-sync.sh log             add the log entry of that merge; then replace each TODO
# Always a merge, never a rebase: our releases are tagged and the branches are protected.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
LOG=docs/manhattan/UPSTREAM_SYNC.md
die() { echo "upstream-sync: $*" >&2; exit 1; }
fetch() { git fetch -q upstream --tags && git fetch -q origin; }
newest() { git tag --merged upstream/main --list 'v[0-9]*' --sort=-v:refname | sed -n 1p; }
name() { git describe --tags --match 'v[0-9]*' "$1"; }
conflicts() { { git merge-tree --write-tree --name-only --no-messages "$1" "$2" || [ $? = 1 ]; } | sed 1d; }   # exit 1 = there are conflicts
both() { comm -12 <(git diff --name-only "$1" "$2" | sort) <(git diff --name-only "$1" "$3" | sort); }

find_merge() {   # sets M (merge commit), OURS, UP, BASE: our newest merge of an upstream commit
  local m p1 p2
  while read -r m p1 p2; do
    if git merge-base --is-ancestor "$p2" upstream/main; then M=$m OURS=$p1 UP=$p2 BASE=$(git merge-base "$p1" "$p2"); return; fi
  done < <(git rev-list --topo-order --merges --parents HEAD ^upstream/main)
  die "no merge of upstream on this branch"
}

changed_lines() {   # lines we had added that are not in the merged file
  local f
  while IFS= read -r f; do
    git diff "$BASE" "$OURS" -- "$f" | sed -n 's/^+\([^+].*\)/\1/p' |
      { grep -vxFf <(git show "$M:$f") || true; } | sed "s|^|$f: |"
  done < <(both "$BASE" "$OURS" "$UP" | grep -vx README.md)
}

case "${1:-}" in
  check)
    fetch; T=$(newest); B=$(git merge-base origin/develop upstream/main)
    echo "our base:  $(name "$B")"
    echo "newest:    $T ($(git log -1 --format='%h, %cs' "$T"))"
    echo "new:       $(git rev-list --count "$B..$T") commits; $(git rev-list --count "$T..upstream/main") more on upstream main without a release"
    [ "$B" != "$(git rev-parse "$T^{commit}")" ] || { echo "up to date"; exit 0; }
    echo "changed by both sides:"; both "$B" origin/develop "$T" | sed 's/^/  /'
    echo "would conflict:"; conflicts origin/develop "$T" | sed 's/^/  /'
    ;;
  start)
    fetch; T=${2:-$(newest)}
    git merge-base --is-ancestor "$T" upstream/main || die "$T is not an upstream release"
    ! git merge-base --is-ancestor "$T" origin/develop || die "$T is already in develop"
    [ -z "$(git status --porcelain --untracked-files=no)" ] || die "the working tree has changes; commit them first"
    git push -q origin upstream/main:refs/heads/upstream-main
    git switch -q --no-track -c "feature/upstream-$T" origin/develop
    git merge --no-ff --no-commit "$T" || [ -f "$(git rev-parse --git-dir)/MERGE_HEAD" ] || die "git merge did not start"
    git checkout -q HEAD -- README.md          # the landing page is ours; upstream's is kept beside it
    { git show HEAD:README.upstream.md | sed -n 1p | sed -E "s/tag v[0-9.]+[0-9]/tag $T/"; echo; git show "$T:README.md"; } >| README.upstream.md
    git add README.md README.upstream.md
    echo "to resolve by hand (keep our change, add upstream's beside it):"; git diff --name-only --diff-filter=U | sed 's/^/  /'
    echo "then: git add -u && git commit, upstream-sync.sh verify, upstream-sync.sh log"
    ;;
  verify)
    find_merge; bad=0
    echo "merge $(git rev-parse --short "$M"): $(name "$BASE") -> $(name "$UP")"
    if git grep -nE '^(<<<<<<<|>>>>>>>|\|\|\|\|\|\|\|) ' "$M" -- $(both "$BASE" "$OURS" "$UP"); then echo "FAIL: conflict marks left"; bad=1; fi
    while IFS= read -r f; do
      git cat-file -e "$M:$f" 2>/dev/null || { echo "FAIL: our file is gone: $f"; bad=1; }
    done < <(git diff --name-only --diff-filter=AM "$BASE" "$OURS")
    while IFS= read -r f; do
      [ "$f" = README.upstream.md ] || [ "$(git rev-parse "$M:$f")" = "$(git rev-parse "$OURS:$f")" ] || { echo "FAIL: only we changed it, but the merge altered it: $f"; bad=1; }
    done < <(comm -23 <(git diff --name-only --diff-filter=AM "$BASE" "$OURS" | sort) <(git diff --name-only "$BASE" "$UP" | sort))
    echo "our lines that changed (read each one):"; changed_lines | sed 's/^/  /'
    [ "$bad" = 0 ] && echo "verify: ok" || exit 1
    ;;
  log)
    find_merge; T=$(name "$UP"); F=$(name "$BASE")
    ! grep -q "^## $T\$" "$LOG" || die "$LOG already has $T"
    D=$(git log -1 --format=%cs "$M"); N=$(git rev-list --count "$BASE..$UP"); C=$(conflicts "$OURS" "$UP")
    row=$(mktemp); sec=$(mktemp); trap 'rm -f "$row" "$sec"' EXIT
    echo "| [$T](#$(echo "$T" | tr -d .)) | $D | $F | $N | $(echo "$C" | grep -c . || true) | \`$(git rev-parse --short=9 "$M")\` |" > "$row"
    {
      printf '\n## %s\n\n' "$T"
      echo "*$D · from $F (\`$(git rev-parse --short=9 "$BASE")\`) to $T (\`$(git rev-parse --short=9 "$UP")\`) · $N commits ·$(git diff --shortstat "$BASE" "$UP") · merge \`$(git rev-parse --short=9 "$M")\`*"
      printf '\n**What it brings us:** TODO\n\n**Conflicts:**\n\n| File | How it was resolved |\n|---|---|\n'
      echo "$C" | sed -n 's/..*/| `&` | TODO |/p'
      printf '\n**Our lines that changed:** %s\n' "$(changed_lines | grep -c . || true)"
      printf '\n**Tests:** TODO\n'
    } > "$sec"
    awk -v r="$row" -v s="$sec" '{print} /^<!-- rows -->/{while((getline l < r)>0) print l} /^<!-- entries -->/{while((getline l < s)>0) print l}' "$LOG" > "$row.new"
    cat "$row.new" > "$LOG"; rm -f "$row.new"
    echo "added $T to $LOG; replace each TODO"
    ;;
  *) echo "usage: upstream-sync.sh check | start [vX.Y.Z] | verify | log" >&2; exit 64 ;;
esac
