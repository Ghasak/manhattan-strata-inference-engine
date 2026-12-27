#!/usr/bin/env bash
# Self-test of upstream-sync.sh on throwaway repositories: a clean sync passes, a sync that loses our file fails.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)/upstream-sync.sh; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t GIT_CONFIG_GLOBAL=/dev/null
ok() { echo "ok: $1"; }; no() { echo "WRONG: $1" >&2; exit 1; }
git init -q -b main "$W/up"; cd "$W/up"
printf 'a\nb\nc\n' > code; echo up1 > README.md; git add .; git commit -qm 1; git tag v0.2.9
git clone -q --bare "$W/up" "$W/origin.git"; git clone -q "$W/origin.git" "$W/fork"; cd "$W/fork"; git remote add upstream "$W/up"
git switch -q -c develop; mkdir -p docs/manhattan; printf '<!-- rows -->\n\n<!-- entries -->\n' > docs/manhattan/UPSTREAM_SYNC.md
echo ours > README.md; printf '> upstream page, tag v0.2.9.\n\nup1\n' > README.upstream.md; printf 'a\nOURS\nc\n' > code; echo x > our_file
git add .; git commit -qm ours; git push -q origin develop
cd "$W/up"; printf 'a\nTHEIRS\nc\n' > code; echo up2 > README.md; git commit -qam 2; git tag v0.2.10; cd "$W/fork"
out=$("$S" check); grep -q 'newest:    v0.2.10' <<<"$out" && grep -A9 'would conflict' <<<"$out" | grep -q code || no check; ok check
"$S" start >/dev/null 2>&1; [ "$(cat README.md)" = ours ] && grep -q 'tag v0.2.10' README.upstream.md && grep -q up2 README.upstream.md || no start; ok start
printf 'a\nOURS\nTHEIRS\nc\n' > code; git add -u; git commit -qm merge
"$S" verify | grep -q 'verify: ok' || no verify; ok verify
"$S" log >/dev/null; grep -q '^## v0.2.10$' docs/manhattan/UPSTREAM_SYNC.md && grep -q '| `code` | TODO |' docs/manhattan/UPSTREAM_SYNC.md || no log; ok log
! "$S" log >/dev/null 2>&1 || no "second log entry refused"; ok "second log entry refused"
git checkout -q -- docs; git rm -q our_file; git commit -q --amend -m merge
! "$S" verify >/dev/null 2>&1 || no "lost file caught"; ok "lost file caught"
