#!/usr/bin/env bash
# Self-test of tools/gitflow/check.sh (branch names + merge directions; release checks use the real tracker files).
set -uo pipefail
C="$(git rev-parse --show-toplevel)/tools/gitflow/check.sh"
V="v$(tr -d '[:space:]' < "$(git rev-parse --show-toplevel)/MANHATTAN_VERSION")"
pass=0; bad=0
expect() {   # expect ok|fail <args...>
  local want=$1; shift
  if bash "$C" "$@" >/dev/null 2>&1; then got=ok; else got=fail; fi
  if [ "$got" = "$want" ]; then pass=$((pass + 1)); else bad=$((bad + 1)); echo "WRONG: check.sh $* -> $got (want $want)"; fi
}
expect ok   branch master;            expect ok   branch develop;          expect ok   branch upstream-main
expect ok   branch feature/p100-gemv; expect ok   branch release/v0.0.1;   expect ok   branch hotfix/v1.2.3
expect fail branch main;              expect fail branch feature/Bad_Name; expect fail branch release/0.0.1
expect fail branch release/v01.0.0;   expect fail branch foo/bar;          expect fail branch feature/
expect ok   pr feature/x develop;     expect fail pr feature/x master;     expect fail pr develop master
expect ok   pr "release/$V" master;   expect ok   pr "release/$V" develop; expect ok   pr "hotfix/$V" master
expect fail pr release/v9.9.9 master; expect fail pr feature/x upstream-main; expect ok pr feature/y feature/x
expect ok   pr feature/upstream-v0.2.44 develop; expect fail pr feature/upstream-v9.9.9 develop
expect fail pr master develop;        expect fail pr feature/x main
echo "gitflow self-test: $pass passed, $bad wrong"
[ "$bad" -eq 0 ]
