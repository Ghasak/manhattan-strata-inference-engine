#!/usr/bin/env bash
# usage on CT104: rig_run.sh <command...>  — idle-check + stop the live unit, run the command, always restart the live unit.
# Restore first kills every leftover test engine (exe under /models-sas/test-builds or a non-live build dir) and waits for
# the compute cards to be empty, then starts the live unit and checks it loaded all experts into VRAM (restarts once if not).
set -u
LIVE_JSON=$(readlink -f /root/strata-router/active-nemochonk.json)
LOG=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['log'])" "$LIVE_JSON")
for i in $(seq 1 40); do age=$(( $(date +%s) - $(stat -c %Y "$LOG") )); [ "$age" -ge 120 ] && break; echo "live active ${age}s ago; waiting"; sleep 30; done
kill_tests() {
  for p in /proc/[0-9]*; do
    exe=$(readlink "$p/exe" 2>/dev/null) || continue
    case "$exe" in */bin/strata-nemochonk|*/bin/nc_unit_test) [ "${p#/proc/}" != "$$" ] && kill -9 "${p#/proc/}" 2>/dev/null;; esac
  done
  for i in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3,4,5 | sort -n | tail -1); [ "$u" -lt 600 ] && break; sleep 2; done
}
start_live() {
  systemctl start strata-nemochonk
  for i in $(seq 1 60); do c=$(curl -s -o /dev/null -w %{http_code} localhost:8091/health); [ "$c" = 200 ] && break; sleep 3; done
  echo "$c"
}
restore() {
  trap - EXIT INT TERM
  kill_tests
  c=$(start_live)
  if ! grep "Total VRAM experts" "$LOG" | tail -1 | grep -q "100.0%"; then
    echo "live loaded with experts outside VRAM; restarting once"; systemctl stop strata-nemochonk; kill_tests; c=$(start_live)
  fi
  echo "LIVE back $(date +%T): health $c pid $(systemctl show -p MainPID --value strata-nemochonk) $(grep 'Total VRAM experts' "$LOG" | tail -1 | grep -oE '[0-9]+/[0-9]+ \([0-9.]+%')"
}
trap restore EXIT INT TERM
systemctl stop strata-nemochonk; sleep 3
"$@"
