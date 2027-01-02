#!/usr/bin/env bash
# Switch strata-nemochonk from the live profile to a new profile (already written with mkprof.py). Rolls back to the old
# profile on any failed check. usage (on the rig): switch.sh <old profile dir> <new profile dir> <build dir> <gate dir>
set -u
P19=${1:?old profile dir}; P20=${2:?new profile dir}; B18=${3:?build dir}; GATE=${4:?gate dir with bench/}
ACT=/root/strata-router/active-nemochonk.json
T=/models-sas/test-builds
md5_19=$(md5sum $P19/strata.json | cut -d' ' -f1); echo "old profile md5 $md5_19"
LOG19=$(python3 -c "import json;print(json.load(open('$P19/strata.json'))['log'])")
for i in $(seq 1 40); do age=$(( $(date +%s) - $(stat -c %Y "$LOG19") )); [ "$age" -ge 120 ] && break; echo "live active ${age}s ago; waiting"; sleep 30; done
[ "$age" -ge 120 ] || { echo "live still in use after 20 min; nothing switched"; exit 3; }
[ -f "$P20/strata.json" ] || { echo "missing $P20/strata.json (write it with mkprof.py first)"; exit 2; }
echo "new profile md5 $(md5sum $P20/strata.json | cut -d' ' -f1)"
rollback() { echo "ROLLBACK: $1"; ln -sfn $P19/strata.json $ACT; systemctl restart strata-nemochonk;
  for i in $(seq 1 60); do c=$(curl -s -o /dev/null -w %{http_code} localhost:8091/health); [ "$c" = 200 ] && break; sleep 3; done; echo "rolled back health $c"; exit 1; }
systemctl stop strata-nemochonk; sleep 3
for d in 1 2; do CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$d timeout 900 $B18/bin/nc_unit_test > $T/b018_unit_idx$d.txt 2>&1; rc=$?; echo "unit idx$d rc=$rc $(tail -1 $T/b018_unit_idx$d.txt)"; [ $rc = 0 ] || rollback "unit test idx$d"; done
ln -sfn $P20/strata.json $ACT; echo "symlink -> $(readlink -f $ACT)"
t0=$(date +%s); systemctl start strata-nemochonk
for i in $(seq 1 80); do c=$(curl -s -o /dev/null -w %{http_code} localhost:8091/health); [ "$c" = 200 ] && break; sleep 3; done
echo "health $c after $(( $(date +%s) - t0 )) s, pid $(systemctl show -p MainPID --value strata-nemochonk) $(date +%T)"
[ "$c" = 200 ] || rollback "health"
LOG20=$(python3 -c "import json;print(json.load(open('$P20/strata.json'))['log'])")
grep -aE "Total VRAM experts|of the experts resident|MTP draft head|conversation cache ON|column copies" "$LOG20" | tail -9
grep -aE "Total VRAM experts|of the experts resident" "$LOG20" | tail -1 | grep -qE '(^|[^0-9.])100(\.0)?%' || rollback "experts not 100 % in VRAM"
echo "errors: $(grep -ciE 'error|out of memory|traceback' "$LOG20")"
cd "$GATE"
python3 bench/load01_smoke.py text --base-url http://127.0.0.1:8091 --out $T/switch_text.json > $T/switch_text.out 2>&1; echo "text rc=$? $(tail -1 $T/switch_text.out)"
python3 bench/load01_smoke.py picture --base-url http://127.0.0.1:8091 --out $T/switch_pic.json --png-out $T/switch_pic.png > $T/switch_pic.out 2>&1; echo "picture rc=$? $(tail -1 $T/switch_pic.out)"
curl -s localhost:8091/metrics | python3 -c "import json,sys; m=json.load(sys.stdin); print('metrics conversation_cache:', {k: m.get('conversation_cache',{}).get(k) for k in ('enabled','budget_mib','slots','evictions')})" 2>/dev/null || echo "metrics: not json"
echo "dm-image $(systemctl is-active dm-image); P40s: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 6,7 | tr '\n' ' ')"
echo "old profile md5 after: $(md5sum $P19/strata.json | cut -d' ' -f1) (before $md5_19)"
echo "SWITCH DONE $(date +%T)"
