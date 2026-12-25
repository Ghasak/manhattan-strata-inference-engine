#!/usr/bin/env bash
# Server gate: bench the live engine on :8091, then the candidate profile on :18091 (bench, text, picture, 4-chat parking),
# then the live engine back. usage (on the rig): gate.sh <gate-dir containing bench/ and cand.json>
# bench/ = bench.py, load01_smoke.py, park4_test.py (copy from the previous gate dir). Writes base.*, cand.*, smoke_*, park4.txt.
set -u
G=${1:?gate dir}; cd "$G"
PY=/root/strata-router/.venv-v0241/bin/python
CLONE=/root/strata-router/src/manhattan-strata-inference-engine
LIVE_JSON=$(readlink -f /root/strata-router/active-nemochonk.json)
LIVE_LOG=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['log'])" "$LIVE_JSON")
restore() {
  systemctl stop nemo-test 2>/dev/null; systemctl reset-failed nemo-test 2>/dev/null
  systemctl start strata-nemochonk
  for i in $(seq 1 60); do c=$(curl -s -o /dev/null -w %{http_code} localhost:8091/health); [ "$c" = 200 ] && break; sleep 3; done
  echo "LIVE back: health $c pid $(systemctl show -p MainPID --value strata-nemochonk) dm-image $(systemctl is-active dm-image)"
}
trap restore EXIT
echo "== A: base v0.0.1 on :8091 ($(date +%T))"
python3 bench/bench.py --base-url http://127.0.0.1:8091 --model claude-opus-4-8 --plan short:3,32k:2,128k:1 --log "$LIVE_LOG" --arm BASE --out $G/base > $G/base.jsonl 2> $G/base.err
echo "bench base rc=$?"; tail -12 $G/base.err
echo "== B: stop live, start candidate on :18091 ($(date +%T))"
systemctl stop strata-nemochonk; sleep 3
systemd-run --unit=nemo-test --property=WorkingDirectory=$CLONE/terminal --setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID --setenv=PYTHONPATH=$CLONE/terminal \
  $PY -m serve.server --engine strata --config $G/cand.json --port 18091
ok=0; for i in $(seq 1 120); do h=$(curl -s localhost:18091/health); echo "$h" | grep -q '"loaded": true' && { ok=1; break; }; sleep 3; done
echo "candidate loaded=$ok pid $(systemctl show -p MainPID --value nemo-test) $(date +%T)"; [ $ok = 1 ] || exit 1
echo "== C: bench candidate"
python3 bench/bench.py --base-url http://127.0.0.1:18091 --model claude-opus-4-8 --plan short:3,32k:2,128k:1 --log $G/cand.log --arm CAND --out $G/cand > $G/cand.jsonl 2> $G/cand.err
echo "bench cand rc=$?"; tail -12 $G/cand.err
echo "== D: smokes"
python3 bench/load01_smoke.py text --base-url http://127.0.0.1:18091 --out $G/smoke_text.json > $G/smoke_text.out 2>&1; echo "text rc=$? $(tail -2 $G/smoke_text.out | tr '\n' ' ')"
python3 bench/load01_smoke.py picture --base-url http://127.0.0.1:18091 --out $G/smoke_pic.json --png-out $G/smoke_pic.png > $G/smoke_pic.out 2>&1; echo "picture rc=$? $(tail -2 $G/smoke_pic.out | tr '\n' ' ')"
echo "== D2: big pictures (a real 2000 x 1400 screenshot: 1 image, then 4 different crops, then the same 4 again)"
if [ -f "$G/big1.png" ]; then
  $PY - "$G" <<'PYX'
import sys
from PIL import Image
g = sys.argv[1]; im = Image.open(g + "/big1.png").convert("RGB"); w, h = im.size
for i, (a, b) in enumerate([(11, 7), (23, 13), (51, 29), (77, 41)]):
    im.crop((a, b, w - b, h - a)).save(f"{g}/big_c{i}.png")
PYX
  for t in "1 $G/big1.png" "4 $G/big_c0.png,$G/big_c1.png,$G/big_c2.png,$G/big_c3.png" "4 $G/big_c0.png,$G/big_c1.png,$G/big_c2.png,$G/big_c3.png"; do
    set -- $t; echo "big images=$1: $(timeout 600 $PY $(dirname "$0")/img_req.py 18091 $1 $2 300 2>&1 | head -1)"
  done
else
  echo "skip: put a real screenshot at $G/big1.png"
fi
echo "== E: 4-chat parking"
python3 bench/park4_test.py --base-url http://127.0.0.1:18091 --model claude-opus-4-8 --log $G/cand.log > $G/park4.txt 2>&1; echo "park4 rc=$?"; tail -8 $G/park4.txt
echo "== F: candidate log checks"
grep -E "MTP draft head|experts|conversation cache|parking" $G/cand.log | head -6
echo "errors: $(grep -ciE 'error|cuda.*fail|out of memory|traceback' $G/cand.log)"
nvidia-smi --query-gpu=index,memory.used,temperature.gpu --format=csv,noheader
