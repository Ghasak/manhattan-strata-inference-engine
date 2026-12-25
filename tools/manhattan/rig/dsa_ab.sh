#!/usr/bin/env bash
# usage: dsa_ab.sh <base build> <cand build> <out dir> — DSA-01 deep-context decode A/B at the live 1M settings.
# 1. nc_unit_test of the candidate on one P100 + one V100; 2. NC_UT_DSA_DEC_BENCH kernel timing on both cards;
# 3. --bench with MTP depth 2 (greedy verify, deterministic prompt) at 703 / 113,112 / 400,000 tokens, order
#    base cand cand base; 4. one temperature-1.0 chat check of the candidate. Run inside rig_run.sh (all 6 cards).
set -u
BASE=$1; CAND=$2; O=$3; mkdir -p "$O"
source "${RIG_ENV:-/root/strata-router/src/manhattan-strata-inference-engine/tools/manhattan/rig.env}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for d in $NC_UNIT_CARDS; do
  CUDA_VISIBLE_DEVICES=$d timeout 900 "$CAND/bin/nc_unit_test" > "$O/unit_idx$d.txt" 2>&1
  echo "unit idx$d rc=$? $(grep -h 'DSA-01' "$O/unit_idx$d.txt") | $(tail -1 "$O/unit_idx$d.txt")" | tee -a "$O/dsa_ab.txt"
  CUDA_VISIBLE_DEVICES=$d NC_UT_DSA_DEC_BENCH=1 timeout 600 "$CAND/bin/nc_unit_test" > "$O/bench_idx$d.txt" 2>&1
  sed "s/^/idx$d /" "$O/bench_idx$d.txt" | grep BENCH | tee -a "$O/dsa_ab.txt"
done
export CUDA_VISIBLE_DEVICES=$NC_VISIBLE
COMMON=(--model "$NC_MODEL" --gpu-ids "$NC_GPU_IDS" --ctx 1048576 --kv bf16 --vram-reserve-gb 0.375 --mmproj "$NC_MMPROJ"
        --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
        --cuda-graph 1 --split-blocks 6,12,18,25,33 --prefill-pipe 1 --decode-fast 1
        --mtp 1 --mtp-gguf "$NC_MTP" --mtp-adaptive 1 --mtp-sample 1 --mtp-depth 2 --mtp-draft-vocab "$NC_MODELS/draft-vocab-32k.ids")
i=0
for side in base cand cand base; do
  i=$((i + 1)); b=$BASE; [ "$side" = cand ] && b=$CAND
  timeout 1800 "$b/bin/strata-nemochonk" "${COMMON[@]}" --bench --pp 703,113112,400000 --tg 256 --repeats 1 > "$O/b${i}_$side.out" 2> "$O/b${i}_$side.err"
  echo "bench $i $side rc=$? $(grep -E '^\| MTP' "$O/b${i}_$side.out" | awk -F'|' '{printf "pp%s: pp=%s tg=%s | ", $4+0, $6+0, $7+0}') $(grep -h 'MTP:' "$O/b${i}_$side.err" | tr '\n' ' ')" | tee -a "$O/dsa_ab.txt"
done
timeout 600 "$CAND/bin/strata-nemochonk" "${COMMON[@]}" --chat "What is the capital of France? Answer in one word." --reasoning none \
  --temp 1.0 --top-p 0.95 --min-p 0.005 --gen 16 > "$O/chat.txt" 2> "$O/chat.err"
echo "chat rc=$? [$(tr -d '\n' < "$O/chat.txt")]" | tee -a "$O/dsa_ab.txt"
python3 - "$O/dsa_ab.txt" <<'PY' | tee -a "$O/dsa_ab.txt"
import sys, re, statistics as st, collections
d = collections.defaultdict(list)
for ln in open(sys.argv[1]):
    m = re.match(r"bench \d+ (base|cand) rc=0 (.*)", ln)
    if not m: continue
    for pp, tg in re.findall(r"pp(\d+): pp=[0-9.]+ tg=([0-9.]+)", m.group(2)):
        d[(int(pp), m.group(1))].append(float(tg))
for pp in sorted({k[0] for k in d}):
    b, c = d.get((pp, "base"), []), d.get((pp, "cand"), [])
    if b and c:
        mb, mc = st.mean(b), st.mean(c)
        print(f"decode at {pp} tokens (MTP2 greedy): base {mb:.2f}  cand {mc:.2f}  delta {100*(mc-mb)/mb:+.1f} %  (base {b} cand {c})")
PY
