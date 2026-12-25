#!/usr/bin/env bash
# usage: gate_ab.sh <base build> <cand build> <out dir> — I-021 lookup cost gate A/B at the live 1M settings.
# Base = a build without the gate (no lookup); cand = a build with it (lookup on by default behind the gate).
# Three prompts at MTP depth 2, temperature 1.0 / top_p 0.95, 384 tokens, alternating base / cand REPS times:
#   essay  — fresh text (little to copy: the gate must not lose)
#   code   — rewrite a 6,000-character Python file with one rename (much to copy)
#   edit   — change one function and reply with the full new function (some copy)
# Plus greedy text twice per build on the edit prompt (near-ties may flip run to run: compare base r1 vs r2).
# Run it inside rig_run.sh (it needs all six compute cards). env: REPS (default 4), RIG_ENV.
set -u
BASE=$1; CAND=$2; O=$3; mkdir -p "$O"
REPS=${REPS:-4}
source "${RIG_ENV:-/root/strata-router/src/manhattan-strata-inference-engine/tools/manhattan/rig.env}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$NC_VISIBLE
COMMON=(--model "$NC_MODEL" --gpu-ids "$NC_GPU_IDS" --ctx 1048576 --kv bf16 --vram-reserve-gb 0.375 --mmproj "$NC_MMPROJ"
        --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
        --cuda-graph 1 --split-blocks 6,12,18,25,33 --prefill-pipe 1 --decode-fast 1
        --mtp 1 --mtp-gguf "$NC_MTP" --mtp-adaptive 1 --mtp-sample 1 --mtp-depth 2 --mtp-draft-vocab "$NC_MODELS/draft-vocab-32k.ids")
SRC=/root/strata-router/src/manhattan-strata-inference-engine/terminal/serve/server.py
python3 - "$SRC" "$O" <<'PY'
import sys
src = open(sys.argv[1]).read()
o = sys.argv[2]
open(o + "/p_essay.txt", "w").write("Explain in detail, step by step, how a modern out-of-order CPU executes one instruction, covering fetch, decode, register renaming, scheduling, execution and retirement. Write at least 600 words.\n\n")
open(o + "/p_code.txt", "w").write("Here is a Python file. Rewrite it in full, unchanged except: rename every variable called `body` to `payload`. Output only the code.\n\n```python\n" + src[:6000] + "\n```\n")
part = src[6000:14000]
open(o + "/p_edit.txt", "w").write("Here is part of a Python file.\n\n```python\n" + part + "\n```\n\nPick the longest function in it. Add a short docstring and one logging line at its start. Reply with the full updated function only, every other line unchanged.\n")
PY
one() {   # side prompt tag extra-args... -> one line
  local side=$1 p=$2 tag=$3; shift 3
  local b=$BASE; [ "$side" = cand ] && b=$CAND
  local f="$O/${p}_${side}_${tag}"
  timeout 900 "$b/bin/strata-nemochonk" "${COMMON[@]}" "$@" --prompt "$(cat "$O/p_$p.txt")" > "$f.txt" 2> "$f.err"
  local rc=$?
  echo "$p $side $tag rc=$rc $(grep -h 'tg:' "$f.err" | sed -E 's/.*\(([0-9.]+) tok\/s\).*/tgs=\1/') $(grep -h 'MTP:' "$f.err" | tail -1 | sed -E 's/.*\(([0-9.]+)%, ([0-9.]+) tok\/step\).*/mtp=\1% \2tok\/step/') $(grep -h 'Lookup:' "$f.err" | tail -1 | sed -E 's/.*accepted=([0-9]+\/[0-9]+) \(([0-9.]+)%, ([0-9.]+) tok\/step\), gate turned down ([0-9]+).*/lookup=\1 \2% \3tok\/step down=\4/')" | tee -a "$O/gate_ab.txt"
}
echo "== gate_ab $(date -u +%FT%TZ) base=$(basename "$BASE") cand=$(basename "$CAND") reps=$REPS" | tee "$O/gate_ab.txt"
for r in $(seq 1 "$REPS"); do
  for p in essay code edit; do
    if [ $((r % 2)) = 1 ]; then order="base cand"; else order="cand base"; fi
    for side in $order; do one "$side" "$p" "r$r" --temp 1.0 --top-p 0.95 --min-p 0.005 --gen 384; done
  done
done
for r in 1 2; do for side in base cand; do one "$side" edit "greedy$r" --temp 0 --gen 256; done; done
same() { cmp -s "$1" "$2" && echo same || echo differs; }
echo "greedy edit text: base r1~r2 $(same "$O/edit_base_greedy1.txt" "$O/edit_base_greedy2.txt") | cand r1~base r1 $(same "$O/edit_cand_greedy1.txt" "$O/edit_base_greedy1.txt") | cand r2~base r2 $(same "$O/edit_cand_greedy2.txt" "$O/edit_base_greedy2.txt")" | tee -a "$O/gate_ab.txt"
python3 - "$O/gate_ab.txt" <<'PY' | tee -a "$O/gate_ab.txt"
import sys, re, statistics as st, collections
d = collections.defaultdict(list)
for ln in open(sys.argv[1]):
    m = re.match(r"(\w+) (base|cand) r\d+ rc=0 tgs=([0-9.]+)", ln)
    if m: d[(m.group(1), m.group(2))].append(float(m.group(3)))
for p in ("essay", "code", "edit"):
    b, c = d.get((p, "base"), []), d.get((p, "cand"), [])
    if b and c:
        mb, mc = st.median(b), st.median(c)
        print(f"{p}: base median {mb:.1f}  cand median {mc:.1f}  delta {100*(mc-mb)/mb:+.1f} %  (n={len(b)}/{len(c)}; base {b} cand {c})")
PY
echo "== done $(date -u +%FT%TZ)" | tee -a "$O/gate_ab.txt"
