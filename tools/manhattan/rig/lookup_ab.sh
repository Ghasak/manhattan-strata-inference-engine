#!/usr/bin/env bash
# usage: lookup_ab.sh <build dir> <out dir> — MTP depth 2 alone vs MTP depth 2 + --lookup 3 (suffix lookup drafts first), temp 1.0, on a fresh essay and on a code-edit prompt.
set -u
B=$1; O=$2; mkdir -p "$O"
source /root/strata-router/src/manhattan-strata-inference-engine/tools/manhattan/rig.env
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$NC_VISIBLE
COMMON=(--model "$NC_MODEL" --gpu-ids "$NC_GPU_IDS" --ctx 262144 --kv bf16 --vram-reserve-gb 0.375 --mmproj "$NC_MMPROJ"
        --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
        --cuda-graph 1 --prefill-pipe 1 --decode-fast 1 --split-blocks "$NC_SPLIT"
        --mtp 1 --mtp-gguf "$NC_MTP" --mtp-adaptive 1 --mtp-sample 1 --mtp-depth 2 --mtp-draft-vocab "$NC_MODELS/draft-vocab-32k.ids"
        --temp 1.0 --top-p 0.95 --min-p 0.005 --gen 256)
ESSAY="Explain in detail, step by step, how a modern out-of-order CPU executes one instruction, covering fetch, decode, register renaming, scheduling, execution and retirement. Write at least 600 words.

"
CODE=$(python3 - <<'PY'
src = open("/root/strata-router/src/manhattan-strata-inference-engine/terminal/serve/server.py").read()[:6000]
print("Here is a Python file. Rewrite it in full, unchanged except: rename every variable called `body` to `payload`. Output only the code.\n\n```python\n" + src + "\n```\n")
PY
)
for r in 1 2; do
  for p in essay code; do
    for arm in mtp lookup; do
      [ $p = essay ] && PR="$ESSAY" || PR="$CODE"
      extra=(); [ $arm = lookup ] && extra=(--lookup 3)
      timeout 600 "$B/bin/strata-nemochonk" "${COMMON[@]}" "${extra[@]}" --prompt "$PR" > "$O/${p}_${arm}_r$r.txt" 2> "$O/${p}_${arm}_r$r.err"
      echo "$p $arm r$r $(grep -h 'tg:' "$O/${p}_${arm}_r$r.err" | sed -E 's/.*\(([0-9.]+) tok\/s\).*/\1 tok\/s/') $(grep -h 'MTP:' "$O/${p}_${arm}_r$r.err" | tail -1 | sed -E 's/.*\(([0-9.]+%), ([0-9.]+) tok\/step\).*/\1 \2 tok\/step/')" | tee -a "$O/lookup.txt"
    done
  done
done
