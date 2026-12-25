#!/usr/bin/env bash
# usage: pp_multi.sh <out-dir> <pps> <reps> <cool-C> name:bin:ENV[,ENV2] ...   (arms; order A B C .. then reversed, per rep pair)
# Prefill-only bench, same flags as ab-nc.sh (+ --mtp-draft-vocab); cool-down to <= cool-C (max 180 s) before each run.
set -u
OUT=$1; PPS=$2; REPS=$3; COOL=$4; shift 4
ARMS=("$@")
mkdir -p "$OUT"; source /root/strata-router/src/manhattan-strata-inference-engine/tools/manhattan/rig.env
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$NC_VISIBLE
COMMON=(--model "$NC_MODEL" --gpu-ids "$NC_GPU_IDS" --ctx 262144 --kv bf16 --vram-reserve-gb 0.375 --mmproj "$NC_MMPROJ"
        --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
        --cuda-graph 1 --prefill-pipe 1 --decode-fast 1 --split-blocks "$NC_SPLIT"
        --mtp 1 --mtp-gguf "$NC_MTP" --mtp-adaptive 1 --mtp-sample 1 --mtp-depth 2 --mtp-draft-vocab "$NC_MODELS/draft-vocab-32k.ids")
tmax() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader -i 0,1,2,3,4,5 | sort -n | tail -1; }
cool() { for i in $(seq 1 36); do [ "$(tmax)" -le "$COOL" ] && break; sleep 5; done; }
n=${#ARMS[@]}
for r in $(seq 1 "$REPS"); do
  idx=$(seq 0 $((n - 1))); [ $((r % 2)) -eq 0 ] && idx=$(seq $((n - 1)) -1 0)
  for i in $idx; do
    IFS=: read -r name bin envs <<< "${ARMS[$i]}"
    cool; t0=$(tmax)
    env ${envs//,/ } timeout 1500 "$bin/bin/strata-nemochonk" "${COMMON[@]}" --bench --pp "$PPS" --tg 16 --repeats 1 > "$OUT/${name}_r$r.out" 2> "$OUT/${name}_r$r.err"
    echo "pp $name r$r $(grep -oE '\| MTP \| [0-9]+ \| [0-9]+ \| [0-9]+ \| [0-9.]+' "$OUT/${name}_r$r.out" | awk -F'|' '{printf "pp%s=%s ", $4+0, $6+0}') startT=${t0}C endT=$(tmax)C" | tee -a "$OUT/pp.txt"
  done
done
