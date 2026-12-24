#!/usr/bin/env bash
# Same-session A/B of two strata-nemochonk builds on the rig (the gate of docs/manhattan/MAINTAINING.md §4, CLI part).
# usage: tools/manhattan/ab-nc.sh <base-build-dir> <cand-build-dir> <out-dir> [-- extra engine args for BOTH]
#   env: RIG_ENV (default tools/manhattan/rig.env), REPS (default 3), LONG=1 (also bench a 113k prompt),
#        CAND_ENV / BASE_ENV ("K=V K2=V2" extra environment for one side, e.g. CAND_ENV="STRATA_X=1"),
#        CAND_ARGS / BASE_ARGS (extra engine flags for one side, e.g. CAND_ARGS="--mtp-draft-vocab 32768")
# Runs: nc_unit_test of the candidate on one P100 + one V100, a one-word chat check, greedy text twice per build, decode
# A/B (MTP off greedy; MTP depth 2 at temperature 1.0) alternating base/cand REPS times, prefill bench (7k, 28k[, 113k]).
# Prints a summary with medians; full logs in <out-dir>. Uses only the compute cards listed in the rig file.
set -uo pipefail
BASE=${1:?base build dir}; CAND=${2:?candidate build dir}; OUT=${3:?out dir}; shift 3
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck source=/dev/null
source "${RIG_ENV:-$ROOT/tools/manhattan/rig.env}"
REPS=${REPS:-3}
mkdir -p "$OUT"
BB="$BASE/bin/strata-nemochonk"; CB="$CAND/bin/strata-nemochonk"
[ -x "$BB" ] && [ -x "$CB" ] || { echo "missing binary: $BB or $CB" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
COMMON=(--model "$NC_MODEL" --gpu-ids "$NC_GPU_IDS" --ctx 262144 --kv bf16 --vram-reserve-gb 0.375 --mmproj "$NC_MMPROJ"
        --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
        --cuda-graph 1 --prefill-pipe 1 --decode-fast 1 --split-blocks "$NC_SPLIT" "${EXTRA[@]}")
MTP=(--mtp 1 --mtp-gguf "$NC_MTP" --mtp-adaptive 1 --mtp-sample 1 --mtp-depth 2)
PROMPT="Explain in detail, step by step, how a modern out-of-order CPU executes one instruction, covering fetch, decode, register renaming, scheduling, execution and retirement. Write at least 600 words.

"
side_env() { [ "$1" = cand ] && echo "${CAND_ENV:-}" || echo "${BASE_ENV:-}"; }
side_args() { [ "$1" = cand ] && echo "${CAND_ARGS:-}" || echo "${BASE_ARGS:-}"; }
bin_of() { [ "$1" = cand ] && echo "$CB" || echo "$BB"; }

echo "== ab-nc $(date -u +%FT%TZ)  base=$(basename "$BASE")  cand=$(basename "$CAND")  extra=[${EXTRA[*]}] cand_env=[${CAND_ENV:-}] base_env=[${BASE_ENV:-}] cand_args=[${CAND_ARGS:-}] base_args=[${BASE_ARGS:-}]" | tee "$OUT/summary.txt"
for d in $NC_UNIT_CARDS; do
  CUDA_VISIBLE_DEVICES=$d timeout 900 "$CAND/bin/nc_unit_test" > "$OUT/unit_idx$d.txt" 2>&1
  echo "unit idx$d rc=$? $(tail -1 "$OUT/unit_idx$d.txt")" | tee -a "$OUT/summary.txt"
done
export CUDA_VISIBLE_DEVICES=$NC_VISIBLE
env $(side_env cand) timeout 600 "$CB" "${COMMON[@]}" "${MTP[@]}" $(side_args cand) --chat "What is the capital of France? Answer in one word." \
  --reasoning none --temp 0 --gen 16 > "$OUT/paris.txt" 2> "$OUT/paris.err"
echo "paris rc=$? [$(tr -d '\n' < "$OUT/paris.txt")]" | tee -a "$OUT/summary.txt"

run() {   # side mode smp rep -> prints "tok/s steps" line, keeps logs
  local side=$1 mode=$2 smp=$3 rep=$4 o="$OUT/m_$1_$2_$3_r$4" ma=() sa=(--temp 0)
  [ "$mode" = mtp2 ] && ma=("${MTP[@]}")
  [ "$smp" = t10 ] && sa=(--temp 1.0 --top-p 0.95 --min-p 0.005)
  env $(side_env "$side") timeout 600 "$(bin_of "$side")" "${COMMON[@]}" "${ma[@]}" $(side_args "$side") "${sa[@]}" --gen 256 --prompt "$PROMPT" > "$o.txt" 2> "$o.err"
  grep -h 'tg:' "$o.err" | sed -E 's/.*tg: ([0-9]+) tok in ([0-9.]+)s \(([0-9.]+) tok\/s\).*/\3 \1 \2/'
}
for mode_smp in "mtp0 greedy" "mtp2 t10"; do
  set -- $mode_smp
  for r in $(seq 1 "$REPS"); do
    for side in base cand; do
      v=$(run "$side" "$1" "$2" "$r"); acc=$(grep -h 'MTP:' "$OUT/m_${side}_$1_$2_r$r.err" | sed -E 's/.*\(([0-9.]+)%, ([0-9.]+) tok\/step\).*/\1% \2/')
      echo "decode $side $1 $2 r$r tok/s=${v%% *} ${acc}" | tee -a "$OUT/decode.txt"
    done
  done
done
same() { cmp -s "$1" "$2" && echo same || echo differs; }
g() { echo "$OUT/m_$1_mtp0_greedy_r$2.txt"; }
echo "greedy text: base r1~r2 $(same "$(g base 1)" "$(g base 2)") | cand r1~base r1 $(same "$(g cand 1)" "$(g base 1)") | cand r2~base r2 $(same "$(g cand 2)" "$(g base 2)") (near-ties flip between runs; compare with base r1~r2)" | tee -a "$OUT/summary.txt"
PPS=7210,28302; [ "${LONG:-0}" = 1 ] && PPS=7210,28302,113112
for side in base cand; do
  env $(side_env "$side") timeout 1200 "$(bin_of "$side")" "${COMMON[@]}" "${MTP[@]}" $(side_args "$side") --bench --pp "$PPS" --tg 16 --repeats 1 > "$OUT/bench_$side.out" 2> "$OUT/bench_$side.err"
  echo "prefill $side $(grep -oE '\| MTP \| [0-9]+ \| [0-9]+ \| [0-9]+ \| [0-9.]+' "$OUT/bench_$side.out" | awk -F'|' '{printf "pp%s=%s ", $4+0, $6+0}')" | tee -a "$OUT/summary.txt"
done
python3 - "$OUT/decode.txt" <<'PY' | tee -a "$OUT/summary.txt"
import sys, statistics as st, collections
d = collections.defaultdict(list)
for ln in open(sys.argv[1]):
    p = ln.split(); v = p[5].split('=')[1] if len(p) > 5 else ''
    if v: d[(p[1], p[2])].append(float(v))
for mode in ("mtp0", "mtp2"):
    b, c = d.get(("base", mode), []), d.get(("cand", mode), [])
    if b and c:
        mb, mc = st.median(b), st.median(c)
        print(f"decode {mode}: base median {mb:.2f}  cand median {mc:.2f}  delta {100 * (mc - mb) / mb:+.1f} %  (n={len(b)}/{len(c)})")
PY
echo "== done $(date -u +%FT%TZ)" | tee -a "$OUT/summary.txt"
