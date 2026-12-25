#!/usr/bin/env bash
# usage: prof_nsys.sh <build-dir> <out-dir> <mode: mtp2|pp113k> — nsys profile (graph nodes traced) + per-device kernel table
set -u
B=$1; O=$2; MODE=$3; mkdir -p "$O"
source /root/strata-router/src/manhattan-strata-inference-engine/tools/manhattan/rig.env
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$NC_VISIBLE
NSYS=/usr/local/cuda-12.9/bin/nsys
PROMPT="Explain in detail, step by step, how a modern out-of-order CPU executes one instruction, covering fetch, decode, register renaming, scheduling, execution and retirement. Write at least 600 words.

"
COMMON=(--model "$NC_MODEL" --gpu-ids "$NC_GPU_IDS" --ctx 262144 --kv bf16 --vram-reserve-gb 0.375 --mmproj "$NC_MMPROJ"
        --conversation-cache-mib 102400 --conversation-cache-slots 20 --conversation-cache-min-tokens 1024
        --cuda-graph 1 --prefill-pipe 1 --decode-fast 1 --split-blocks "$NC_SPLIT"
        --mtp 1 --mtp-gguf "$NC_MTP" --mtp-adaptive 1 --mtp-sample 1 --mtp-depth 2 --mtp-draft-vocab "$NC_MODELS/draft-vocab-32k.ids")
if [ "$MODE" = mtp2 ]; then RUN=(--temp 1.0 --top-p 0.95 --min-p 0.005 --gen 256 --prompt "$PROMPT"); else RUN=(--bench --pp 113112 --tg 16 --repeats 1); fi
timeout 1500 $NSYS profile --cuda-graph-trace=node --trace=cuda -f true -o "$O/$MODE" "$B/bin/strata-nemochonk" "${COMMON[@]}" "${RUN[@]}" > "$O/$MODE.out" 2> "$O/$MODE.err"
echo "nsys rc=$? $(grep -hE 'tg:|MTP:' "$O/$MODE.err" | tail -2 | tr '\n' ' ')"
timeout 600 $NSYS export --force-overwrite true --type sqlite -o "$O/$MODE.sqlite" "$O/$MODE.nsys-rep" > /dev/null 2>&1
python3 - "$O/$MODE.sqlite" "$MODE" <<'PY' | tee "$O/$MODE.table.txt"
import sqlite3, sys, collections, re
db = sqlite3.connect(sys.argv[1]); mode = sys.argv[2]
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select deviceId, start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
if not rows: print("no kernels"); sys.exit()
# decode window: the last 80% of the run's wall time (skip load + prefill) for mtp2; whole run for pp113k
t0 = min(r[1] for r in rows); t1 = max(r[2] for r in rows)
if mode == "mtp2":
    # the decode phase = after the longest gap-free prefill; use the last 60 % of kernel time span
    t0 = t0 + 0.4 * (t1 - t0)
per = collections.defaultdict(lambda: collections.Counter()); tot = collections.Counter()
for d, s, e, n in rows:
    if s < t0: continue
    nm = re.sub(r"\(.*", "", names.get(n, str(n)))[:70]
    per[d][nm] += (e - s); tot[d] += (e - s)
span = (t1 - t0) / 1e6
print(f"mode {mode}: window {span:.1f} ms")
for d in sorted(per):
    print(f"-- device {d}: busy {tot[d]/1e6:.1f} ms ({100*tot[d]/1e6/span:.1f} % of window)")
    for nm, v in per[d].most_common(10):
        print(f"   {100*v/tot[d]:5.1f} %  {v/1e6:8.1f} ms  {nm}")
PY
