#!/usr/bin/env bash
# build-all.sh <out dir> - one build with both engines: bin/strata (Flash-Next) and bin/strata-nemochonk (Mistral), sm_60 + sm_70.
# Refuses a dirty tree (ALLOW_DIRTY=1 overrides) and an existing out dir. All cores (JOBS overrides), sm_60 and sm_70 passes in parallel (nvcc --threads 2), CUDA_HOME=/usr/local/cuda-12.9, CMAKE / NINJA from the environment or PATH.
# The two engines keep the flags each was measured with: strata = global --use_fast_math + -march=native (as build-007), nemochonk = build-nc.sh.
set -euo pipefail
OUT=${1:?usage: build-all.sh <out dir>}
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9} CMAKE=${CMAKE:-cmake} NINJA=${NINJA:-ninja} JOBS=${JOBS:-$(nproc)}
[ ! -e "$OUT" ] || { echo "exists: $OUT" >&2; exit 2; }
if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then echo "dirty tree: $ROOT" >&2; exit 2; fi
B=${BUILD_DIR:-$OUT.build-strata}
"$CMAKE" -G Ninja -DCMAKE_MAKE_PROGRAM="$(command -v "$NINJA")" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES="60-real;70-real" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_FLAGS="--use_fast_math --threads 2 -Xcompiler=-march=native" -DCMAKE_CXX_FLAGS="-march=native -mtune=native" -DCMAKE_C_FLAGS="-march=native -mtune=native" \
  -S "$ROOT/engine" -B "$B"
nice -n 19 "$NINJA" -C "$B" -j"$JOBS" strata native_i8_parity mmvq_il_parity
BUILD_DIR="$OUT.build-nc" "$HERE/build-nc.sh" "$OUT"          # creates $OUT/bin and BUILD_INFO.md
cp -p "$B/strata" "$B/native_i8_parity" "$B/mmvq_il_parity" "$OUT/bin/"
(cd "$OUT/bin" && sha256sum strata strata-nemochonk nc_unit_test native_i8_parity mmvq_il_parity > SHA256SUMS)
{ echo; echo "Both engines (build-all.sh): strata = global --use_fast_math, -march=native; $("$OUT/bin/strata" --version 2>&1 | head -1)"; cat "$OUT/bin/SHA256SUMS"; } >> "$OUT/BUILD_INFO.md"
echo "built $OUT"
