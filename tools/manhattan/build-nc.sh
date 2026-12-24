#!/usr/bin/env bash
# Build the NemoChonk nc engine (strata-nemochonk + nc_unit_test) for Tesla P100 (sm_60) + V100 (sm_70).
# usage: tools/manhattan/build-nc.sh <out-dir>
#   env: CUDA_HOME (default /usr/local/cuda-12.9), CMAKE, NINJA (default: from PATH), JOBS (default 12),
#        BUILD_DIR (scratch, default <out-dir>.build), ALLOW_DIRTY=1 (build uncommitted changes; experiments only)
# Writes <out-dir>/bin/{strata-nemochonk,nc_unit_test,SHA256SUMS} and <out-dir>/BUILD_INFO.md. Never reuses <out-dir>.
set -euo pipefail
OUT=${1:?usage: build-nc.sh <out-dir>}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
CMAKE=${CMAKE:-cmake}; NINJA=${NINJA:-ninja}; JOBS=${JOBS:-12}
BUILD_DIR=${BUILD_DIR:-$OUT.build}

[ -e "$OUT" ] && { echo "refusing: $OUT exists (build dirs are never reused)" >&2; exit 2; }
if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
  echo "refusing: uncommitted changes in $ROOT (commit first, or ALLOW_DIRTY=1 for an experiment)" >&2; exit 2
fi
COMMIT=$(git -C "$ROOT" rev-parse HEAD)
DESCRIBE=$(git -C "$ROOT" describe --tags --always --dirty)

rm -rf "$BUILD_DIR"
"$CMAKE" -G Ninja -DCMAKE_MAKE_PROGRAM="$(command -v "$NINJA")" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_CUDA_ARCHITECTURES="60-real;70-real" -DSTRATA_EXPERIMENTAL_SM60=ON \
  -S "$ROOT/engine/src/nemochonk" -B "$BUILD_DIR"
nice -n 19 "$NINJA" -C "$BUILD_DIR" -j"$JOBS" strata-nemochonk nc_unit_test

mkdir -p "$OUT/bin"
cp "$BUILD_DIR/strata-nemochonk" "$BUILD_DIR/nc_unit_test" "$OUT/bin/"
(cd "$OUT/bin" && chmod 755 strata-nemochonk nc_unit_test && sha256sum strata-nemochonk nc_unit_test > SHA256SUMS)
{
  echo "# $(basename "$OUT")"
  echo "- Built: $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(uname -m)"
  echo "- Source: manhattan-strata-inference-engine \`$DESCRIBE\` (commit \`$COMMIT\`)"
  echo "- CUDA: $("$CUDA_HOME/bin/nvcc" --version | tail -1)"
  echo "- Flags: CMAKE_CUDA_ARCHITECTURES=60-real;70-real, STRATA_EXPERIMENTAL_SM60=ON, Release, Ninja -j$JOBS"
  echo "- Engine version: $("$OUT/bin/strata-nemochonk" --version 2>&1 | head -1)"
  echo "- SHA-256:"; sed 's/^/  - /' "$OUT/bin/SHA256SUMS"
} > "$OUT/BUILD_INFO.md"
cat "$OUT/BUILD_INFO.md"
