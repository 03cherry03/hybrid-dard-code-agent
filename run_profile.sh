#!/usr/bin/env bash
# Linux GPU server entrypoint for DARD profiling.
# All code is under code/, runtime data under data/, and output under out/.
set -euo pipefail
workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export HYBRID_DARD_DATA_ROOT="$workspace_root/data"
source "$workspace_root/code/scripts/runtime_env.sh"
mkdir -p "$workspace_root/out" "$TMPDIR"
python_bin="${PYTHON_BIN:-$HYBRID_DARD_ROOT/envs/inference/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  echo 'Inference environment is not installed.' >&2
  echo 'Run: bash setup_profile.sh env' >&2
  echo 'Or set PYTHON_BIN=/path/to/your/cuda/python' >&2
  exit 2
fi
run_name="profile_$(date -u +%Y%m%d_%H%M%S)_utc_$$"
out_dir="$workspace_root/out/$run_name"
echo "Data : $HYBRID_DARD_DATA_ROOT"
echo "Output: $out_dir"
cd "$workspace_root/code"
exec "$python_bin" main.py \
  --data-root "$HYBRID_DARD_DATA_ROOT" \
  --output "$out_dir" \
  --local-files-only \
  --suites humaneval \
  --backends dard \
  --runner none --repairs 0 \
  --limit 3 --repeats 1 \
  --tokens 512 --block-size 512 --dard-steps 64 \
  --tau-c 0.5 --tau-u 0.8 --transfer-limit 0 \
  --diagnostics profile --device cuda:0 \
  "$@"
