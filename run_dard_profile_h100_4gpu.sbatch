#!/usr/bin/env bash
# Unified H100 x4 experiment: Orchestrator + real final-test pass rate + DARD profiling.
#
# Expected layout:
#   /home/sujin/psj/hybrid-dard-workspace/
#   |-- code/scripts/run_hybrid_orchestrator.py
#   |-- code/artifacts/ce-only-r32-1200-v1/{data,adapter}/
#   |-- data/{envs,cache,datasets,work}/
#   |-- out/
#   `-- run_hybrid_profile_grade_h100_4gpu.sbatch
#
# Submit from workspace root:
#   cd /home/sujin/psj/hybrid-dard-workspace
#   sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
#
# Smoke (default): 3 validation cases per language, five modes, plus one
# DARD-only profile per language; public repair/fallback and sealed grading ON.
#   LIMIT=3 PROFILE_LIMIT=1 sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
#
# Later, development validation cohort (not holdout):
#   LIMIT=0 PROFILE_LIMIT=1 sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
#
# GPU-free command construction check:
#   DRY_RUN=1 bash run_hybrid_profile_grade_h100_4gpu.sbatch
#
# CAUTION: local function grading executes generated source with process limits
# but NOT a container/VM security boundary. Run only in an approved environment.

#SBATCH --job-name=hybrid_dard_grade
#SBATCH --partition=gpu-4farm
#SBATCH --account=gpu
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out/%x_%j.log
#SBATCH --error=out/%x_%j.log

set -Eeuo pipefail

WORKSPACE_DIR="${WORKSPACE_DIR:-${SLURM_SUBMIT_DIR:-$(pwd -P)}}"
CODE_DIR="${CODE_DIR:-$WORKSPACE_DIR/code}"
DATA_DIR="${DATA_DIR:-$WORKSPACE_DIR/data}"
OUT_DIR="${OUT_DIR:-$WORKSPACE_DIR/out}"
PYTHON_BIN="${PYTHON_BIN:-$DATA_DIR/envs/inference/bin/python}"
TASKS_FILE="${TASKS_FILE:-$DATA_DIR/frozen/ce-only-r32-1200-v1/validation_tasks.jsonl}"
ADAPTER_PATH="${ADAPTER_PATH:-$DATA_DIR/models/ce-only-r32-1200-v1/adapter}"

LANGUAGES="${LANGUAGES:-py,rs,js,cpp}"
MODES="${MODES:-ar_only,ar_repair,dard_only,dard_repair,hybrid}"
LIMIT="${LIMIT:-3}"                      # 3 per language, 0 = all within language
PROFILE_ENABLED="${PROFILE_ENABLED:-1}"  # 1 = separate accurate profile run with sealed grading
PROFILE_LIMIT="${PROFILE_LIMIT:-1}"      # 1 per language, 0 = all (expensive)
DRY_RUN="${DRY_RUN:-0}"
ALLOW_HOLDOUT="${ALLOW_HOLDOUT:-0}"      # reserved; explicitly opt in only for final study
BASE_DIFFUSION="${BASE_DIFFUSION:-0}"    # 1 omits CE LoRA, not comparable to prior CE-only run
ALLOW_DOWNLOAD="${ALLOW_DOWNLOAD:-0}"  # better prepare checkpoints BEFORE sbatch

MAX_DARD_REPAIRS="${MAX_DARD_REPAIRS:-2}"
AR_REPAIR_BUDGET="${AR_REPAIR_BUDGET:-3}" # 1+3 AR calls vs max 3+1 hybrid calls
MAX_AR_FALLBACK_REPAIRS="${MAX_AR_FALLBACK_REPAIRS:-0}"
SEED="${SEED:-20261108}"
TOKENS="${TOKENS:-512}"
STANDARD_STEPS="${STANDARD_STEPS:-64}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
DARD_STEPS="${DARD_STEPS:-64}"
TAU_C="${TAU_C:-0.4}"
TAU_U="${TAU_U:-0.75}"
TRANSFER_LIMIT="${TRANSFER_LIMIT:-8}"
COMPLETION_POLICY="${COMPLETION_POLICY:-resample_then_verify}"
COMPLETION_VERIFICATION_STEPS="${COMPLETION_VERIFICATION_STEPS:-2}"
MAX_STEP_RECORDS="${MAX_STEP_RECORDS:-256}"
TEST_TIMEOUT="${TEST_TIMEOUT:-45}"
GRADING_TIMEOUT="${GRADING_TIMEOUT:-300}"
CPUS_PER_PROCESS="${CPUS_PER_PROCESS:-8}"
DARD_MODEL="${DARD_MODEL:-apple/DiffuCoder-7B-cpGRPO}"
DARD_REVISION="${DARD_REVISION:-98bc42bfd871eeec92fd0a8439ab34f75b405204}"
AR_MODEL="${AR_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
AR_REVISION="${AR_REVISION:-c03e6d358207e414f1eca0bb1891e29f1db0e242}"

if [[ ! -f "$CODE_DIR/scripts/run_hybrid_orchestrator.py" || ! -f "$CODE_DIR/scripts/summarize_hybrid_gpu_run.py" ]]; then
  echo "[error] Orchestrator and summary scripts not found in $CODE_DIR/scripts" >&2
  exit 2
fi
if [[ ! -f "$TASKS_FILE" ]]; then
  echo "[error] Frozen task file not found: $TASKS_FILE" >&2
  exit 2
fi
mkdir -p "$OUT_DIR" "$DATA_DIR/work/tmp"

IFS=',' read -r -a language_list <<< "$LANGUAGES"
IFS=',' read -r -a mode_list <<< "$MODES"
if (( ${#language_list[@]} != 4 )); then
  echo "[error] LANGUAGES must list exactly four shards, e.g. py,rs,js,cpp" >&2
  exit 2
fi
if (( ${#mode_list[@]} < 1 )); then echo '[error] Empty MODES' >&2; exit 2; fi
if [[ ! "$LIMIT" =~ ^[0-9]+$ || ! "$PROFILE_LIMIT" =~ ^[0-9]+$ ]]; then
  echo '[error] LIMIT and PROFILE_LIMIT must be nonnegative integers' >&2; exit 2
fi
if [[ "$PROFILE_ENABLED" != "0" && "$PROFILE_ENABLED" != "1" ]]; then
  echo '[error] PROFILE_ENABLED must be 0 or 1' >&2; exit 2
fi
for i in 0 1 2 3; do
  case "${language_list[$i]}" in py|rs|js|cpp) ;; *) echo "[error] invalid language ${language_list[$i]}" >&2; exit 2 ;; esac
  for j in 0 1 2 3; do
    if (( j < i )) && [[ "${language_list[$i]}" == "${language_list[$j]}" ]]; then
      echo '[error] duplicate language shard' >&2; exit 2
    fi
  done
done
for mode in "${mode_list[@]}"; do
  case "$mode" in ar_only|ar_repair|dard_only|dard_repair|hybrid) ;;
    *) echo "[error] unsupported mode: $mode" >&2; exit 2 ;; esac
done
for ((i=0; i<${#mode_list[@]}; i++)); do
  for ((j=0; j<i; j++)); do
    if [[ "${mode_list[$i]}" == "${mode_list[$j]}" ]]; then
      echo '[error] Duplicate mode in MODES' >&2; exit 2
    fi
  done
done
if [[ "$TASKS_FILE" == *holdout* && "$ALLOW_HOLDOUT" != "1" ]]; then
  echo '[error] Holdout is reserved. Set ALLOW_HOLDOUT=1 only AFTER freezing all settings.' >&2; exit 2
fi

export HYBRID_DARD_DATA_ROOT="$DATA_DIR"
source "$CODE_DIR/scripts/runtime_env.sh"
export TMPDIR="${SLURM_TMPDIR:-$DATA_DIR/work/tmp}"
mkdir -p "$TMPDIR"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$CPUS_PER_PROCESS" MKL_NUM_THREADS="$CPUS_PER_PROCESS" MALLOC_ARENA_MAX=4
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_id="${SLURM_JOB_ID:-local_$(date -u +%Y%m%d_%H%M%S)_$$}"
RUN_DIR="$OUT_DIR/hybrid_grade_profile_$run_id"
mkdir -p "$RUN_DIR"

printf '=== HybridDARD | H100 x4 | Function testing + Orchestrator + DARD profiling ===\n'
printf 'host=%s  date=%s  job=%s\n' "$(hostname)" "$(date -Is)" "${SLURM_JOB_ID:-dry_local}"
printf 'workspace=%s\ncode=%s\ndata=%s\nout=%s\n' "$WORKSPACE_DIR" "$CODE_DIR" "$DATA_DIR" "$RUN_DIR"
printf 'tasks=%s  languages=%s  cases_per_language=%s\n' "$TASKS_FILE" "$LANGUAGES" "$LIMIT"
printf 'modes=%s  profile=%s  profile_cases_per_language=%s\n' "$MODES" "$PROFILE_ENABLED" "$PROFILE_LIMIT"
printf 'DARD: block=%s steps=%s tau_c=%s tau_u=%s transfer=%s completion=%s/%s\n' \
  "$BLOCK_SIZE" "$DARD_STEPS" "$TAU_C" "$TAU_U" "$TRANSFER_LIMIT" "$COMPLETION_POLICY" "$COMPLETION_VERIFICATION_STEPS"
printf 'repairs: DARD=%s AR_fallback=%s AR_repair_baseline=%s\n' \
  "$MAX_DARD_REPAIRS" "$MAX_AR_FALLBACK_REPAIRS" "$AR_REPAIR_BUDGET"
printf 'LoRA_enabled=%s model_downloads_enabled=%s dry_run=%s\n' \
  "$((1-BASE_DIFFUSION))" "$ALLOW_DOWNLOAD" "$DRY_RUN"

# Refuse to run against the Git LFS text pointer by default. Without this guard
# a high-cost H100 allocation would fail only after loading model files.
uses_dard="$PROFILE_ENABLED"
for mode in "${mode_list[@]}"; do
  case "$mode" in dard_only|dard_repair|hybrid) uses_dard=1 ;; esac
done
if [[ "$DRY_RUN" != "1" ]]; then
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "[error] Inference environment not installed: $PYTHON_BIN" >&2
    echo '[hint] bash setup_profile.sh env' >&2
    exit 2
  fi
  if [[ "$BASE_DIFFUSION" != "1" && "$uses_dard" == "1" ]]; then
    weights="$ADAPTER_PATH/adapter_model.safetensors"
    if [[ ! -s "$weights" || ! -f "$ADAPTER_PATH/adapter_config.json" ]]; then
      echo "[error] Actual LoRA adapter required: $ADAPTER_PATH" >&2
      exit 2
    fi
    if head -c 100 "$weights" | grep -q 'git-lfs.github.com/spec'; then
      echo "[error] LoRA weights are Git LFS pointer, not real weights: $weights" >&2
      echo '[hint] Download the actual adapter from a Git clone with git lfs pull.' >&2
      echo '[hint] To test untrained base model deliberately: BASE_DIFFUSION=1' >&2
      exit 2
    fi
  fi
  command -v nvidia-smi >/dev/null || { echo '[error] nvidia-smi not found' >&2; exit 2; }
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  "$PYTHON_BIN" - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
print('Visible GPUs:', torch.cuda.device_count())
if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
    raise SystemExit('Expected 4 CUDA devices inside the Slurm allocation')
for i in range(4):
    print(f'GPU {i}: {torch.cuda.get_device_name(i)}')
PY
fi

# Batch workers use disjoint validation languages; all modes within a language
# see the SAME ordered tasks and seed, so accuracy comparisons are matched.
cli_common=(
  --data-root "$DATA_DIR" --tasks-file "$TASKS_FILE"
  --tokens "$TOKENS" --standard-steps "$STANDARD_STEPS" --seed "$SEED"
  --block-size "$BLOCK_SIZE" --dard-steps "$DARD_STEPS"
  --tau-c "$TAU_C" --tau-u "$TAU_U" --transfer-limit "$TRANSFER_LIMIT"
  --completion-policy "$COMPLETION_POLICY"
  --completion-verification-steps "$COMPLETION_VERIFICATION_STEPS"
  --max-step-records "$MAX_STEP_RECORDS"
  --test-timeout "$TEST_TIMEOUT" --grading-timeout "$GRADING_TIMEOUT"
  --max-dard-repairs "$MAX_DARD_REPAIRS"
  --dard-model "$DARD_MODEL" --dard-revision "$DARD_REVISION"
  --ar-model "$AR_MODEL" --ar-revision "$AR_REVISION" --adapter-path "$ADAPTER_PATH"
)
if [[ "$ALLOW_HOLDOUT" == "1" ]]; then cli_common+=(--allow-holdout); fi
if [[ "$BASE_DIFFUSION" == "1" ]]; then cli_common+=(--base-diffusion); fi
if [[ "$ALLOW_DOWNLOAD" == "1" ]]; then cli_common+=(--allow-download); fi

worker() {
  local idx="$1" lang="$2" mode errcode
  mkdir -p "$RUN_DIR/$lang"
  for mode in "${mode_list[@]}"; do
    local dir="$RUN_DIR/$lang/$mode"
    local args=(
      "$CODE_DIR/scripts/run_hybrid_orchestrator.py"
      "${cli_common[@]}"
      --language "$lang" --device "cuda:$idx" --mode "$mode"
      --limit "$LIMIT" --diagnostics summary --output "$dir"
    )
    case "$mode" in
      hybrid) args+=(--max-ar-repairs "$MAX_AR_FALLBACK_REPAIRS") ;;
      ar_repair) args+=(--max-ar-repairs "$AR_REPAIR_BUDGET") ;;
      *) args+=(--max-ar-repairs 0) ;;
    esac
    if [[ "$DRY_RUN" == "1" ]]; then args+=(--dry-run); fi
    printf '[GPU %s, %s, %s] ' "$idx" "$lang" "$mode"
    printf '%q ' "${PYTHON_BIN}" "${args[@]}"
    printf '\n'
    if [[ "$DRY_RUN" != "1" ]]; then
      if "$PYTHON_BIN" "${args[@]}" > "$RUN_DIR/$lang/${mode}.log" 2>&1; then
        echo "[GPU $idx, $lang, $mode] complete"
      else
        errcode=$?
        echo "[error] GPU $idx / $lang / $mode exited $errcode, see $RUN_DIR/$lang/${mode}.log" >&2
        return "$errcode"
      fi
    fi
  done
  if [[ "$PROFILE_ENABLED" == "1" ]]; then
    local dir="$RUN_DIR/$lang/profile_dard_only"
    local args=(
      "$CODE_DIR/scripts/run_hybrid_orchestrator.py"
      "${cli_common[@]}"
      --language "$lang" --device "cuda:$idx" --mode dard_only
      --max-ar-repairs 0 --limit "$PROFILE_LIMIT"
      --diagnostics profile --output "$dir"
    )
    if [[ "$DRY_RUN" == "1" ]]; then args+=(--dry-run); fi
    printf '[GPU %s, %s, profile] ' "$idx" "$lang"
    printf '%q ' "$PYTHON_BIN" "${args[@]}"
    printf '\n'
    if [[ "$DRY_RUN" != "1" ]]; then
      if "$PYTHON_BIN" "${args[@]}" > "$RUN_DIR/$lang/profile_dard_only.log" 2>&1; then
        echo "[GPU $idx, $lang] profile complete"
      else
        errcode=$?
        echo "[error] profile failed $idx/$lang ($errcode), see $RUN_DIR/$lang/profile_dard_only.log" >&2
        return "$errcode"
      fi
    fi
  fi
}

pids=()
stop_workers() {
  echo '[signal] stopping four language workers' >&2
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  exit 143
}
trap stop_workers INT TERM
trap 'status=$?; echo "[exit] status=$status host=$(hostname) date=$(date -Is)"' EXIT

for idx in 0 1 2 3; do
  if [[ "$DRY_RUN" == "1" ]]; then
    worker "$idx" "${language_list[$idx]}"
  else
    ( worker "$idx" "${language_list[$idx]}" ) > "$RUN_DIR/${language_list[$idx]}_worker.log" 2>&1 &
    pids+=("$!")
    echo "[start] GPU $idx ${language_list[$idx]} pid=${pids[$idx]} log=$RUN_DIR/${language_list[$idx]}_worker.log"
  fi
done
if [[ "$DRY_RUN" == "1" ]]; then
  echo '[dry-run] No GPU, adapter, or generated code was executed.'
  exit 0
fi

failed=0
for idx in 0 1 2 3; do
  if wait "${pids[$idx]}"; then code=0; else code=$?; failed=1; fi
  echo "$code" > "$RUN_DIR/${language_list[$idx]}_worker.exit_code"
  echo "[finish] GPU $idx lang=${language_list[$idx]} exit=$code"
done

report_args=( "$CODE_DIR/scripts/summarize_hybrid_gpu_run.py" --run "$RUN_DIR"
              --languages "$LANGUAGES" --modes "$MODES" )
if [[ "$PROFILE_ENABLED" == "1" ]]; then report_args+=(--profile-enabled); fi
if (( failed )); then report_args+=(--allow-partial); fi
if ! "$PYTHON_BIN" "${report_args[@]}" > "$RUN_DIR/aggregation.log" 2>&1; then
  echo '[warning] Aggregation reported missing/invalid shards; inspect aggregation.log' >&2
  failed=1
fi

printf '=== Result directory: %s ===\n' "$RUN_DIR"
echo 'Main graded results: grade_table.csv, aggregate_summary.json, RESULTS_KO.md'
echo 'Per-mode cases: LANG/MODE/case_results.jsonl; separate DARD profile: LANG/profile_dard_only/'
if (( failed )); then
  echo '[error] Some work failed. Check *_worker.log / *.exit_code / aggregation.log.' >&2
  exit 1
fi
echo '[success] All four language shards and grades completed.'
