#!/usr/bin/env bash
# Explicit preparation only. Nothing large is downloaded without a subcommand.
set -euo pipefail
workspace_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export HYBRID_DARD_DATA_ROOT="$workspace_root/data"
source "$workspace_root/code/scripts/runtime_env.sh"
cd "$workspace_root/code"
case "${1:-help}" in
  init)
    python3 prepare_data.py --data-root "$HYBRID_DARD_DATA_ROOT" --scope functions --init
    echo "Initialized $HYBRID_DARD_DATA_ROOT"
    ;;
  env)
    echo 'Installing inference, function toolchains and EvalPlus in data/envs (large installation)...'
    bash scripts/setup_env.sh functions
    ;;
  datasets)
    echo 'Downloading official function benchmark datasets into data/datasets...'
    python3 prepare_data.py --data-root "$HYBRID_DARD_DATA_ROOT" --scope functions --download
    ;;
  verify)
    python3 prepare_data.py --data-root "$HYBRID_DARD_DATA_ROOT" --scope functions --verify
    ;;
  models)
    py="$HYBRID_DARD_DATA_ROOT/envs/inference/bin/python"
    [[ -x "$py" ]] || { echo 'Please run: bash setup_profile.sh env' >&2; exit 2; }
    echo 'Downloading two 7B checkpoints and model caches into data/ (very large download)...'
    "$py" scripts/download_models.py --data-root "$HYBRID_DARD_DATA_ROOT" --download
    ;;
  hybrid-models)
    py="$HYBRID_DARD_DATA_ROOT/envs/inference/bin/python"
    [[ -x "$py" ]] || { echo 'Please run: bash setup_profile.sh env' >&2; exit 2; }
    echo 'Downloading pinned Qwen AR + DiffuCoder cpGRPO for the integrated Orchestrator...'
    "$py" scripts/download_hybrid_models.py --data-root "$HYBRID_DARD_DATA_ROOT" --download
    ;;
  help|--help|-h)
    cat <<'EOF'
Usage: bash setup_profile.sh <init|env|datasets|models|hybrid-models|verify>

  init      Create data subdirectories (no download)
  env       Install Conda environments and language toolchains (large)
  datasets  Download public benchmarks into data/datasets (network)
  models    Download pinned AR and DiffuCoder 7B models (very large)
  hybrid-models  Download pinned AR and cpGRPO DiffuCoder required by Orchestrator
  verify    Verify official benchmark snapshots (no network)

Run each step explicitly. This setup is intended for a Linux GPU server with Conda.
EOF
    ;;
  *) echo "Unknown action: $1" >&2; exit 2 ;;
esac
