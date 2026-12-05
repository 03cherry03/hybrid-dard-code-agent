# Runtime data directory

This directory is for benchmark datasets, model checkpoints, caches, Conda environments,
and temporary evaluator work. These large runtime assets are NOT included in this ZIP.

The upstream repository still contains its historical, Git-tracked
`code/artifacts/ce-only-r32-1200-v1/` snapshot; it is intentionally retained
there unchanged for provenance and reproducibility. That snapshot does NOT
substitute for the prepared official benchmark cache in `data/datasets/`.
The `adapter_model.safetensors` in that snapshot is a Git LFS pointer, NOT
actual 323 MB model weights.

Run from the workspace root:

    bash setup_profile.sh init
    bash setup_profile.sh env
    bash setup_profile.sh datasets
    bash setup_profile.sh models

`env`, `datasets`, and `models` are explicit, potentially large installations/downloads.
The `run_profile.sh` wrapper always writes requested experiment output to `../out`.
