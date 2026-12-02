#!/usr/bin/env bash
SMOLVLA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SMOLVLA_ROOT
export PATH="$SMOLVLA_ROOT/.venv/bin:$PATH"
export PYTHONPATH="$SMOLVLA_ROOT/src:$SMOLVLA_ROOT/vendor${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$SMOLVLA_ROOT/.cache/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -f "$SMOLVLA_ROOT/.cache/nvidia/10_nvidia.json" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="$SMOLVLA_ROOT/.cache/nvidia/10_nvidia.json"
  export LD_LIBRARY_PATH="$SMOLVLA_ROOT/.cache/nvidia/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
