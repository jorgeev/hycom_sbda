#!/bin/bash
# Python environment for the RCC leep_q nodes (RTX PRO 6000 Blackwell). Run on a login node:
#     bash code/scale_transfer_check/rcc/setup_env.sh ~/scratch/hycom_sbda
# The on-prem `datorch` env cannot be copied: its torch 2.8.0+cu126 has no Blackwell kernels
# (see the note in requirements.txt). Same pins otherwise.
set -euo pipefail
ROOT="${1:?give the run root, e.g. ~/scratch/hycom_sbda}"
module load python-uv
export UV_CACHE_DIR="$ROOT/.uv_cache" UV_PYTHON_INSTALL_DIR="$ROOT/.uv_python"
uv venv --python 3.13 "$ROOT/venv"
uv pip install --python "$ROOT/venv/bin/python" --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install --python "$ROOT/venv/bin/python" numpy==2.3.3 zarr==2.18.7 numcodecs==0.13.1 PyYAML==6.0.3
"$ROOT/venv/bin/python" -c "import torch, numpy, zarr, yaml; print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'numpy', numpy.__version__, 'zarr', zarr.__version__)"
