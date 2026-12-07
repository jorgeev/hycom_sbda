#!/bin/bash
#SBATCH --job-name=hycom_scale
#SBATCH --output=logs/hycom_scale_%j.out
#SBATCH --error=logs/hycom_scale_%j.err
#SBATCH --partition=leep_q
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
# Scale-transfer check on RCC. Submit from the run root (~/scratch/hycom_sbda), which holds
# code/ ckpt/ cache/ inputs/ ref/ out/ logs/ venv/ :
#     sbatch --export=ALL,SPECS="single video" code/scale_transfer_check/rcc/denoise.slurm
#     sbatch --export=ALL,SPECS="smoke_single smoke_video" --time=00:15:00 code/scale_transfer_check/rcc/denoise.slurm
# One spec per run in code/scale_transfer_check/specs/<name>.spec (prior, sigmas, variants, extra options).
# A spec may set SCRIPT (default denoise_compute.py; tide_compute.py for the internal-tide readout).
# and INPUTS (file under inputs/, default inputs_<prior>.npz).
# A video spec may set SMALL and LARGE (checkpoint paths; default the native step-90,000 pair), e.g.
# the 2x fine-tune snapshots: specs ft2x_*.spec read FT_STEP from the environment,
#     sbatch -p backfill2 --gres=gpu:ada4500:1 --time=03:00:00 \
#         --export=ALL,SPECS="smoke_video ft2x_denoise ft2x_tide ft2x_tide_uv",FT_STEP=5000 code/scale_transfer_check/rcc/denoise.slurm
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
PY="$ROOT/venv/bin/python"
SPECS="${SPECS:?give SPECS=\"<name> ...\"}"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=index,name,memory.used,driver_version --format=csv,noheader
cd "$ROOT/code"
for name in $SPECS; do
    PRIOR=""; SIGMAS=""; VARIANTS="native mean2 skip2"; BATCH=16; EXTRA=""; SCRIPT=denoise_compute.py; INPUTS=""
    SMALL="$ROOT/ckpt/video_small_ckpt_step0090000.pt"; LARGE="$ROOT/ckpt/video_large_ckpt_step0090000.pt"
    source "scale_transfer_check/specs/$name.spec"
    echo "=== spec $name: prior $PRIOR, sigmas $SIGMAS, variants $VARIANTS $EXTRA"
    if [ "$PRIOR" = single ]; then
        MODEL="--ckpt $ROOT/ckpt/single_ckpt_step1260000.pt"
    else
        for f in "$SMALL" "$LARGE"; do [ -s "$f" ] || { echo "missing checkpoint $f" >&2; exit 1; }; done
        echo "    small $SMALL"; echo "    large $LARGE"
        MODEL="--small $SMALL --large $LARGE --cache-dir $ROOT/cache"
    fi
    # shellcheck disable=SC2086
    "$PY" "scale_transfer_check/$SCRIPT" --prior "$PRIOR" --inputs "$ROOT/inputs/${INPUTS:-inputs_$PRIOR.npz}" \
        $MODEL --out "$ROOT/out" --sigmas $SIGMAS --variants $VARIANTS --batch "$BATCH" $EXTRA
done
