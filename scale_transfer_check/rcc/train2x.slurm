#!/bin/bash
#SBATCH --job-name=hycom_train2x
#SBATCH --output=logs/hycom_train2x_%j.out
#SBATCH --error=logs/hycom_train2x_%j.err
#SBATCH --partition=leep_q
#SBATCH --gres=gpu:3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
# Fine-tune of one expert of the video prior on the 2x block-mean grid, on RCC, one rank per
# GPU of the job. Submit from the run root (~/scratch/hycom_sbda), which holds
#   code/                                   this branch
#   ckpt/video_{small,large}_ckpt_step0090000.pt   the native step-90,000 snapshots (seed)
#   data/gulfstream2x/gulfstream2x.zarr     scale_transfer_check/pack_store2x.py pack
#   cache/_clim_cache_gs2x.npz              scale_transfer_check/pack_store2x.py clim
#   venv/ logs/
#
#     sbatch --export=ALL,SPEC=train2x_smoke --time=00:40:00 code/scale_transfer_check/rcc/train2x.slurm
#     sbatch --export=ALL,SPEC=train2x_small code/scale_transfer_check/rcc/train2x.slurm
#     sbatch --export=ALL,SPEC=train2x_large code/scale_transfer_check/rcc/train2x.slurm
#
# One spec per run in code/scale_transfer_check/specs/<name>.spec:
#   MODE            train | smoke
#   EXPERT          small | large
#   STEPS           optimiser steps, or "auto": as many as fit BUDGET_H hours at the speed a
#                   short timing run measures on this job's cards (kept in <out>/steps.txt, so
#                   a resubmitted job continues on the same schedule)
#   BUDGET_H        hours of training the job should hold (default 45 of the 48)
#   BATCH, ACCUM    per-GPU batch and accumulation; BATCH x GPUs x ACCUM is the global batch
#   EXTRA           further options of diffusion.train_video (e.g. "--set grad_checkpoint=true")
# Output: out/train2x/video_gs2x_tide_nt_<EXPERT>/{ckpt.pt, checkpoints/ckpt_stepNNNNNNN.pt, log.csv}
# Resubmitting the same spec resumes from ckpt.pt (the seed is then ignored).
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
PY="$ROOT/venv/bin/python"
SPEC="${SPEC:?give SPEC=<name>}"
MODE=train; EXPERT=small; STEPS=auto; BUDGET_H=45; BATCH=2; ACCUM=8; EXTRA=""
source "$ROOT/code/scale_transfer_check/specs/$SPEC.spec"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/code"
export GULFSTREAM2X_STORE="$ROOT/data/gulfstream2x/gulfstream2x.zarr"
export CACHE_DIR="$ROOT/cache"
export OUT_DIR="$ROOT/out/train2x"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS=2
JOB="${SLURM_JOB_ID:-manual}"
cd "$ROOT/code"
mkdir -p "$OUT_DIR" "$ROOT/logs"
# The GPUs of this job are the ones SLURM names in CUDA_VISIBLE_DEVICES. This cluster does not
# hide the others (ConstrainDevices = no), so the list must never be taken from nvidia-smi.
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "[train2x] no GPU allocated (CUDA_VISIBLE_DEVICES is empty)" >&2; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
NG=${#GPUS[@]}
nvidia-smi --query-gpu=index,name,memory.used,driver_version --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"
echo "[train2x] spec $SPEC: mode $MODE expert $EXPERT steps $STEPS batch $BATCH x $NG GPUs x accum $ACCUM; job $JOB on $(hostname)"

cfg()  { echo "diffusion/configs/video_gs2x_tide_nt_$1.yaml"; }
init() { echo "$ROOT/ckpt/video_${1}_ckpt_step0090000.pt"; }
ddp()  { "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NG" -m diffusion.train_video "$@"; }

"$PY" scale_transfer_check/train2x_preflight.py data --config "$(cfg "$EXPERT")" --init "$(init "$EXPERT")" \
    || { echo "[train2x] preflight FAILED" >&2; exit 1; }
MD5_0=$(md5sum "$CACHE_DIR/_clim_cache_gs2x.npz" | cut -c1-32)

if [ "$MODE" = smoke ]; then
    S="$OUT_DIR/_smoke_$JOB"; rc=0
    mkdir -p "$S"
    # 1. speed and memory of one card, three settings side by side (one per GPU of the job)
    ARMS=("2 false" "3 false" "16 true"); pids=()
    for i in "${!ARMS[@]}"; do
        [ "$i" -lt "$NG" ] || break
        read -r b g <<< "${ARMS[$i]}"
        CUDA_VISIBLE_DEVICES="${GPUS[$i]}" "$PY" -m diffusion.train_video --config "$(cfg small)" --init-from "$(init small)" \
            --batch "$b" --accum 1 --steps 41 --num-workers 2 --out "$S/arm_b$b" \
            --set grad_checkpoint="$g" --set val_every=0 --set log_every=10 --set ckpt_every=100000 \
            > "$ROOT/logs/train2x_smoke_${JOB}_b$b.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || true; done
    for i in "${!ARMS[@]}"; do
        [ "$i" -lt "$NG" ] || break
        read -r b g <<< "${ARMS[$i]}"
        echo "[smoke] one card, batch $b, grad_checkpoint $g:"
        grep -E "^step|\[init\]|Error|error|out of memory" "$ROOT/logs/train2x_smoke_${JOB}_b$b.log" | tail -n 6
    done
    rm -rf "$S"/arm_b*
    # 2. the training path itself: all ranks, seed, checkpoint, validation, resume
    for e in small large; do
        ddp --config "$(cfg $e)" --init-from "$(init $e)" --batch "$BATCH" --accum "$ACCUM" --steps 30 --out "$S/$e" \
            --set ckpt_every=10 --set val_every=20 --set val_batches=2 --set log_every=5 || rc=1
        [ "$e" = small ] || continue
        ddp --config "$(cfg $e)" --init-from "$(init $e)" --batch "$BATCH" --accum "$ACCUM" --steps 40 --out "$S/$e" \
            --set ckpt_every=10 --set val_every=20 --set val_batches=2 --set log_every=5 || rc=1
        "$PY" scale_transfer_check/train2x_preflight.py ckpt "$S/$e/ckpt.pt" --step 39 || rc=1
    done
    "$PY" scale_transfer_check/train2x_preflight.py steps "$ROOT/logs/hycom_train2x_$JOB.out" --budget-h "$BUDGET_H" \
        | sed 's/^/[smoke] steps that fit the budget at the last measured speed: /'
    [ "$(md5sum "$CACHE_DIR/_clim_cache_gs2x.npz" | cut -c1-32)" = "$MD5_0" ] || { echo "[smoke] climatology file CHANGED"; rc=1; }
    rm -rf "$S"
    echo "[smoke] finished rc=$rc"
    exit $rc
fi

OUT="$OUT_DIR/video_gs2x_tide_nt_$EXPERT"
mkdir -p "$OUT"
if [ "$STEPS" = auto ]; then
    if [ -s "$OUT/steps.txt" ]; then
        STEPS=$(cat "$OUT/steps.txt")
        echo "[train2x] steps from $OUT/steps.txt: $STEPS"
    else
        B="$OUT_DIR/_bench_${EXPERT}_$JOB"; BL="$ROOT/logs/train2x_bench_${EXPERT}_$JOB.log"
        ddp --config "$(cfg "$EXPERT")" --init-from "$(init "$EXPERT")" --batch "$BATCH" --accum "$ACCUM" --steps 17 --out "$B" \
            --set val_every=0 --set log_every=4 --set ckpt_every=100000 $EXTRA > "$BL" 2>&1 \
            || { echo "[train2x] timing run FAILED, see $BL" >&2; tail -n 30 "$BL" >&2; exit 1; }
        rm -rf "$B"
        grep -E "^step" "$BL" | tail -n 3
        STEPS=$("$PY" scale_transfer_check/train2x_preflight.py steps "$BL" --budget-h "$BUDGET_H") || exit 1
        echo "$STEPS" > "$OUT/steps.txt"
        echo "[train2x] $STEPS steps fit $BUDGET_H h at the measured speed (kept in $OUT/steps.txt)"
    fi
fi
# shellcheck disable=SC2086
ddp --config "$(cfg "$EXPERT")" --init-from "$(init "$EXPERT")" --batch "$BATCH" --accum "$ACCUM" --steps "$STEPS" --out "$OUT" $EXTRA
rc=$?
[ "$(md5sum "$CACHE_DIR/_clim_cache_gs2x.npz" | cut -c1-32)" = "$MD5_0" ] || echo "[train2x] WARNING: the climatology file changed during the run" >&2
if [ $rc -ne 0 ]; then
    echo "[train2x] training FAILED (exit $rc); resubmit the same spec to resume from $OUT/ckpt.pt" >&2
    exit $rc
fi
ls -la "$OUT" "$OUT/checkpoints"
echo "[train2x] training completed: $STEPS steps"
