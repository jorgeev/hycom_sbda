#!/bin/bash
#SBATCH --job-name=hycom_eval_video
#SBATCH --output=logs/hycom_eval_video_%j.out
#SBATCH --error=logs/hycom_eval_video_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=1-00:00:00
#
# Evaluation of the two-expert video prior WITHOUT observation guidance:
# generate windows (eval.gen_video), compare with real ones
# (eval.diagnostics_video), tabulate the arms (eval.sweep_summary_video).
# See eval/README_video.md.
#
# As eval_aws.slurm: --gres takes the whole pool (never shrink it) and the lanes
# are pinned by hand. GPU 0 is held by an external process; check
# `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before choosing
# LANES, since squeue does not show non-SLURM processes.
#
# Usage: sbatch eval_video.slurm        (or `bash eval_video.slurm` by hand)
#   ROOT=aws_runs/runs
#   SMALLS="<ckpt> [<ckpt> ...]"   small-sigma expert checkpoint(s)
#   LARGES="<ckpt> [<ckpt> ...]"   large-sigma expert checkpoint(s)
#       every (small, large) pair is evaluated; defaults: the step-90000 pair
#   ARMS="ts_d0.5 ts_d1.0 ts_d0.3"  what to run for each pair:
#       ts_d<sigma>  two-stage sampler, switch at <sigma> (any value below 1.0)
#       ts_churn0    two-stage at DIVIDE with no churn
#       ts_fp32      two-stage at DIVIDE in fp32 instead of bf16
#       asis         diffusion.sample_video's sampler, unchanged (baseline)
#       vp           sda.vpsde.vp_sample (VP_STEPS, default 256) behind the guard
#   SIZE=256|full   N=<windows>   K=<members>   BATCH=<samples per call>
#   LANES="2 3"     GPUs, one lane each
#   STAGES="refs seam arms table"   drop words to skip stages
#   CONFIG=diffusion/configs/video_gulfstream_tide_nt_large.yaml  (for the refs)
#   REAL_SPLIT=val  FLOOR_SPLIT=train   split evaluated against / split used as
#       the real-vs-real floor (empty FLOOR_SPLIT = no floor)
#   GEN_EXTRA="..."  extra eval.gen_video options for every call
#   DOY_CLAMP="0 0.38"  clip the year fraction given to the networks to the range
#       they were trained on. NEEDED for dates outside the training period: the
#       tide_nt experts saw 2017-01-01..05-20 (year fraction <= 0.383) and the
#       small-sigma expert fails on larger values (the val split is 0.40..0.49).
#       Use a separate EVALROOT for clamped arms.
#   EVALROOT=$ROOT/tide_nt_eval     where everything is written:
#       $EVALROOT/real_{val,train}/samples_video_<size>.npz     real references
#       $EVALROOT/s<step>_l<step>/<arm>/samples_video_<size>.npz + figs_video_<size>/
#       $EVALROOT/s<step>_l<step>/seam_<size>/                  expert seam check
#       $EVALROOT/sweep_<size>.md                               table of all arms
#
# The two-stage arms of one LARGE checkpoint share the trajectory above sigma
# 1.0: the first pair's ts_d1.0 arm is run first and saves it (--save-trunk),
# every other ts_d* arm of that large expert starts from it (--trunk-from), so
# a small-expert checkpoint sweep costs about a third of a full sampling each.

source /conda/jvelasco/miniforge3/etc/profile.d/conda.sh
conda activate datorch

ROOT="${ROOT:-aws_runs/runs}"
SMALLS="${SMALLS:-$ROOT/tide_nt_small/video_gulfstream_tide_nt_small/checkpoints/ckpt_step0090000.pt}"
LARGES="${LARGES:-$ROOT/tide_nt_large/video_gulfstream_tide_nt_large/checkpoints/ckpt_step0090000.pt}"
ARMS="${ARMS:-ts_d0.5 ts_d1.0 ts_d0.3}"
SIZE="${SIZE:-256}"
LANES="${LANES:-2 3}"
STAGES="${STAGES:-refs seam arms table}"
CONFIG="${CONFIG:-diffusion/configs/video_gulfstream_tide_nt_large.yaml}"
EVALROOT="${EVALROOT:-$ROOT/tide_nt_eval}"
DIVIDE="${DIVIDE:-0.5}"
REAL_SPLIT="${REAL_SPLIT:-val}"
FLOOR_SPLIT="${FLOOR_SPLIT-train}"
GEN_EXTRA="${GEN_EXTRA:-}"
DOY_CLAMP="${DOY_CLAMP:-}"
CLAMP_OPT=(); [ -n "$DOY_CLAMP" ] && CLAMP_OPT=(--doy-clamp $DOY_CLAMP)
VP_STEPS="${VP_STEPS:-256}"
SEED="${SEED:-0}"
export CACHE_DIR="${CACHE_DIR:-$ROOT/cache}"
set -o pipefail

export MPLCONFIGDIR="${SLURM_TMPDIR:-$HOME/.cache}/matplotlib"
mkdir -p "$MPLCONFIGDIR" logs "$EVALROOT"
export PYTHONUNBUFFERED=1
JOB="${SLURM_JOB_ID:-manual$$}"
has() { [[ " $STAGES " == *" $1 "* ]]; }

echo "[eval_video] smalls=$SMALLS"
echo "[eval_video] larges=$LARGES"
echo "[eval_video] arms=$ARMS size=$SIZE lanes=$LANES stages=$STAGES out=$EVALROOT cache=$CACHE_DIR doy_clamp=${DOY_CLAMP:-none}"

python -m eval.kernels --selftest > /dev/null \
    && python -m eval.kernels_video --selftest > /dev/null \
    && CUDA_VISIBLE_DEVICES= python -m diffusion.video_prior --selftest > /dev/null \
    || { echo "[eval_video] a selftest FAILED" >&2; exit 1; }

# step of a checkpoint: from a ckpt_step<N>.pt name, else from the file
step_of() {
    local b; b=$(basename "$1")
    if [[ "$b" =~ ckpt_step([0-9]+)\.pt ]]; then echo "${BASH_REMATCH[1]}"; return; fi
    python - "$1" <<'PY'
import os, sys, torch
p = sys.argv[1]
p = p if p.endswith(".pt") else os.path.join(p, "ckpt.pt")
print(f"{int(torch.load(p, map_location='cpu', weights_only=False)['step']) + 1:07d}")
PY
}

GEN_OPTS=(--size "$SIZE" --seed "$SEED")
[ -n "${N:-}" ] && GEN_OPTS+=(--n "$N")
[ -n "${K:-}" ] && GEN_OPTS+=(--k "$K")
[ -n "${BATCH:-}" ] && GEN_OPTS+=(--batch "$BATCH")

# -- real references (CPU, read on demand from the store; minutes) -----------
if has refs; then
    for split in $REAL_SPLIT $FLOOR_SPLIT; do
        d="$EVALROOT/real_$split"
        if [ ! -f "$d/samples_video_${SIZE}.npz" ]; then
            CUDA_VISIBLE_DEVICES= python -m eval.gen_video --config "$CONFIG" --real-only \
                --split "$split" --out-dir "$d" --size "$SIZE" ${N:+--n "$N"} $GEN_EXTRA \
                || { echo "[eval_video] real reference ($split) FAILED" >&2; exit 1; }
        fi
    done
fi
REAL="$EVALROOT/real_$REAL_SPLIT"
[ -f "$REAL/samples_video_${SIZE}.npz" ] || { echo "[eval_video] no $REAL/samples_video_${SIZE}.npz (run the refs stage)" >&2; exit 1; }
FLOOR="$EVALROOT/real_${FLOOR_SPLIT:-none}"

arm_opts() {
    case "$1" in
        ts_d*)     echo "--sampler two_stage --sigma-divide ${1#ts_d}" ;;
        ts_churn0) echo "--sampler two_stage --sigma-divide $DIVIDE --s-churn 0" ;;
        ts_fp32)   echo "--sampler two_stage --sigma-divide $DIVIDE --precision fp32" ;;
        asis)      echo "--sampler asis --sigma-divide $DIVIDE" ;;
        vp)        echo "--sampler vp --sigma-divide $DIVIDE --vp-steps $VP_STEPS" ;;
        *)         echo "unknown arm $1" >&2; return 1 ;;
    esac
}

# one task = "<small>|<large>|<arm>|<trunk mode: save|from:<dir>|none>"
run_task() {
    local gpu="$1" small large arm trunk
    IFS='|' read -r small large arm trunk <<< "$2"
    local pair="s$(step_of "$small")_l$(step_of "$large")"
    local out="$EVALROOT/$pair/$arm"
    local opts; opts=$(arm_opts "$arm") || return 1
    local topt=()
    case "$trunk" in
        save)   topt=(--save-trunk) ;;
        from:*) topt=(--trunk-from "${trunk#from:}") ;;
    esac
    mkdir -p "$out"
    echo "[lane gpu$gpu] $pair/$arm trunk=$trunk"
    if [ ! -f "$out/samples_video_${SIZE}.npz" ] || { [ "$trunk" = save ] && [ ! -f "$out/trunk_${SIZE}.npz" ]; }; then
        CUDA_VISIBLE_DEVICES="$gpu" python -m eval.gen_video --small "$small" --large "$large" \
            --out-dir "$out" --real-from "$REAL" "${GEN_OPTS[@]}" "${CLAMP_OPT[@]}" $GEN_EXTRA $opts "${topt[@]}" || return 1
    fi
    if [ ! -f "$out/figs_video_${SIZE}/summary.json" ]; then
        python -m eval.diagnostics_video --samples "$out/samples_video_${SIZE}.npz" \
            --out "$out/figs_video_${SIZE}" \
            $([ -f "$FLOOR/samples_video_${SIZE}.npz" ] && echo "--floor-from $FLOOR/samples_video_${SIZE}.npz") || return 1
    fi
}

# run a list of tasks over the lanes, each lane sequential
run_phase() {
    local name="$1"; shift
    local tasks=("$@") lanes=($LANES) pids=() rc=0 li
    [ ${#tasks[@]} -eq 0 ] && return 0
    for li in "${!lanes[@]}"; do
        (
            lrc=0
            for ti in "${!tasks[@]}"; do
                [ $((ti % ${#lanes[@]})) -eq "$li" ] || continue
                run_task "${lanes[$li]}" "${tasks[$ti]}" || { echo "[lane gpu${lanes[$li]}] FAILED: ${tasks[$ti]}" >&2; lrc=1; }
            done
            exit $lrc
        ) > "logs/eval_video_${name}_gpu${lanes[$li]}_${JOB}.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    echo "[eval_video] phase $name finished, rc=$rc (logs/eval_video_${name}_gpu*_${JOB}.log)"
    return $rc
}

smalls=($SMALLS); larges=($LARGES)
rc=0

# -- expert seam + precision gate, first pair (short) --------------------------
if has seam; then
    pair="s$(step_of "${smalls[0]}")_l$(step_of "${larges[0]}")"
    lanes=($LANES)
    if [ ! -f "$EVALROOT/$pair/seam_${SIZE}/seam.json" ]; then
        CUDA_VISIBLE_DEVICES="${lanes[0]}" python -m eval.expert_seam --small "${smalls[0]}" \
            --large "${larges[0]}" --real-from "$REAL/samples_video_${SIZE}.npz" --out "$EVALROOT/$pair/seam_${SIZE}" "${CLAMP_OPT[@]}" \
            > "logs/eval_video_seam_${JOB}.log" 2>&1 || { echo "[eval_video] seam FAILED" >&2; rc=1; }
    fi
fi

# -- arms -------------------------------------------------------------------------
if has arms; then
    phase_a=(); phase_b=()
    for large in "${larges[@]}"; do
        trunk_dir=""
        if [[ " $ARMS " == *" ts_d"* ]]; then
            trunk_dir="$EVALROOT/s$(step_of "${smalls[0]}")_l$(step_of "$large")/ts_d1.0"
            phase_a+=("${smalls[0]}|$large|ts_d1.0|save")
        fi
        for small in "${smalls[@]}"; do
            for arm in $ARMS; do
                if [[ "$arm" == ts_d* ]]; then
                    [ "$small" = "${smalls[0]}" ] && [ "$arm" = ts_d1.0 ] && continue
                    phase_b+=("$small|$large|$arm|from:$trunk_dir")
                else
                    phase_b+=("$small|$large|$arm|none")
                fi
            done
        done
    done
    run_phase trunk "${phase_a[@]}" || rc=1
    run_phase arms "${phase_b[@]}" || rc=1
fi

if has table; then
    python -m eval.sweep_summary_video "$EVALROOT" --size "$SIZE" || rc=1
fi
echo "[eval_video] done, rc=$rc"
exit $rc
