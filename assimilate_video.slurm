#!/bin/bash
#SBATCH --job-name=hycom_sda_video
#SBATCH --output=logs/hycom_sda_video_%j.out
#SBATCH --error=logs/hycom_sda_video_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=7-00:00:00
#
# Observation-guided sampling of 24 h sequences with the two-expert video prior:
# cases (sda.case_video), controls and guided ensembles (sda.assimilate_video),
# scores (sda.diagnostics_sda_video, eval.diagnostics_video). See
# sda/README_video.md.
#
# As eval_video.slurm: --gres takes the whole pool (never shrink it) and the
# lanes are pinned by hand. GPU 0 is held by an external process; check
# `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before choosing
# LANES, since squeue does not show non-SLURM processes.
#
# Usage: sbatch assimilate_video.slurm     (or `bash assimilate_video.slurm` by hand)
#   ROOT=aws_runs/runs
#   SMALL=<ckpt>  LARGE=<ckpt>      the expert pair (default: step 90000)
#   SPLITS="val train"              one case per split
#   N=8  SEQ_LEN=24  K=8            sequences per case, frames, members
#   PRIORS="hat_s3"                 <blend>_s<stride> of the window blending;
#                                   <blend> in hat|uniform|center; s6 = windows
#                                   side by side (no overlap)
#   OBS_ARMS="all"                  guided arms run for every prior:
#       all        every required term of the observing system
#       noswot     all but ssh_swot          swot    ssh_swot only
#       g<x>       all terms, --gamma-scale <x>  (default arm uses 2)
#       euler128   all terms, 128 Euler steps    vp   all terms, sda.vpsde (256 steps)
#       ""         controls only (the unguided gate)
#   SEQS="0,2,4,6"                  case entries to run (default: all)
#   LANES="1"                       GPUs, one lane each (tasks are dealt round robin)
#   STAGES="case free guided"       drop words to skip stages
#   OBS=sda/configs/gs_video_obs.yaml   CONFIG=<experts' YAML>
#   DOY_CLAMP="0 0.38"              year fraction given to the networks is clipped
#       to the range the experts saw (needed outside January to May; harmless inside)
#   SDAROOT=$ROOT/tide_nt_sda       where everything is written:
#       $SDAROOT/case_<split>/case_video_<size>.npz
#       $SDAROOT/s<step>_l<step>/<split>/<prior>/samples_sda_video_<size>_free.npz
#                                                 figs_prior_<size>/  (persistence, seams)
#       $SDAROOT/s<step>_l<step>/<split>/<prior>/<arm>/samples_sda_video_<size>.npz
#                                                 figs_sda_video_<size>/  figs_video_<size>/
#   SDA_EXTRA="..."                 extra sda.assimilate_video options, every call
#
# Memory and time on one A100 (bf16, 256 patch, 24 frames, stride 3 = 7 windows):
# unguided 0.135 s and 2 GB per member-window per call; guided with block
# checkpointing 0.41 s and 4.8 GB (34 GB for one member, all windows in one
# call). 127 calls: 2 min per control member, 6 min per guided member.

source /conda/jvelasco/miniforge3/etc/profile.d/conda.sh
conda activate datorch

ROOT="${ROOT:-aws_runs/runs}"
SMALL="${SMALL:-$ROOT/tide_nt_small/video_gulfstream_tide_nt_small/checkpoints/ckpt_step0090000.pt}"
LARGE="${LARGE:-$ROOT/tide_nt_large/video_gulfstream_tide_nt_large/checkpoints/ckpt_step0090000.pt}"
CONFIG="${CONFIG:-diffusion/configs/video_gulfstream_tide_nt_large.yaml}"
OBS="${OBS:-sda/configs/gs_video_obs.yaml}"
SDAROOT="${SDAROOT:-$ROOT/tide_nt_sda}"
SPLITS="${SPLITS:-val train}"
SIZE="${SIZE:-256}"
N="${N:-8}"
SEQ_LEN="${SEQ_LEN:-24}"
K="${K:-8}"
PRIORS="${PRIORS:-hat_s3}"
OBS_ARMS="${OBS_ARMS-all}"
SEQS="${SEQS:-}"
LANES="${LANES:-1}"
STAGES="${STAGES:-case free guided}"
DOY_CLAMP="${DOY_CLAMP-0 0.38}"
SDA_EXTRA="${SDA_EXTRA:-}"
SEED="${SEED:-0}"
FREE_BATCH="${FREE_BATCH:-4}"          # control: members per sampler call
FREE_MAX="${FREE_MAX:-28}"             # control: member-windows per network call
export CACHE_DIR="${CACHE_DIR:-$ROOT/cache}"
set -o pipefail

export MPLCONFIGDIR="${SLURM_TMPDIR:-$HOME/.cache}/matplotlib"
mkdir -p "$MPLCONFIGDIR" logs "$SDAROOT"
export PYTHONUNBUFFERED=1
JOB="${SLURM_JOB_ID:-manual$$}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
CLAMP_OPT=(); [ -n "$DOY_CLAMP" ] && CLAMP_OPT=(--doy-clamp $DOY_CLAMP)
SEQ_OPT=(); [ -n "$SEQS" ] && SEQ_OPT=(--sequences "$SEQS")

step_of() { local b; b=$(basename "$1"); [[ "$b" =~ ckpt_step([0-9]+)\.pt ]] && echo "${BASH_REMATCH[1]}" || echo "ckpt"; }
PAIR="s$(step_of "$SMALL")_l$(step_of "$LARGE")"

echo "[sda_video] pair=$PAIR splits=$SPLITS priors=$PRIORS arms=${OBS_ARMS:-none} n=$N k=$K frames=$SEQ_LEN seqs=${SEQS:-all} lanes=$LANES stages=$STAGES out=$SDAROOT doy_clamp=${DOY_CLAMP:-none}"

CUDA_VISIBLE_DEVICES= python -m diffusion.video_sequence --selftest > /dev/null \
    && CUDA_VISIBLE_DEVICES= python -m sda.obs_video --selftest > /dev/null \
    && CUDA_VISIBLE_DEVICES= python -m sda.case_video --selftest > /dev/null \
    || { echo "[sda_video] a selftest FAILED" >&2; exit 1; }

# -- cases (CPU; reads the store on demand, a few minutes each) ----------------
if has case; then
    for split in $SPLITS; do
        d="$SDAROOT/case_$split"
        if [ ! -f "$d/case_video_${SIZE}.npz" ]; then
            CUDA_VISIBLE_DEVICES= python -m sda.case_video --config "$CONFIG" --obs "$OBS" \
                --out-dir "$d" --n "$N" --seq-len "$SEQ_LEN" --split "$split" --size "$SIZE" \
                --seed "$SEED" 2>&1 | tee "$d.log" \
                || { echo "[sda_video] case ($split) FAILED" >&2; exit 1; }
        fi
    done
fi

prior_opts() {      # hat_s3 -> --blend hat --stride 3
    local blend="${1%_s*}" stride="${1##*_s}"
    echo "--blend $blend --stride $stride"
}
arm_opts() {
    case "$1" in
        all)      echo "" ;;
        noswot)   echo "--terms sst_sat,ssh_aviso,sst_l4,sss_l4,tau_x,tau_y" ;;
        swot)     echo "--terms ssh_swot" ;;
        g*)       echo "--gamma-scale ${1#g}" ;;
        euler128) echo "--order 1 --steps 128 --gamma-scale 1.2" ;;
        vp)       echo "--sampler vp --gamma-scale 1" ;;
        *)        echo "unknown arm $1" >&2; return 1 ;;
    esac
}
# arms that change the sampler need their own control
arm_free() { case "$1" in euler128|vp) echo "_$1" ;; *) echo "" ;; esac; }
arm_free_opts() {
    case "$1" in
        euler128) echo "--order 1 --steps 128" ;;
        vp)       echo "--sampler vp" ;;
        *)        echo "" ;;
    esac
}

# one task = "<split>|<prior>|<arm or 'free'>|<sampler tag for the control>"
run_task() {
    local gpu="$1" split prior arm
    IFS='|' read -r split prior arm <<< "$2"
    local case_f="$SDAROOT/case_$split/case_video_${SIZE}.npz"
    local pdir="$SDAROOT/$PAIR/$split/$prior"
    local popt; popt=$(prior_opts "$prior")
    local common=(--small "$SMALL" --large "$LARGE" --case "$case_f" --k "$K" --seed "$SEED"
                  "${CLAMP_OPT[@]}" "${SEQ_OPT[@]}" $popt $SDA_EXTRA)
    if [[ "$arm" == free* ]]; then
        local tag="${arm#free}" fopt
        fopt=$(arm_free_opts "${tag#_}")
        local out="$pdir/samples_sda_video_${SIZE}_free${tag}.npz"
        echo "[lane gpu$gpu] $split/$prior control${tag}"
        mkdir -p "$pdir"
        if [ ! -f "$out" ]; then
            CUDA_VISIBLE_DEVICES="$gpu" python -m sda.assimilate_video "${common[@]}" \
                --out-dir "$pdir" --out "$(basename "$out")" --guidance off \
                --member-batch "$FREE_BATCH" --max-batch "$FREE_MAX" $fopt || return 1
        fi
        if [ ! -f "$pdir/figs_prior_${SIZE}${tag}/summary_sda_video.json" ]; then
            python -m sda.diagnostics_sda_video --samples "$out" \
                --out "$pdir/figs_prior_${SIZE}${tag}" || return 1
        fi
        [ -f "$pdir/figs_video_${SIZE}${tag}/summary.json" ] \
            || python -m eval.diagnostics_video --samples "$out" --out "$pdir/figs_video_${SIZE}${tag}" \
            || echo "[lane gpu$gpu] eval.diagnostics_video failed on the control (not fatal)" >&2
        return 0
    fi
    local aopt; aopt=$(arm_opts "$arm") || return 1
    local out="$pdir/$arm"
    local free="$pdir/samples_sda_video_${SIZE}_free$(arm_free "$arm").npz"
    echo "[lane gpu$gpu] $split/$prior/$arm"
    mkdir -p "$out"
    if [ ! -f "$out/samples_sda_video_${SIZE}.npz" ]; then
        CUDA_VISIBLE_DEVICES="$gpu" python -m sda.assimilate_video "${common[@]}" \
            --out-dir "$out" --guidance on --member-batch 1 --grad-ckpt $aopt || return 1
    fi
    [ -f "$free" ] || { echo "[lane gpu$gpu] no control $free" >&2; return 1; }
    if [ ! -f "$out/figs_sda_video_${SIZE}/summary_sda_video.json" ]; then
        python -m sda.diagnostics_sda_video --samples "$out/samples_sda_video_${SIZE}.npz" \
            --control "$free" --out "$out/figs_sda_video_${SIZE}" || return 1
    fi
    [ -f "$out/figs_video_${SIZE}/summary.json" ] \
        || python -m eval.diagnostics_video --samples "$out/samples_sda_video_${SIZE}.npz" \
               --out "$out/figs_video_${SIZE}" \
        || echo "[lane gpu$gpu] eval.diagnostics_video failed on $arm (not fatal)" >&2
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
        ) > "logs/sda_video_${name}_gpu${lanes[$li]}_${JOB}.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    echo "[sda_video] phase $name finished, rc=$rc (logs/sda_video_${name}_gpu*_${JOB}.log)"
    return $rc
}

rc=0
free_tasks=(); guided_tasks=()
for split in $SPLITS; do
    for prior in $PRIORS; do
        free_tasks+=("$split|$prior|free")
        for arm in $OBS_ARMS; do
            tag=$(arm_free "$arm")
            [ -n "$tag" ] && free_tasks+=("$split|$prior|free$tag")
            guided_tasks+=("$split|$prior|$arm")
        done
    done
done
# a control shared by several arms is listed once
mapfile -t free_tasks < <(printf '%s\n' "${free_tasks[@]}" | awk '!seen[$0]++')

if has free; then run_phase free "${free_tasks[@]}" || rc=1; fi
if has guided; then run_phase guided "${guided_tasks[@]}" || rc=1; fi

echo "[sda_video] done, rc=$rc. Reports: $SDAROOT/$PAIR/<split>/<prior>/figs_prior_${SIZE}/report_sda_video.md and .../<arm>/figs_sda_video_${SIZE}/report_sda_video.md"
exit $rc
