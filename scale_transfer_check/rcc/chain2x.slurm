#!/bin/bash
#SBATCH --job-name=hycom_chain2x
#SBATCH --output=logs/hycom_chain2x_%j.out
#SBATCH --error=logs/hycom_chain2x_%j.err
#SBATCH --partition=leep_q
#SBATCH --gres=gpu:3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=12:00:00
# Chained-window SBDA (sda.assimilate_chain) on a case file, on RCC: the unguided control and
# the guided ensemble of one case, sequences dealt over the job's GPUs, one process per GPU.
# Submit from the run root (~/scratch/hycom_sbda), which holds
#   code/        this branch (driver, specs)
#   code_chain/  sda/ and diffusion/ of the checkout that has sda/assimilate_chain.py
#   ckpt/ cache/ venv/ logs/     as for denoise.slurm
#   cases/<run>/case_<split>/case_video_256.npz
#
#     sbatch --export=ALL,SPEC=chain2x_train code/scale_transfer_check/rcc/chain2x.slurm
#     sbatch --export=ALL,SPEC=chain2x_smoke --gres=gpu:1 --time=01:00:00 code/scale_transfer_check/rcc/chain2x.slurm
#
# One spec per run in code/scale_transfer_check/specs/<name>.spec:
#   RUN, SPLIT            output root and case split
#   CASE_RUN              run whose case is used (default RUN)
#   K, SEQS, NSEQ         members, case entries ("0,3"; default all NSEQ = 8)
#   STAGES                "free guided" (control, guided); "blend" = the blended run of the same case
#                         (sda.assimilate_video, guided), the pilot of a chain with --pilot
#   BLEND_RUN             output root of the blend stage (default <RUN>_blend)
#   BLEND_MEMBER_BATCH    members per call in the blend stage (default MEMBER_BATCH; 2 members of a
#                         24 h sequence take 66 GB at 256)
#   ARM                   folder of the guided ensemble (default all)
#   SDA_ARGS, CHAIN_ARGS  options of sda.assimilate_video / sda.assimilate_chain
# Output, in the layout of aws_runs/runs/tide_nt_sda_chain:
#   out/<RUN>/<PAIR>/<SPLIT>/hat_s3/samples_sda_video_256_free.npz
#   out/<RUN>/<PAIR>/<SPLIT>/hat_s3/<ARM>/samples_sda_video_256.npz
#   out/<BLEND_RUN>/<PAIR>/<SPLIT>/hat_s3/<ARM>/samples_sda_video_256.npz     (blend stage)
#   (PAIR s0090000_l0090000 for the native experts; a spec with SMALL / LARGE sets its own)
# Members are kept one file each (<output>.shards/) until a stage is complete, so a resubmitted
# job continues. A sequence whose sampling fails (the chain refuses a sample that left the data
# range) is reported and skipped; the stage then merges the sequences that are complete and
# keeps the member files.
set -uo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
PY="$ROOT/venv/bin/python"
SPEC="${SPEC:?give SPEC=<name>}"
RUN=""; SPLIT=""; CASE_RUN=""; BLEND_RUN=""; BLEND_MEMBER_BATCH=""; K=8; SEQS=""; NSEQ=8; STAGES="free guided"; MEMBER_BATCH=4; ARM=all
SDA_ARGS="--blend hat --stride 3 --gamma-rows 2 --doy-clamp 0 0.38"; CHAIN_ARGS=""
# experts (a spec may set SMALL, LARGE and PAIR, the folder named after them; default the native pair)
SMALL="$ROOT/ckpt/video_small_ckpt_step0090000.pt"; LARGE="$ROOT/ckpt/video_large_ckpt_step0090000.pt"; PAIR=s0090000_l0090000
source "$ROOT/code/scale_transfer_check/specs/$SPEC.spec"
for f in "$SMALL" "$LARGE"; do [ -s "$f" ] || { echo "[chain2x] missing checkpoint $f" >&2; exit 1; }; done
CASE="$ROOT/cases/${CASE_RUN:-$RUN}/case_$SPLIT/case_video_256.npz"
PDIR="$ROOT/out/$RUN/$PAIR/$SPLIT/hat_s3"
BDIR="$ROOT/out/${BLEND_RUN:-${RUN}_blend}/$PAIR/$SPLIT/hat_s3"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/code_chain"
cd "$ROOT/code_chain"
mkdir -p "$PDIR/$ARM" "$ROOT/logs"
# The GPUs of this job are the ones SLURM names in CUDA_VISIBLE_DEVICES. This cluster does not
# hide the others (ConstrainDevices = no): nvidia-smi lists every card of the node, including
# cards of other jobs, so the list must never be taken from it.
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "[chain2x] no GPU allocated (CUDA_VISIBLE_DEVICES is empty)" >&2; exit 1; }
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
NG=${#GPUS[@]}
nvidia-smi --query-gpu=index,name,memory.used,driver_version --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES"
if [ -n "$SEQS" ]; then IFS=',' read -r -a ALL <<< "$SEQS"; else ALL=($(seq 0 $((NSEQ - 1)))); fi
echo "[chain2x] spec $SPEC: run $RUN split $SPLIT arm $ARM k $K seqs ${ALL[*]} stages $STAGES on $NG GPUs"
echo "[chain2x] options: $SDA_ARGS $CHAIN_ARGS"
echo "[chain2x] sda.assimilate_chain sha256 $(sha256sum sda/assimilate_chain.py | cut -c1-16)"
echo "[chain2x] small $SMALL"; echo "[chain2x] large $LARGE"; echo "[chain2x] case $CASE"
COMMON=(--small "$SMALL" --large "$LARGE" --cache-dir "$ROOT/cache" --case "$CASE" --k "$K" --seed 0)

stage() {       # stage <free|guided|blend>: every GPU takes its share of the sequences, one at a time
    local name="$1" pids=() opts out mod=sda.assimilate_chain cargs="$CHAIN_ARGS" mb="$MEMBER_BATCH"
    if [ "$name" = blend ]; then
        mkdir -p "$BDIR/$ARM"; mod=sda.assimilate_video; cargs=""; mb="${BLEND_MEMBER_BATCH:-$MEMBER_BATCH}"
        out="$BDIR/$ARM/samples_sda_video_256.npz"
        opts=(--out-dir "$BDIR/$ARM" --guidance on)
    elif [ "$name" = free ]; then
        out="$PDIR/samples_sda_video_256_free.npz"
        opts=(--out-dir "$PDIR" --out samples_sda_video_256_free.npz --guidance off)
    else
        out="$PDIR/$ARM/samples_sda_video_256.npz"
        opts=(--out-dir "$PDIR/$ARM" --guidance on)
    fi
    [ -f "$out" ] && { echo "[chain2x] stage $name: $out exists, nothing to do"; return 0; }
    for a in "${!GPUS[@]}"; do
        (
            for j in "${!ALL[@]}"; do
                [ $((j % NG)) -eq "$a" ] || continue
                # --shard 0/1: sample, leave the member files, do not merge
                # shellcheck disable=SC2086
                CUDA_VISIBLE_DEVICES="${GPUS[$a]}" "$PY" -m "$mod" "${COMMON[@]}" $SDA_ARGS $cargs \
                    "${opts[@]}" --member-batch "$mb" --grad-ckpt --sequences "${ALL[$j]}" --shard 0/1 \
                    || echo "[chain2x] stage $name: sequence ${ALL[$j]} FAILED"
            done
        ) > "$ROOT/logs/chain2x_${SPEC}_${name}_gpu${a}_${SLURM_JOB_ID:-manual}.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p"; done
    local ok=() bad=() s n
    for s in "${ALL[@]}"; do
        n=$(ls "${out%.npz}.shards"/seq$(printf '%03d' "$s")_m*.npy 2>/dev/null | wc -l)
        if [ "$n" -ge "$K" ]; then ok+=("$s"); else bad+=("$s"); fi
    done
    echo "[chain2x] stage $name: complete sequences: ${ok[*]:-none}; incomplete: ${bad[*]:-none}"
    [ ${#ok[@]} -gt 0 ] || return 1
    local keep=(); [ ${#bad[@]} -gt 0 ] && keep=(--keep-shards)
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PY" -m "$mod" "${COMMON[@]}" $SDA_ARGS $cargs \
        "${opts[@]}" --grad-ckpt --sequences "$(IFS=,; echo "${ok[*]}")" --merge-only "${keep[@]}" || return 1
    [ ${#bad[@]} -eq 0 ]
}

rc=0
for s in $STAGES; do
    t0=$(date +%s)
    stage "$s" || rc=1
    echo "[chain2x] stage $s finished rc=$rc in $(( ($(date +%s) - t0) / 60 )) min"
done
ls -la "$PDIR" "$PDIR/$ARM"
exit $rc
