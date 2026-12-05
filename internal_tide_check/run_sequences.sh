#!/bin/bash
# All wave diagnostics of the 24 h SBDA sequences for one run (CPU only, about 20 minutes):
#
#     bash internal_tide_check/run_sequences.sh <out dir> <run name>
#
# <run name> is a folder under aws_runs/runs holding s0090000_l0090000/{train,val}/hat_s3/
# (tide_nt_sda_nocap, tide_nt_sda, tide_nt_sda_chain). Tables go to <out dir>/tables_*.txt.
set -euo pipefail
OUT=$1; RUN=$2
PY=${PY:-/conda/jvelasco/miniforge3/envs/datorch/bin/python}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p "$OUT"
D=internal_tide_check
$PY $D/sda_compute.py     "$OUT" "$RUN" 2>&1 | tee "$OUT/tables_sda_compute.txt"
$PY $D/sda_analyse.py     "$OUT"        2>&1 | tee "$OUT/tables_sda_sealevel.txt"
$PY $D/sda_swath.py       "$OUT" "$RUN" 2>&1 | tee "$OUT/tables_sda_swath.txt"
$PY $D/sda_plot.py        "$OUT" "$RUN"
$PY $D/sda_plot24.py      "$OUT" "$RUN" 2>&1 | tee "$OUT/tables_sda_ratio24.txt"
$PY $D/sda_uv_compute.py  "$OUT" "$RUN" 2>&1 | tee "$OUT/tables_sda_uv_compute.txt"
$PY $D/sda_uv_analyse.py  "$OUT"        2>&1 | tee "$OUT/tables_sda_velocity.txt"
$PY $D/sda_uv_plot.py     "$OUT" "$RUN"
$PY $D/niw_sda_compute.py "$OUT" "$RUN" 2>&1 | tee "$OUT/tables_niw_compute.txt"
$PY $D/niw_sda_analyse.py "$OUT" "$RUN" 2>&1 | tee "$OUT/tables_niw_sda.txt"
$PY $D/niw_sda_maps.py    "$OUT" "$RUN" 2>&1 | tee "$OUT/tables_niw_maps.txt"
echo "done: $RUN -> $OUT"
