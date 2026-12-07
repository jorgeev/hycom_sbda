# Chained-window SBDA on the 2x grid with the 2x FINE-TUNED experts, validation dates. Steps from the environment:
# FT_SMALL and FT_LARGE (FT_STEP sets both). Case: chain2x_case.py --store2x (island filled and ocean, climatology of
# the fine-tuned experts; same days, places and observations as tide_nt_sda_chain_2x). Sampler settings and the
# chain's error tables as chain2x_train.spec, so the run compares with tide_nt_sda_chain_2x and the native run.
source "$(dirname "${BASH_SOURCE[0]}")/chain2x_rep.inc"
FS=${FT_SMALL:-${FT_STEP:?set FT_STEP or FT_SMALL and FT_LARGE}}; FL=${FT_LARGE:-$FT_STEP}
SMALL="$ROOT/out/train2x/video_gs2x_tide_nt_small/checkpoints/ckpt_step$(printf '%07d' "$FS").pt"
LARGE="$ROOT/out/train2x/video_gs2x_tide_nt_large/checkpoints/ckpt_step$(printf '%07d' "$FL").pt"
PAIR=$(printf 's%07d_l%07d' "$FS" "$FL")
RUN=tide_nt_sda_chain_2xft
SPLIT=val
K=8
MEMBER_BATCH=4
SDA_ARGS="$SDA_BASE"
