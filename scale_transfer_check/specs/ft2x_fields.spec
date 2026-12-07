# Example fields: the denoised windows themselves (--save-d) for the first box, 2x block-mean tiles, through
# the 2x FINE-TUNED pair at step FT_STEP. Same tiles and noise as ft2x_denoise.spec. Pair with
# ft2x_fields_native.spec (native pair, same tiles and noise); plot with ft2x_fields_plot.py.
PRIOR=video
SIGMAS="0.2 0.5 1 2"
VARIANTS="mean2"
BATCH=2
# FT_STEP sets both experts; FT_SMALL / FT_LARGE override one (any two fine-tuned snapshots pair: the pair check
# compares data and model settings, not the step). Tag: ft2x_s<step>, or ft2x_s<small>_l<large> when they differ.
FS=${FT_SMALL:-${FT_STEP:?set FT_STEP or FT_SMALL and FT_LARGE}}; FL=${FT_LARGE:-$FT_STEP}
if [ "$FS" = "$FL" ]; then LABEL=$FS; else LABEL=${FS}_l$FL; fi
SMALL="$ROOT/out/train2x/video_gs2x_tide_nt_small/checkpoints/ckpt_step$(printf '%07d' "$FS").pt"
LARGE="$ROOT/out/train2x/video_gs2x_tide_nt_large/checkpoints/ckpt_step$(printf '%07d' "$FL").pt"
EXTRA="--limit-boxes 1 --save-d --tag fields_ft2x_s$LABEL"
