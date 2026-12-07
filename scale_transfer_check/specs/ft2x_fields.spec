# Example fields: the denoised windows themselves (--save-d) for the first box, 2x block-mean tiles, through
# the 2x FINE-TUNED pair at step FT_STEP. Same tiles and noise as ft2x_denoise.spec. Pair with
# ft2x_fields_native.spec (native pair, same tiles and noise); plot with ft2x_fields_plot.py.
PRIOR=video
SIGMAS="0.2 0.5 1 2"
VARIANTS="mean2"
BATCH=2
FT=$(printf '%07d' "${FT_STEP:?set FT_STEP}")
SMALL="$ROOT/out/train2x/video_gs2x_tide_nt_small/checkpoints/ckpt_step$FT.pt"
LARGE="$ROOT/out/train2x/video_gs2x_tide_nt_large/checkpoints/ckpt_step$FT.pt"
EXTRA="--limit-boxes 1 --save-d --tag fields_ft2x_s$FT_STEP"
