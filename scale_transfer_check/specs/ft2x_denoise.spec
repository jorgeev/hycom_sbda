# One denoiser call per tile through the 2x FINE-TUNED pair at step FT_STEP (from the environment), on the
# 2x block-mean tiles only (96 tiles; same tiles, noise seeds and sigma ladder as video.spec, so the result
# pairs exactly with the native prior's). Merge with ft2x_merge.py and read with denoise_analyse.py.
PRIOR=video
SIGMAS="0.05 0.1 0.2 0.5 0.65 1 2 5 20"
VARIANTS="mean2"
BATCH=4
# FT_STEP sets both experts; FT_SMALL / FT_LARGE override one (any two fine-tuned snapshots pair: the pair check
# compares data and model settings, not the step). Tag: ft2x_s<step>, or ft2x_s<small>_l<large> when they differ.
FS=${FT_SMALL:-${FT_STEP:?set FT_STEP or FT_SMALL and FT_LARGE}}; FL=${FT_LARGE:-$FT_STEP}
if [ "$FS" = "$FL" ]; then LABEL=$FS; else LABEL=${FS}_l$FL; fi
SMALL="$ROOT/out/train2x/video_gs2x_tide_nt_small/checkpoints/ckpt_step$(printf '%07d' "$FS").pt"
LARGE="$ROOT/out/train2x/video_gs2x_tide_nt_large/checkpoints/ckpt_step$(printf '%07d' "$FL").pt"
EXTRA="--tag ft2x_s$LABEL"
