# Denoised windows for the near-inertial example maps through the 2x FINE-TUNED pair at step FT_STEP; pairs with
# niw_fields_native.spec (same tiles, noise, sigmas).
PRIOR=video
SIGMAS="1 2 5"
VARIANTS="mean2"
BATCH=2
FT=$(printf '%07d' "${FT_STEP:?set FT_STEP}")
SMALL="$ROOT/out/train2x/video_gs2x_tide_nt_small/checkpoints/ckpt_step$FT.pt"
LARGE="$ROOT/out/train2x/video_gs2x_tide_nt_large/checkpoints/ckpt_step$FT.pt"
EXTRA="--limit-boxes 12 --save-d --tag niwfields_ft2x_s$FT_STEP"
