# Near-inertial velocity kept by the 2x FINE-TUNED pair at step FT_STEP, 2x block-mean tiles only; same tiles,
# seeds and sigmas as niw_video.spec (pairs with its mean2 rows). See ft2x_denoise.spec.
PRIOR=video
SCRIPT=niw_compute.py
SIGMAS="0.05 0.1 0.2 0.5 1 2 5"
VARIANTS="mean2"
BATCH=4
FT=$(printf '%07d' "${FT_STEP:?set FT_STEP}")
SMALL="$ROOT/out/train2x/video_gs2x_tide_nt_small/checkpoints/ckpt_step$FT.pt"
LARGE="$ROOT/out/train2x/video_gs2x_tide_nt_large/checkpoints/ckpt_step$FT.pt"
EXTRA="--tag ft2x_s$FT_STEP"
