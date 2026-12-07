# Internal tide in the ageostrophic velocities (tide_uv_compute.py) through the 2x FINE-TUNED pair at step
# FT_STEP, 2x block-mean tiles only; same tiles, seeds and sigmas as tide_uv_video.spec. See ft2x_denoise.spec.
PRIOR=video
SCRIPT=tide_uv_compute.py
SIGMAS="0.05 0.1 0.2 0.5 0.65 1 2 5 20"
VARIANTS="mean2"
BATCH=4
FT=$(printf '%07d' "${FT_STEP:?set FT_STEP}")
SMALL="$ROOT/out/train2x/video_gs2x_tide_nt_small/checkpoints/ckpt_step$FT.pt"
LARGE="$ROOT/out/train2x/video_gs2x_tide_nt_large/checkpoints/ckpt_step$FT.pt"
EXTRA="--tag ft2x_s$FT_STEP"
