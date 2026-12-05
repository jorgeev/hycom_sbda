# tide_uv_compute.py on the 16 VALIDATION-date full-frame windows (inputs_video_val.npz, from pack_video.py);
# year fraction clipped to 0.38, as in the SBDA runs. Same tiles, sigma ladder and seeds as the training-date run.
PRIOR=video
SCRIPT=tide_uv_compute.py
INPUTS=inputs_video_val.npz
SIGMAS="0.05 0.1 0.2 0.5 0.65 1 2 5 20"
BATCH=8
EXTRA="--tag val_clamp --doy-clamp 0 0.38"
