# Internal tide in the ageostrophic velocities through the video prior: M2 amplitude of ssh_nt, uag, vag
# for truth, noisy input and denoised output, on native and 2x-subsampled tiles. Same tiles, noise seeds
# and sigma ladder as tide_video.spec. Needs inputs/lat_video.npy (written by pack_inputs.py).
PRIOR=video
SCRIPT=tide_uv_compute.py
SIGMAS="0.05 0.1 0.2 0.5 0.65 1 2 5 20"
BATCH=8
