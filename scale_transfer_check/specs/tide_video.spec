# Internal tide through the video prior: M2 amplitude of ssh_nt for truth, noisy input and denoised output,
# on native and 2x-subsampled tiles. Same tiles and noise seeds as video.spec; 20 probes what the prior
# supplies when the input is almost pure noise.
PRIOR=video
SCRIPT=tide_compute.py
SIGMAS="0.05 0.1 0.2 0.5 0.65 1 2 5 20"
BATCH=8
