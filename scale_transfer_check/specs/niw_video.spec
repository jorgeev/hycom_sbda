# Near-inertial velocity kept by the NATIVE pair (step 90,000) on native and 2x block-mean tiles
# (niw_compute.py; truth from niw_truth.py -> inputs/niw_video.npz). Same tiles and noise seeds as tide_uv_video.spec.
PRIOR=video
SCRIPT=niw_compute.py
SIGMAS="0.05 0.1 0.2 0.5 1 2 5"
VARIANTS="native mean2"
BATCH=4
