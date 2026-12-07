# Denoised windows (--save-d) for the near-inertial example maps (ft2x_niw_maps.py): NATIVE pair, 2x tiles of the
# first two windows (12 boxes), large noise only. Same tiles and noise as niw_video.spec / video.spec.
PRIOR=video
SIGMAS="1 2 5"
VARIANTS="mean2"
BATCH=2
EXTRA="--limit-boxes 12 --save-d --tag niwfields_native"
