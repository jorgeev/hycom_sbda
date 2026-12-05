# Smoke test: one box, one sigma per expert; the GPU output must equal the CPU reference computed on-prem.
PRIOR=video
SIGMAS="0.2 1.0"
BATCH=2
EXTRA="--limit-boxes 1 --save-d --tag smoke --check-against $ROOT/ref/denoise_video_ref.npz"
