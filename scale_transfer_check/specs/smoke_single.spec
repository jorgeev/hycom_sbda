# Smoke test: one box, two sigmas; the GPU output must equal the CPU reference computed on-prem.
PRIOR=single
SIGMAS="0.2 1.0"
BATCH=6
EXTRA="--limit-boxes 1 --save-d --tag smoke --check-against $ROOT/ref/denoise_single_ref.npz"
