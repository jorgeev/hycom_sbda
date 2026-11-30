# Evaluating the two-expert video prior (no observation guidance)

New files beside the single-frame and conditional layers; nothing existing was
edited. The eval files import only `eval.kernels` from `eval/`.

| file | role |
|---|---|
| `diffusion/video_prior.py` | the prior as one object: load the pair, `d_fn(x, sigma)`, two-stage sampler, sigma guard, precision gate |
| `diffusion/data_video_lazy.py` | `ZarrVideoDataset` that reads frames on demand (no 66 GB preload) |
| `eval/gen_video.py` | generated + real windows -> `samples_video_<size>.npz` |
| `eval/kernels_video.py` | temporal numerics (pure numpy) |
| `eval/diagnostics_video.py` | metrics, figures, `summary.json`, `report.md` |
| `eval/expert_seam.py` | which expert denoises better at each sigma |
| `eval/sweep_summary_video.py` | one table over arms |
| `eval_video.slurm` | driver (lanes per GPU; also runs by hand with `bash`) |

Selftests (the first three need no store and no GPU):

```bash
python -m diffusion.video_prior --selftest
python -m eval.kernels_video --selftest
python -m eval.diagnostics_video --selftest
python -m diffusion.data_video_lazy --selftest      # reads 48 steps of the store
```

## What "unconditional" means here

No observation enters. The network is still told the calendar (second of day,
year fraction, longitude) and the tidal phase of every frame, so each generated
window belongs to a real start time. `gen_video` therefore pairs it with the
real window at that time and place: not to score it point by point (there is no
skill to expect), but so both sides sample the same hours, dates and places.

## Dates outside the training period: clamp the year fraction

The `tide_nt` experts were trained on 2017-01-01 .. 05-20, i.e. year fraction
<= 0.383. The validation split (05-26 .. 06-29) has 0.40 .. 0.49, values the
calendar embedding never saw. The large-sigma expert hardly notices; the
small-sigma expert breaks: at sigma 0.5 its denoising error on validation
windows is 6.2e-2 with the true year fraction and 3.5e-3 with it moved into the
trained range (large expert: 3.9e-3 either way). A wrong but in-range value
costs nothing measurable, so the label carries little information; it only
must not leave the range.

`--doy-clamp LO HI` (`eval.gen_video`, `eval.expert_seam`; `DOY_CLAMP="0 0.38"`
in the driver) clips the value given to the networks. The sample file keeps
the true `doy`; the clamp is recorded in `meta.sampler.doy_clamp`, and a trunk
made with one clamp is refused under another. Any later use on dates outside
January to May (the assimilation included) needs the same clamp, applied to
the `doy` entry of `calendar_ctx`'s output, until the experts are trained on a
full year.

Unclamped validation arms (`aws_runs/runs/tide_nt_eval/`) therefore measure the
out-of-range failure, not the prior; the clamped ones are in
`tide_nt_eval_clamp/`, and arms generated for training dates in
`tide_nt_eval_traindates/`.

## Sampling

`--sampler two_stage` (default): the config's 64-step Karras grid with the
candidate switch sigmas moved onto nodes (1.089 -> 1.0, 0.490 -> 0.5,
0.316 -> 0.3, plus whatever `--sigma-divide` asks for). The large-sigma expert
takes every step above the switch, the small-sigma expert every step below; a
step never calls both. Churn is capped so no call leaves the range an expert
was trained on.

The state at the first node (sigma 1.0, the "trunk") depends on the large
expert only. `--save-trunk` stores it; `--trunk-from` continues from it, so a
different switch or a different small-expert checkpoint costs only the calls
below sigma 1.0 (45 of 127 at switch 1.0). A run continued from a trunk is
bit-identical to the direct run.

`--sampler asis` is `diffusion.sample_video` unchanged (bit-identical, same
seeding), kept as the baseline: with the config's churn its first two calls are
at sigma 231 and 211, above the large expert's 200, and the steps around the
switch call both experts.

`--sampler vp` is `sda.vpsde.vp_sample` (the sampler the assimilation uses)
through the sigma guard: that sampler starts at sigma 1000, where the large
expert was never trained, and the guard answers with the Gaussian-prior
denoiser `x / (1 + sigma^2)` instead of the network.

## Files

`samples_video_<size>.npz`, normalised anomaly units (`x * std + clim_ref` is
physical):

```
gen_norm    (N, K, T, C, H, W) float32      truth_norm (N, T, C, H, W) float32
labels (N, T, L)  sod (N, T)  doy (N, T)  lon (N, H, W)        network inputs
starts (N,)  time_unix (N, T)  pos (N, 2)  mask (N, H, W)  lat (N, H, W)
std (C,)  is_log (C,)  clim_ref (C, NY, NX)  mask_full  lat_full  dx_m
vars, size, split, config_small, config_large, meta (JSON)
```

A file written with `--real-only` has no `gen_norm`; it serves as `--real-from`
(skip the store) and as `--floor-from` (real-vs-real reference).

Window starts use a stride with no common factor with 24, so every hour of the
day is sampled; patch positions default to a fixed 2 x 3 lattice, because the
per-pixel tidal fit needs the same place at many times.

## Reading the report

Every ratio is generated / real with a 90 % block-bootstrap interval (5-day
blocks) and, with `--floor-from`, the same ratio for real windows of another
split against the real windows of the file. For the `tide_nt` data the two
splits are different seasons (train 2017-01-01 .. 05-20, validation 05-26 ..
06-29): in normalised units the validation fields have std 1.16 (ssh_nt), 1.21
(sst), 1.46 (sss) and 0.34 / 0.41 (tau), against about 1 in training. So the
floor is a seasonal contrast plus sampling noise, not a noise level; the
bootstrap interval is the noise estimate.

* **std, spread of the window mean, PSD bands**: as in the single-frame
  reports, frames pooled inside a window and windows resampled. Bands stop at
  the tile span (465 km for a 256 patch, 930 km at full frame). The std pools
  every pixel of every window, so a few energetic samples carry it; a PSD band
  is the median spectrum over windows, i.e. the typical sample. When the
  generated samples differ a lot in energy the two disagree (full frame,
  step-90,000 pair: std 0.86 but PSD bands 0.25 to 0.4), and the PSD is the
  one that describes most samples.
* **hourly increment std**: the size of the tendency.
* **D(1 h)**: one minus the lag-1 correlation in a wavelength band. Above 1 =
  that scale changes too fast.
* **flicker**, D(2 h) / D(1 h): 4 for smooth evolution, 1 for frame-to-frame
  noise. Read it against the real column, which is 2 to 3.3 rather than 4.
  Generated `tau` is near 1 where real `tau` is 2 to 3.3, but that band holds
  at most 3 to 4 % of the `tau` variance and the forcing has no realistic
  signal there; the `tau` deficit that matters is at 40 km and above.
* **edge / middle frames**: RMS of the first and last frame against the others.
* **EKE**: geostrophic (from the SSH channel) and ageostrophic (uag, vag)
  separately; with `ssh_nt` they are not two parts of one velocity.
* **rotation of the velocity increments** against `-f`.
* **M2 / K1 in uag, vag** and **diurnal SST tendency**: whether the tidal-phase
  and calendar inputs are used. The tidal fit has one intercept per window;
  its coherence is bounded by the real-vs-real ceiling printed beside it.

`eval.expert_seam` is separate from sampling: it noises real windows and asks
both experts at every sigma. Where the two error curves cross is where the
switch belongs. On training-period windows, and on validation windows with the
year fraction clamped, the step-90,000 pair crosses at sigma 1.0 to 1.3 (across
the overlap the small expert's error is 13 to 29 % lower on training windows
and 1 to 20 % lower on clamped validation windows); without the clamp the
validation windows put the crossing at 0.02, which is the label failure above.

## Driver

```bash
sbatch eval_video.slurm                         # step-90000 pair, 256 patches
SIZE=full N=16 K=3 ARMS="ts_d0.1" sbatch eval_video.slurm
SMALLS="$(ls aws_runs/runs/tide_nt_small/*/checkpoints/ckpt_step00[1-9]0000.pt | tr '\n' ' ')" \
    ARMS="ts_d0.1" sbatch eval_video.slurm      # small-expert sweep from one trunk
EVALROOT=aws_runs/runs/tide_nt_eval_clamp DOY_CLAMP="0 0.38" STAGES="arms table" \
    sbatch eval_video.slurm                     # validation dates, clamped year fraction
```

The reference folders (`real_<split>/`) hold one file per size; the driver
passes the file, and `eval.diagnostics_video` / `eval.expert_seam` refuse a
folder with more than one.

Outputs under `aws_runs/runs/tide_nt_eval/`; knobs are listed in the script
header. `CACHE_DIR` defaults to `aws_runs/runs/cache`: the experts must be
evaluated with the climatology they were trained with, and the lazy dataset
refuses a cache that lacks an entry rather than fitting a new one.

Measured on one A100 (bf16): 0.13 s per sample per network call at 256
(17 GB at batch 8), 1.9 s at full frame 576 x 928 (17 GB per sample). A 256 arm
of 64 windows x 2 members is about 36 min (127 calls), about 13 min from a
trunk; a full-frame arm of 16 x 3 is about 3.2 h.

## For the assimilation layer (not built)

`VideoPrior.denoiser(ctx)` is the `d_fn(x, sigma)` that
`sda.guidance.GaussianGuidance` and `sda.vpsde.vp_sample` take as they are
(checked in the `video_prior` selftest on a 5-D state). `calendar_ctx` builds
`ctx` for any timestamps without a store window. Still to write there: 5-D
observation operators, a window case builder, a 5-D precision check. Note that
`grad_checkpoint` in the config does nothing in eval mode; use
`sda.guidance.wrap_checkpoint` on both experts.
