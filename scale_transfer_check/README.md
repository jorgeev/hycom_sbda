# scale_transfer_check — do the current priors transfer to 2x-subsampled fields?

Analysis code (2026-12-04). Idea under test: run SBDA on a ~930 km footprint by subsampling
fields and observations 2x and reusing the existing priors, with no retraining. The priors have
no input that tells them the grid spacing, so this only works if they denoise a subsampled
field as well as a native one.

## Method

Real full frames, normalised at native resolution with each prior's own climatology and std,
are cut into 256x256 tiles from the same 512x512 boxes (`tiles.py`):

| variant | tile | footprint |
|---|---|---|
| `native` | the box's four quadrants | 466 km |
| `mean2` | 2x2 block mean of the box | 931 km |
| `skip2` | every second pixel of the box | 931 km |

Each tile is noised at a ladder of sigmas and handed to the denoiser once (fp32, seeded noise):
`MSE = mean (D(x0 + sigma*eps, sigma) - x0)^2` per channel.

A raw error ratio is not interpretable, because subsampled tiles have other spectra. Each error
is divided by a linear anchor computed from the tiles (orthonormal DCT, population spectrum `S`):

- `E_match = mean_k S sigma^2 / (S + sigma^2)`: best DCT-diagonal filter knowing that population;
- `A = E_match / MSE`: the prior's advantage over that filter;
- `P = A_native / A_sub`: **transfer penalty** (1 = transfers perfectly);
- `P_lin`: the same penalty for a linear prior that keeps the native spectrum.

Decision rule, fixed before the run, for sigma 0.05 to 5: `P <= 1.25` on every channel means the
shortcut is viable; `P >= 2` on sea level means it is not; in between is marginal.

## Sample

- Single-frame prior `prior_gulfstream_256_anneal_ft_hisig`, step 1,260,000, EMA: 8 training
  hours and 8 validation hours, 6 boxes per frame (96 subsampled, 384 native tiles).
- Two-expert video prior, step 90,000, EMA, switch at sigma 0.5: 16 training-date windows of
  6 hourly frames, 6 boxes per window (96 subsampled, 384 native tiles).

## Run

Inputs are packed on-prem; the denoiser runs on a GPU (here RCC `leep_q`, because the on-prem
A100s were busy); the analysis runs on-prem.

```bash
OUT=aws_runs/analysis/scale_transfer_2026-12-04
python scale_transfer_check/pack_inputs.py $OUT/inputs          # inputs_single.npz, inputs_video.npz

# on RCC, run root ~/scratch/hycom_sbda holding code/ ckpt/ cache/ inputs/ ref/ out/ logs/ venv/
bash code/scale_transfer_check/rcc/setup_env.sh ~/scratch/hycom_sbda     # once (torch 2.8.0 cu128)
sbatch --export=ALL,SPECS="smoke_single smoke_video" --time=00:15:00 code/scale_transfer_check/rcc/denoise.slurm
sbatch --export=ALL,SPECS="single video" code/scale_transfer_check/rcc/denoise.slurm

# back on-prem, with out/denoise_{single,video}.npz copied into $OUT
python scale_transfer_check/denoise_analyse.py $OUT             # tables, fig_scale_transfer.png
```

The smoke specs compare the GPU output with a CPU reference computed on-prem
(`denoise_compute.py ... --limit-boxes 1 --save-d --tag ref`); they agreed to 6e-4 relative.
`specs/*.spec` hold the sigma ladder and options of each run.

## Findings

Both priors fail the rule on sea level, on every date set and with either way of subsampling.

| prior, dates | sea-level penalty P (range over sigma 0.05-5) | other six channels |
|---|---|---|
| single-frame, training dates | 5.3 (3.5-8.0) | 1.39-1.55 |
| single-frame, validation dates | 3.3 (2.4-4.2) | 1.13-1.40 |
| video, training dates | 4.8 (2.7-9.0) | 1.55-1.76 |

- **Sea level loses the prior's whole advantage.** On native tiles the single-frame prior is
  2.7-3.8 times better than the matched linear filter (training dates) and the video prior
  3.9-7.5 times. On subsampled tiles they are at 0.3-1.1 and 0.8-1.5: at or below a plain
  linear filter. Raw error is 5-19 times the native error.
- **It is worse than a wrong spectrum alone explains.** A linear prior that keeps the native
  spectrum would pay 1.7-1.9 on sea level; the networks pay 3-5.
- **The mechanism is over-smoothing.** At sigma 0.5 the denoised sea level keeps 18-44 %
  (single-frame) and 19-64 % (video) of the true power at pixel wavelengths of 8-32 px, which
  is 29-115 km on the subsampled grid; on native tiles it keeps 77-100 %.
- **The other channels are marginal, not broken**: 1.1-1.8 on average. In the single-frame
  prior only `tau_x` touches 2, at sigma 0.05; in the video prior several channels exceed 2
  at sigma <= 0.5, where the small expert works (up to 3.7 for the wind stress).
- **Block mean and every-second-pixel give the same answer** (sea level 5.3 vs 5.0, 3.3 vs 3.2,
  4.8 vs 4.7).
- In the video prior the small expert (sigma <= 0.5) is hit harder on sea level (5.9-9.0) than
  the large one (2.7-4.0 at sigma 0.65-5); the step in the curves at 0.5-0.65 is the switch.

So subsampling without retraining is not viable for anything that depends on sea level (SWOT,
the internal tide). The modest penalties on the other channels suggest a short fine-tune on 2x
filtered data is the cheap way to get the larger footprint; the no-retraining alternative is
native-resolution denoising in overlapping tiles with the guidance on the full field.

Checks: packed frames reproduce the saved eval patches (max difference 2.6e-6); GPU and CPU
outputs agree to 6e-4; the native error of the single-frame prior, averaged over the training
sigma distribution, is 0.20 on validation dates against a logged validation loss of 0.22-0.24;
the video prior's native error at sigma 0.5 is 2.8e-3, in line with the 3.5e-3 of
`eval/README_video.md`.

Limits: one denoiser call is not a guided run; `P` assumes a retrained prior would keep the
same advantage over the linear filter at the coarser scale; the anchors are spatial only, so
they ignore what the video prior gains from time; the video prior was tested on training dates
only; fp32 here, bf16 in the SBDA runs.

Outputs (not in git): `aws_runs/analysis/scale_transfer_2026-12-04/` (`denoise_*.npz`,
`tables.txt`, `fig_scale_transfer.png`, `inputs/`, `ref/`, job logs).

## Internal tide through the video prior (`tide_compute.py`, `tide_analyse.py`)

Follow-up: can the semidiurnal internal tide be extracted from what the video prior returns,
at native resolution and on the subsampled grid? Same tiles, seeds and denoiser call as above;
the M2 complex amplitude of `ssh_nt` (6-frame fit, as in `internal_tide_check/`) is computed for
the truth window, the noisy window and the denoised window, and compared in bands of physical
wavelength. Skill = 1 - error power / truth power. Run with `SPECS="tide_video"`, then
`python scale_transfer_check/tide_analyse.py $OUT`.

Band 140-250 km (mode-1 wave near 183 km; true amplitude 6.5 mm rms, travelling south):

| sigma (noise per pixel) | native: fit on noisy input | native: denoised | subsampled: fit on noisy input | subsampled: denoised |
|---|---|---|---|---|
| 0.05 (13 mm) | 0.93 | 0.97 | 0.76 | 0.86 |
| 0.1 (26 mm) | 0.69 | 0.94 | 0.02 | 0.76 |
| 0.2 (53 mm) | -0.25 | 0.87 | -2.97 | 0.64 |
| 0.5 (132 mm) | -6.9 | 0.72 | -22.8 | 0.34 |

- **The truth is unchanged by subsampling**: 6.5 mm (native tiles) against 6.6 mm (subsampled),
  and the fit of the block-mean field equals the block mean of the fit to 1e-3 mm.
- **At native resolution the prior keeps the tide**: skill 0.87-0.97 up to sigma 0.2, amplitude
  within 5 %, southward travel kept (-0.23 to -0.25, truth -0.25). It recovers a 6.5 mm wave
  from frames with 53 mm of noise per pixel, where the fit alone fails.
- **On the subsampled grid it is still there but damaged**: skill 0.64-0.86, amplitude 18-23 %
  low, pattern correlation 0.80-0.94 (native 0.94-0.99), southward travel fading with noise
  (-0.23, -0.19, -0.16; truth -0.23).
- A subsampled tile has four times fewer pixels per unit area, so at equal noise per pixel it
  holds less information. If observations are averaged onto the coarse grid their noise
  halves; comparing subsampled at sigma with native at 2 sigma, the error is still about twice
  as large (0.14 against 0.06, 0.24 against 0.13).
- **Above sigma 0.5 (large expert) the skill collapses on both grids** (native 0.28 at 0.65,
  negative from 2): the denoised window then carries semidiurnal-band content 1.1-1.8 times
  the true amplitude that is not the real wave. The tide is decided by the small expert.
- At sigma 20, where the input is almost pure noise, the native output still correlates 0.28
  with the true wave (subsampled 0.07): on these training dates the prior carries part of the
  wave by itself.

Limits: 16 training-date windows; 6-frame fit (valid above ~120 km); one denoiser call, not a
sampling run. Outputs: `tide_video.npz`, `tables_tide.txt`, `fig_tide_video.png` in the same
analysis folder.

## Tidal velocity through the video prior (`tide_uv_compute.py`, `tide_uv_analyse.py`)

Same tiles, noise seeds and denoiser call as the sea-level run above, now for the semidiurnal
amplitude of `uag` and `vag`, and for the agreement between the denoised velocity and the wave
in the denoised sea level (linear-wave relations of `internal_tide_check/uv_analyse.py`). Run
with `SPECS="tide_uv_video"` (needs `inputs/lat_video.npy`, written by `pack_inputs.py`), then
`python scale_transfer_check/tide_uv_analyse.py $OUT`.

Band 140-250 km, true amplitude 5.8 / 6.3 cm/s on both grids. Skill of the semidiurnal velocity:

| sigma | native: noisy input | native: denoised | subsampled: noisy input | subsampled: denoised | sea level, native / subsampled |
|---|---|---|---|---|---|
| 0.2 | 0.995 | 0.996 | 0.98 | 0.98 | 0.87 / 0.64 |
| 0.5 | 0.965 | 0.987 | 0.88 | 0.93 | 0.72 / 0.33 |
| 1 | 0.86 | 0.95 | 0.54 | 0.87 | 0.17 / -0.17 |
| 2 | 0.44 | 0.905 | -0.83 | 0.79 | -0.24 / -0.67 |
| 5 | -2.5 | 0.83 | -11 | 0.68 | -0.90 / -1.3 |
| 20 | -54 | 0.67 | -187 | 0.36 | -2.2 / -3.1 |

- **The tidal velocity survives subsampling far better than sea level.** Up to sigma 0.5 the
  skill stays at 0.93 or above on the subsampled grid; the amplitude is kept within 5 % and
  the rotary ratio is unchanged (4.4-4.8, truth 4.7). The error is still 2 to 5 times the
  native one (0.016 against 0.004 at sigma 0.2, 0.21 against 0.095 at sigma 2).
- Below sigma 0.5 this says little about the prior: a 6 cm/s wave is far above 0.9-9 cm/s of
  pixel noise once averaged over the band, and the fit on the noisy input alone already
  gives 0.88-1.00. The prior matters from sigma 1 up, where it holds 0.79-0.95 against
  -0.83 to 0.86 without it.
- **On the subsampled grid velocity and sea level stop agreeing in amplitude**: the two-term
  fit of the denoised velocity on the denoised sea level gives a, b = 1.3, 1.5 at sigma 0.1-0.2
  (truth and native: 0.9-1.0), because the prior damps the wave in sea level by about 20 %
  and leaves it in the velocity. Their coherence is not lower (0.64, truth 0.60).
- At high noise the agreement fades on both grids (native a, b = 0.5 at sigma 5, 0.3 at 20):
  the denoised sea level then carries semidiurnal-band content that has no velocity with it.
- **At sigma 20 the native output still has skill 0.67** (correlation 0.83; subsampled 0.36),
  where the same fit on the noisy input has noise 55 times the signal. That comparison
  flatters the prior: the 6-frame fit is a poor estimator (its sine term is nearly a trend
  over 6 h, so it amplifies noise), and the network uses the whole window. The validation
  dates below show the skill is not recall of training dates.

Limits: 16 training-date windows; for velocity the 6-frame fit also holds other fast
ageostrophic motion (coherence with the own-sea-level prediction 0.58-0.60 on these tiles,
rotary ratio 4.5; a 61 h fit gives 0.85 and 16); one denoiser call, not a sampling run.
Outputs: `tide_uv_video.npz`, `tables_tide_uv.txt`, `fig_tide_uv_video.png`.


## Training dates against validation dates (`pack_video.py`, `tide_val_compare.py`)

Same two runs on the 16 validation-date full-frame windows (`real_val/samples_video_full.npz`,
hours 3493-4228, packed with `pack_video.py`; specs `tide_video_val`, `tide_uv_video_val` with
the year fraction clipped to 0.38 as the SBDA runs do, and `*_val_asis` with the true value
0.40-0.48). `python scale_transfer_check/tide_val_compare.py $OUT` prints the tables and draws
`fig_tide_train_val.png`. Band 140-250 km, native tiles, skill of the denoised window:

| sigma | sea level: train | val, clipped | val, as is | velocity: train | val, clipped | val, as is |
|---|---|---|---|---|---|---|
| 0.1 | 0.94 | 0.91 | 0.44 | 1.00 | 1.00 | 1.00 |
| 0.2 | 0.87 | 0.81 | -2.1 | 1.00 | 1.00 | 0.99 |
| 0.5 | 0.72 | 0.61 | -8.2 | 0.99 | 0.98 | 0.86 |
| 1 | 0.17 | 0.24 | 0.18 | 0.95 | 0.94 | 0.94 |
| 5 | -0.90 | -0.88 | -0.91 | 0.83 | 0.82 | 0.82 |
| 20 | -2.2 | -2.4 | -2.5 | 0.67 | 0.49 | 0.48 |

- **The prior keeps the internal tide on dates it was not trained on.** With the year fraction
  clipped, velocity skill is the same as on training dates up to sigma 5, and sea-level skill
  is 0.03-0.11 lower under sigma 0.5 and the same above. The only clear loss is velocity at
  sigma 20 (0.49 against 0.67).
- So the missing tidal skill of the guided validation sequences
  (`internal_tide_check/README.md`) is not the prior failing on unseen dates in a single
  denoiser call. It has to come from the sampling: the observations carry little of the
  tide, and the blended 24 h sequence does not keep it.
- **Without the clip the small expert breaks on validation dates**: sea-level skill -2.1 at
  sigma 0.2 and -8.2 at 0.5, worse than no denoising at 0.2, with amplitude 2-3 times too
  large; velocity drops to 0.86 at 0.5. Above the switch (sigma > 0.5) nothing changes: the
  large expert does not care.
- The subsampled grid behaves the same way on validation dates (sea level 0.68 / 0.44 at sigma
  0.2 / 0.5 against 0.64 / 0.33 on training dates; velocity 0.98 / 0.91 against 0.98 / 0.93).

Limits: the validation windows are 49 h apart over 30 days, so they are less varied than the
training ones (their spread between windows is narrow for that reason).
