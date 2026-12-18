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


## Chained 24 h SBDA on the 2x grid (`chain2x_*`, 2026-12-05)

Question: with the chained-window sampler (`sda.assimilate_chain`), what survives if the whole
SBDA run is done on fields and observations block-averaged 2x (3.64 km pixels, 931 km tiles),
with the same experts and no retraining? Readout: field errors by scale, the semidiurnal
internal tide in sea level and ageostrophic velocity, the near-inertial motion; all against the
native chained run `tide_nt_sda_chain` (same days, same seeds).

### Method

- `chain2x_case.py` builds a case in the layout of `sda.case_video` on the coarse grid: truth,
  climatology, longitude and every observation product are 2x2 block means; the stored grid
  spacing is doubled, so blur widths, thinning and rims keep their size in km. Normalisation is
  the native one. Days are those of the native cases; each 931 km tile contains the native
  466 km patch of that day. Check: coarse truth equals the block mean of the native case to 0.
- Sampler settings are those of the native run (gamma x2, gamma-rows 2, stride 3, bf16, year
  fraction clipped to 0.38, overlap std 0.05). The chain's two error tables were re-measured on
  the coarse training case (`sda.assimilate_chain --measure-day-rep`; the native case reproduces
  the module's constants): daily mean inside a window 0.019 / 0.235 / 0.091 (sea level /
  temperature / salinity; native 0.018 / 0.223 / 0.071), pass carried d hours within 6 % of the
  native table.
- GPU part on RCC `leep_q` with `rcc/chain2x.slurm` and `specs/chain2x_*.spec`; the chain code
  is the main checkout's (`sda/assimilate_chain.py` sha256 16eaabd3d05778d4, uncommitted there),
  copied to `code_chain/` unchanged. 309 s per control member, 338 s per guided member on one
  RTX PRO 6000 Blackwell (4 members per call, 20 GB).
- Analysis on-prem. The sequence scripts of `internal_tide_check` now take their grid from
  `internal_tide_check/grid.py` (`ITC_COARSEN`, `ITC_N`); `chain2x_crop.py` cuts the native
  patch out of each tile (128 px of 3.64 km: same water and same wavenumbers as native);
  `chain2x_summary.py` gives field errors and power by wavelength, with the native run
  block-averaged after sampling so that all three sets are on the same grid.

```bash
OUT=aws_runs/analysis/chain2x_2026-12-05
python scale_transfer_check/chain2x_case.py --from-case aws_runs/runs/tide_nt_sda_chain/case_train/case_video_256.npz \
    --out-dir aws_runs/runs/tide_nt_sda_chain_2x/case_train --check          # and case_val
# RCC, from ~/scratch/hycom_sbda (cases under cases/tide_nt_sda_chain_2x/, chain code under code_chain/)
sbatch --export=ALL,SPEC=chain2x_smoke --gres=gpu:1 --time=01:00:00 code/scale_transfer_check/rcc/chain2x.slurm
sbatch --export=ALL,SPEC=chain2x_train code/scale_transfer_check/rcc/chain2x.slurm     # and chain2x_val
# on-prem, with out/tide_nt_sda_chain_2x copied to aws_runs/runs/
python scale_transfer_check/chain2x_partial.py tide_nt_sda_chain_2x tide_nt_sda_chain_2x_part   # finished guided sequences
python scale_transfer_check/chain2x_crop.py tide_nt_sda_chain_2x_part tide_nt_sda_chain_2x_part_crop
python scale_transfer_check/chain2x_subset.py tide_nt_sda_chain tide_nt_sda_chain_sub --train 0,2 --val 0,1,2,7
ITC_COARSEN=2           bash internal_tide_check/run_sequences.sh $OUT/part_tile  tide_nt_sda_chain_2x_part
ITC_COARSEN=2 ITC_N=128 bash internal_tide_check/run_sequences.sh $OUT/part_patch tide_nt_sda_chain_2x_part_crop
bash internal_tide_check/run_sequences.sh $OUT/native_sub tide_nt_sda_chain_sub
python internal_tide_check/seq_compare.py $OUT/compare_part native=$OUT/native_sub 2x_patch=$OUT/part_patch 2x_tile=$OUT/part_tile
python scale_transfer_check/chain2x_summary.py $OUT/summary_part tide_nt_sda_chain_sub tide_nt_sda_chain_2x_part
```

The control was analysed on all 8 sequences per split through `tide_nt_sda_chain_2x_ctl`, a
folder whose guided slot is a link to the control file (its "guided" numbers are the control
again and are not used): `$OUT/ctl_tile`, `$OUT/ctl_patch`, `$OUT/compare_ctl`, `$OUT/summary_ctl`.

### What ran

| | training dates | validation dates |
|---|---|---|
| control (no observations), 8 members | 8 of 8 sequences | 8 of 8 sequences |
| guided, native settings, 8 members | 2 finished (0, 2); 3 diverged (1, 3, 5); 3 not tried | 4 finished (0, 1, 2, 7); 1 finished with half its members off (4); 2 diverged (3, 5); 1 not tried |

**The guided chain is not stable on the 2x grid with the native settings.** In 5 of the 13
sequences tried, a window's misfit per observation went from below 1 to hundreds or thousands
within one or two steps at sigma 0.03 to 0.14 (the small expert), was redone in fp32 as the
chain does, and left the data range there too (max |x| above 1000). Three of the five were
anchor windows, with no overlap constraint: it is the plain 6-frame guided run that diverges.
In the six sequences that finished cleanly, 8 of 84 window runs still needed the fp32 retry;
the native run needed 8 in 1088 and none failed. The control never left the data range (3
retries in 224 window runs). The
sequences not tried are an artefact of the first driver version (a GPU lane stopped at its
first failed sequence; fixed). Two stabilisation tests are specified and submitted but had not
started when this was written, the partition being full: `chain2x_fix_g4` (gain halved) and
`chain2x_fix_detach` (no network Jacobian in the guidance).

So the guided numbers below rest on 2 training and 4 validation sequences that survived, set
against the native run on the same sequences. Ranges over sequences are not given for them.

### Fields (prior-std units, everything on the 3.64 km grid)

Control, all 8 sequences: statistics of the samples are those of the native control (spread
0.92 / 0.91, hourly change over real 1.03 / 1.03 and frame correlation at 23 h 0.99 / 0.99 for
sea level, native / 2x tile, training dates; the other channels within 0.1). What differs is
the power of a member by wavelength, relative to the real fields:

| power of a control member / real, training dates (native / 2x patch / 2x tile) | sea level | temperature | u |
|---|---|---|---|
| above 250 km | 0.79 / 0.40 / 0.80 | 0.62 / 0.72 / 1.26 | 0.51 / 0.83 / 1.08 |
| 120-250 km | 0.65 / 0.13 / 0.08 | 0.36 / 0.38 / 0.44 | 0.58 / 0.42 / 0.64 |
| 60-120 km | 0.79 / 0.05 / 0.07 | 0.56 / 0.27 / 0.31 | 0.51 / 0.36 / 0.50 |
| 30-60 km | 0.52 / 0.06 / 0.07 | 0.65 / 0.24 / 0.23 | 0.56 / 0.39 / 0.44 |
| 15-30 km | 0.47 / 0.05 / 0.08 | 0.55 / 0.12 / 0.12 | 0.50 / 0.20 / 0.22 |

(Validation dates: sea level 0.37 / 0.05 / 0.02 at 120-250 km and 0.34 / 0.01 / 0.02 at 60-120 km.)

Guided, the sequences that finished:

| | training (2 seq): native / 2x patch / 2x tile | validation (4 seq): native / 2x patch / 2x tile |
|---|---|---|
| sea-level error | 0.21 / 0.32 / 0.44 | 0.49 / 0.41 / 0.51 |
| sea-level spread / error | 1.41 / 0.45 / 0.41 | 0.63 / 0.24 / 0.30 |
| sea-level hourly change / real | 1.09 / 1.27 / 1.24 | 1.02 / 1.28 / 1.29 |
| temperature error | 0.17 / 0.21 / 0.25 | 0.29 / 0.32 / 0.34 |
| salinity error | 0.29 / 0.36 / 0.52 | 0.63 / 0.59 / 0.87 |
| velocity error (u / v) | 0.50, 0.56 / 0.66, 0.70 / 0.71, 0.72 | 0.77, 0.86 / 0.84, 0.91 / 0.90, 0.96 |
| sea level recovered, above 250 km | 0.98 / 0.96 / 0.95 | 0.94 / 0.92 / 0.91 |
| sea level recovered, 120-250 km | 0.96 / 0.76 / 0.53 | 0.81 / 0.76 / 0.53 |
| sea level recovered, 60-120 km | 0.83 / 0.21 / 0.28 | 0.19 / 0.31 / 0.22 |
| sea level recovered, 30-60 km | 0.60 / 0.13 / 0.19 | 0.27 / 0.21 / 0.17 |
| sea-level power of a member / real, 60-120 km | 1.21 / 0.21 / 0.15 | 0.78 / 0.18 / 0.11 |
| temperature recovered, 60-120 km / 30-60 km | 0.97, 0.84 / 0.86, 0.52 / 0.82, 0.52 | 0.94, 0.80 / 0.91, 0.74 / 0.88, 0.69 |
| u recovered, above 250 km / 120-250 km | 0.73, 0.54 / -0.20, -0.06 / 0.35, 0.26 | 0.36, 0.29 / 0.18, 0.23 / 0.03, 0.13 |

"Recovered" = 1 - |ensemble mean - real|^2 / |real|^2 in the band.

### Waves (24 h fits; real = the twin's truth on the same grid)

| | training: native / 2x patch / 2x tile | validation: native / 2x patch / 2x tile |
|---|---|---|
| **control, 8 sequences** | | |
| sea-level semidiurnal amplitude / real, 90-260 km | 0.65 / 0.46 / 0.50 | 0.68 / 0.53 / 0.41 |
| same, first 6 h only | 0.90 / 0.94 / 1.07 | 0.81 / 0.91 / 0.86 |
| semidiurnal power above 220 km / real | 0.7 / 2.0 / 2.2 | 0.7 / 2.4 / 4.2 |
| net northward travel (real -0.50 / -0.48) | -0.21 / -0.19 / -0.21 | -0.13 / -0.18 / -0.20 |
| tidal velocity amplitude / real, 140-260 km | 0.76 / 0.67 / 0.70 | 0.95 / 0.92 / 0.73 |
| velocity over what the sample's sea level implies, a (real 0.93 / 0.82) | 1.28 / 1.94 / 1.72 | 1.57 / 2.46 / 2.52 |
| clockwise / anticlockwise power (real 18 / 15) | 19.8 / 16.8 / 14.2 | 22.7 / 19.4 / 20.4 |
| near-inertial clockwise amplitude / real | 0.78 / 0.82 / 0.83 | 0.92 / 0.93 / 0.83 |
| **guided, sequences that finished** | 2 sequences | 4 sequences |
| sea-level semidiurnal amplitude / real | 0.67 / 0.58 / 0.56 | 0.77 / 0.70 / 0.51 |
| semidiurnal power above 220 km / real | 0.6 / 2.5 / 2.9 | 0.7 / 2.3 / 4.2 |
| net northward travel (real -0.35 / -0.37) | -0.35 / -0.08 / -0.06 | -0.31 / -0.24 / -0.20 |
| semidiurnal amplitude on / off the SWOT footprint, ensemble mean (real 1.0 / 0.85) | 0.82 / 1.26 / 1.57 | 1.13 / 1.39 / 2.24 |
| correlation with the real wave, ensemble mean | 0.55 / -0.17 / 0.02 | -0.06 / 0.07 / 0.08 |
| tidal velocity amplitude / real | 0.83 / 0.73 / 0.66 | 0.89 / 0.83 / 0.69 |
| correlation with the real tidal velocity, ensemble mean | 0.71 / 0.18 / 0.17 | 0.04 / 0.11 / 0.00 |
| clockwise / anticlockwise power (real 16 / 17) | 20.5 / 11.4 / 9.6 | 21.7 / 16.2 / 13.9 |
| near-inertial clockwise amplitude / real | 0.90 / 1.02 / 1.05 | 0.98 / 0.95 / 0.84 |
| near-inertial correlation with real, ensemble mean | 0.73 / 0.60 / 0.61 | 0.22 / 0.04 / 0.07 |
| same, patch mean removed | 0.61 / 0.43 / 0.47 | 0.15 / 0.04 / 0.04 |
| near-inertial timing error of the patch mean, deg | 5 / 25 / 12 | 66 / 101 / 69 |

### Findings

- **Unguided, the chain behaves the same on the 2x grid, but sea level loses its mesoscale.**
  Spread, hourly change and persistence match the native control. A member's sea level has 1
  to 13 % of the real power between 30 and 250 km (native 35-80 %); temperature and velocity
  keep a quarter to a half down to 30 km and lose most below. This is the over-smoothing seen
  in the one-call test above, now in full samples.
- **Guided, the 2x run is unstable** (see "What ran"). Where it finishes, observations restore
  sea level above 250 km (0.95 recovered) and part of 120-250 km (0.5-0.8); below 120 km the
  members keep 10-20 % of the real power and the recovered share falls from 0.83 to 0.2-0.3 on
  training dates. The ensemble is overconfident in sea level (spread a quarter to a half of the
  error; native 0.6-1.4).
- **Temperature is the field that survives**: error 0.21-0.25 against 0.17 (training) and
  0.32-0.34 against 0.29 (validation); 0.9 recovered down to 60 km on validation dates.
- **The internal tide in sea level does not survive.** Over 24 h the semidiurnal amplitude is
  about half the real one, the excess above 220 km that the chain had removed is back
  (2-4 times real), the excess under the SWOT footprint is back (1.3-2.2), southward travel is
  lost on training dates, and the correlation with the real wave on the two training sequences
  goes from 0.55 to zero. On validation dates there was nothing to lose (native -0.06).
- **The tidal velocity keeps its amplitude and polarisation statistics but not the real wave**:
  correlation of the ensemble mean with the real tidal velocity 0.71 -> 0.18 on the two
  training sequences. Velocity is about twice what the sample's own sea level implies
  (a 1.7-2.5; native 1.3-1.6, real 0.9), because the wave is damped in sea level and not in
  velocity.
- **The near-inertial motion mostly survives**: amplitude within 5 % of real, correlation of
  the ensemble mean with the real field 0.60 against 0.73 on training dates (0.43-0.47 against
  0.61 with the patch mean removed). On validation dates the native run has little (0.22) and
  the 2x run less (0.04-0.07); with 4 sequences that difference is not resolved.
- Net: on the 2x grid, usable are large-scale sea level, temperature, and the near-inertial
  motion on dates like the training ones. Not usable: the internal tide, in sea level or
  velocity, and sea-level structure below about 120 km.

Checks: coarse case against the block mean of the native case (difference 0 on ocean pixels;
10 coarse pixels of the validation patches touch land and are masked); the store-based
reference of the diagnostics agrees with the coarse truth to 5e-7 m for sea level; the edited
scripts reproduce the stored native tables of `internal_tide_chain_2026-12-05` exactly;
`--measure-day-rep` on the native case reproduces the chain module's constants.

Limits: guided results come from the 6 sequences that did not diverge (2 training, 4
validation), which may be the easier ones; on those two training sequences the native run is
also better than its 8-sequence average (tide correlation 0.55 against 0.20). No stabilised
guided run exists yet. The native store has a few dozen ocean pixels per tile without
ageostrophic velocity; a coarse pixel that holds one (about 14 of 65,536) carries a partial
average in the case truth. Observation error stds are the native ones although block-averaged
observations are less noisy. The tile is all ocean.

Outputs (not in git): `aws_runs/runs/tide_nt_sda_chain_2x/` (cases, both control files, the
member files of the guided stage under `*/all/samples_sda_video_256.shards/`, RCC logs),
`..._2x_part`, `..._2x_part_crop`, `..._2x_ctl`, `..._2x_ctl_crop`, `tide_nt_sda_chain_sub`,
`tide_nt_sda_chain_2x_smoke`; analysis in `aws_runs/analysis/chain2x_2026-12-05/`
(`compare_ctl/`, `compare_part/` with `tables_seq_compare.txt` and `fig_seq_compare.png`;
`summary_ctl/`, `summary_part/` with `tables_fields.txt`; per-run folders with tables and figures).

## Fine-tune of the video prior on the 2x grid (`train2x`, started 2026-12-05)

Branch `finetune-2x-subsampled`. The tests above show the native prior does not work on 2x
block-mean fields, so both experts are fine-tuned on them: same network, channels, labels,
window and noise ranges, seeded from the native step-90,000 snapshots, about two days on three
cards each on RCC. No existing Python file changes.

**Data** (`pack_store2x.py`, CPU, 3.3 min with 28 processes):

- `pack` writes one store, `aws_runs/data/gulfstream2x/gulfstream2x.zarr` (11 GB, 1,311 files;
  the seven native stores hold 43 GB for the same channels): the seven generated channels,
  4,367 hours, 288 x 468 cells of 3.64 km, each the mean of 2x2 native pixels; same split
  (training ends at hour 3,493).
- **The domain is all water.** The native grid has a small island (17 pixels without data, 40
  more without ageostrophic velocity). A cell takes the mean of its native pixels that have
  data; a cell with none takes the mean of its filled neighbours. `ocean_mask` is 1
  everywhere and the loss covers every cell; `static/land_frac` marks the 10 cells that touch
  the island, to mask them in a product after sampling. This differs from the coarse cases of
  `chain2x_case.py`, where those cells are land (zero, outside the mask).
- `clim` writes `aws_runs/runs/cache/_clim_cache_gs2x.npz`: climatology fit on the packed
  record with the repo's own routine, and the **native** per-channel std, so sigma, the expert
  switch at 0.5 and the observation errors keep their meaning. The loader finds every key and
  never refits; the trained `_clim_cache.npz` is not touched.
- Descriptor `diffusion/datasets/gulfstream2x.yaml`; configs
  `diffusion/configs/video_gs2x_tide_nt_{small,large}.yaml` (the native pair with the keys
  marked `# 2x` changed).

**Checks** (`pack_store2x.py check`, all passed):

| check | result |
|---|---|
| packed frame vs plain 2x2 mean, where the 4 native pixels have data (30 hours x 7 channels) | relative difference at most 5.7e-08 |
| missing values in the packed store | none |
| coarse climatology vs block mean of the native one | at most 2.9e-06 |
| std of the packed anomaly on the training split / native std | ssh_nt 0.9998, sst 0.997, sss 0.995, uag 0.994, vag 0.993, tau 1.000 |
| field the training loader serves vs 2x2 mean of the native normalised field (12 hours per channel, away from the island) | at most 1.2e-04 (sss), 5e-06 or less elsewhere |
| climatology file after the loader ran | unchanged (no refit) |
| crop positions of a 256-cell window | 33 x 213 = 7,029 (native 218,601) |
| two steps of `diffusion.train_video` on CPU from the small expert's seed (batch 1) | seed accepted, losses 0.72 and 0.19, checkpoint written and reloaded |

**Training** (`rcc/train2x.slurm`, specs `train2x_{smoke,small,large}.spec`,
`train2x_preflight.py`):

- `--init-from` the native step-90,000 snapshot of the same expert: raw and averaged weights
  start from its averaged weights, new optimiser, step 0; lr 1e-4 (the native run was at
  1.2e-4), 500 warm-up steps, cosine to 0. Global batch 2 x 3 cards x 8 = 48 as in the native
  run. Step N here is 90,000 + N in total.
- `STEPS=auto`: the job times 16 steps on its own cards and sets the number of steps that fit
  45 h (kept in `<out>/steps.txt`; a resubmitted job resumes on the same schedule).
- `ckpt.pt` every 500 steps; numbered snapshots every 2,500 steps (written at each
  validation). Output on RCC: `~/scratch/hycom_sbda/out/train2x/video_gs2x_tide_nt_{small,large}/`.
- The smoke job measures one card at batch 2, batch 3 and batch 16 with gradient
  checkpointing, then runs 30 steps of each expert on all cards with checkpoint, validation,
  resume and reload.

```bash
PY=/conda/jvelasco/miniforge3/envs/datorch/bin/python
CUDA_VISIBLE_DEVICES="" $PY scale_transfer_check/pack_store2x.py pack  --out aws_runs/data/gulfstream2x
CUDA_VISIBLE_DEVICES="" $PY scale_transfer_check/pack_store2x.py clim  --out aws_runs/data/gulfstream2x \
    --clim-out aws_runs/runs/cache/_clim_cache_gs2x.npz --std-check
CUDA_VISIBLE_DEVICES="" CACHE_DIR=$PWD/aws_runs/runs/cache $PY scale_transfer_check/pack_store2x.py check --out aws_runs/data/gulfstream2x
# on RCC, from ~/scratch/hycom_sbda (store in data/gulfstream2x/, climatology file in cache/):
sbatch --export=ALL,SPEC=train2x_smoke --time=00:40:00 code/scale_transfer_check/rcc/train2x.slurm
sbatch --export=ALL,SPEC=train2x_small code/scale_transfer_check/rcc/train2x.slurm
sbatch --export=ALL,SPEC=train2x_large code/scale_transfer_check/rcc/train2x.slurm
```

**How the result will be judged.** Not by the in-loop validation loss (its dates have a year
fraction never trained, and its crops come from the same small domain; `best.pt` is not used).
Matched numbered snapshots of both experts go through the tests of this folder on 2x fields:
one denoiser call (sea-level transfer penalty, now 4.8, target 1.25 or less), the tide fit
(skill now 0.86 / 0.76 / 0.64 / 0.34, native 0.97 / 0.94 / 0.87 / 0.72), and for the best
pair the chained 24 h run (control sea-level power at 30-250 km now 1-13 %, native 35-80 %;
the three training sequences that diverged). The evaluation drivers still name the native
snapshots and need a spec variable for the new pair.

**Limits.** The coarse domain holds about two non-overlapping 256-cell windows and any two
crops share at least 224 of 256 rows, so the network can learn positions. A fine-tuned expert
cannot be paired with a native one (the pair check compares the dataset), so evaluation needs
both.

**Smoke job 13462366 (2026-12-06, passed).** One Blackwell card: batch 2 at 0.69 s per step
(2.9 samples/s, 55.7 GB), batch 3 at 1.04 s (2.9 samples/s, 82.3 GB), so about 15 % faster
than an A100 and no gain from batch 3; batch 16 with gradient checkpointing fails with a
tensor-size error (65,536 vs 65,535) and is not used. Three cards at global batch 48: 5.5 s
per step, 56.9 GB per card. Seed, checkpoint, validation, resume and reload work for the small
expert, and the large one starts. First losses on 2x fields: small expert about 0.29 (its
native training loss was about 0.15), validation 0.39-0.41; large expert 0.14-0.25, validation
0.27.

**Runs.** Small expert: job 13462367, started 2026-12-06 00:16 on `hpc-i34-3`, 29,000 steps
(set by its timing run, 5.5 s per step), numbered snapshots every 2,500 steps. Large expert:
job 13462368, started 2026-12-06 14:09 on `hpc-i34-4`, 29,500 steps.

**First test of the fine-tuned pair: step 2,500 of both experts (2026-12-06).** One denoiser call
per tile on the 96 `mean2` tiles of `video.spec` / `tide_video.spec` / `tide_uv_video.spec`
(same tiles, noise draws and sigmas), specs `ft2x_{denoise,tide,tide_uv}.spec` with `FT_STEP`,
run on an RTX 4500 Ada in `backfill2` (job 13465783, 22 min; the card reproduces the CPU
reference to 3.6e-4). `ft2x_merge.py` puts the result in place of the native prior's `mean2`
arrays, so the analyses compare the fine-tuned pair on 2x tiles with the native pair on native
tiles; output `aws_runs/analysis/ft2x_eval/step2500/`.

| | native pair, native tiles | native pair, 2x tiles | fine-tuned pair (step 2,500), 2x tiles |
|---|---|---|---|
| transfer penalty P, sigma 0.05-5 (geometric mean; target 1.25 or less) | 1 by definition | ssh_nt 4.8, others 1.55-1.76 | ssh_nt 0.99 (0.84-1.25), sst 1.08, sss 1.10, uag/vag 1.17, tau 1.01-1.05 (up to 1.9-2.1 at single sigmas) |
| sea-level error, fine-tuned / native pair on the same noisy 2x tiles | | 1 | 0.21 (0.12-0.33 over sigma); other channels 0.62-0.68 |
| sea-level power kept at sigma 0.5, 64 / 32 / 16 / 8 px | 1.00 / 1.00 / 0.97 / 0.97 | 0.92 / 0.64 / 0.32 / 0.19 | 1.00 / 0.99 / 0.97 / 0.88 |
| tide in sea level, skill 140-250 km at sigma 0.05 / 0.1 / 0.2 / 0.5 | 0.97 / 0.94 / 0.87 / 0.72 | 0.86 / 0.76 / 0.64 / 0.34 | 0.96 / 0.94 / 0.90 / 0.73 |
| same, amplitude kept at sigma 0.2; net northward travel at 0.5 (truth -0.25 / -0.23) | 1.05; -0.21 | 0.78; -0.11 | 1.02; -0.21 |
| tide in sea level, skill 100-140 km at sigma 0.2 / 0.5 | 0.91 / 0.74 | 0.58 / 0.09 | 0.83 / 0.47 |
| tidal velocity, skill 140-250 km at sigma 1 / 2 / 5 / 20 | 0.95 / 0.91 / 0.83 / 0.67 | 0.87 / 0.79 / - / 0.36 (README above) | 0.93 / 0.88 / 0.80 / 0.59 |
| velocity / what the denoised sea level implies (a), 140-250 km, sigma 0.5 (truth 0.96-0.99) | 0.80 | 1.02 (2x every-second-pixel) | 0.90 |

The decision rule prints "marginal" only because the wind stress penalty exceeds 1.25 at single
noise levels; sea level, the channel the rule was written for, is at native level. Above sigma
1 (the large expert) the tide skill is still below native (sea level -0.57 against -0.24 at
sigma 2). Step 2,500 is 9 % of the planned schedule; later snapshots follow.

**Near-inertial waves through one denoiser call (step 2,500, 2026-12-06).** `niw_truth.py` fits
the near-inertial velocity of each of the 16 windows on 97 h of the real stores (mean, trend,
t^2, clockwise / anticlockwise at local f and at M2, Hann weights; window 0 has 52 h because it
starts the record): 10-19 cm/s rms, 91-98 % clockwise, 27-67 % of the velocity change within
the window. `niw_compute.py` (specs `niw_video.spec`, `ft2x_niw.spec`; job 13466290, 33 min on
an RTX 4500 Ada) measures, on the same tiles and noise, the share of that rotation the denoised
window keeps (`kept` = 1 + sum Re<w_d' - w_t', w_ni'> / sum |w_ni'|^2, window mean removed).
`niw_analyse.py` writes `tables_niw.txt` and `fig_niw_step2500.png`.

| rotation kept, sigma 1 / 2 / 5 | native pair, native tiles | native pair, 2x tiles | fine-tuned pair, 2x tiles |
|---|---|---|---|
| > 250 km (most of the near-inertial energy) | 1.00 / 0.99 / 0.99 | 1.00 / 0.99 / 0.98 | 1.00 / 0.99 / 1.00 |
| 140-250 km | 0.99 / 1.00 / 0.98 | 0.98 / 0.94 / 0.79 | 0.99 / 0.98 / 0.92 |
| 70-140 km | 0.98 / 0.97 / 0.88 | 0.95 / 0.87 / 0.63 | 0.97 / 0.91 / 0.71 |
| 25-70 km | 0.95 / 0.87 / 0.61 | 0.79 / 0.56 / 0.18 | 0.84 / 0.64 / 0.24 |

All three keep it to sigma 0.5. The test is easy at large scale: there the noise is weak per
wavenumber, and even the noisy input keeps a correlation of 0.75 with the wave at sigma 5. The
fine-tuned pair recovers part of what the native pair loses on 2x tiles below 250 km at sigma
2-5, but not all of it. One denoiser call is not a guided run; the chained test decides.

**Step 5,000 of both experts (job 13465784, 22 min; 2026-12-06).** Same tests, `ft2x_eval/step5000/`.
A small gain everywhere over step 2,500:

| sigma | 0.05 | 0.2 | 0.5 | 1 | 2 | 5 | 20 |
|---|---|---|---|---|---|---|---|
| sea-level P, step 2,500 / 5,000 | 1.25 / 1.20 | 1.13 / 1.06 | 1.04 / 0.96 | 0.84 / 0.82 | 0.85 / 0.84 | 0.84 / 0.79 | 0.66 / 0.56 |
| tide skill, sea level 140-250 km (native-on-native) | 0.96 / 0.97 (0.97) | 0.90 / 0.91 (0.87) | 0.72 / 0.74 (0.72) | 0.08 / 0.11 (0.17) | -0.57 / -0.52 (-0.24) | -1.55 / -1.48 (-0.90) | -2.82 / -2.71 (-2.19) |
| tide skill, velocity 140-250 km | 1.00 / 1.00 (1.00) | 0.99 / 0.99 (1.00) | 0.98 / 0.98 (0.99) | 0.93 / 0.93 (0.95) | 0.88 / 0.89 (0.90) | 0.80 / 0.81 (0.83) | 0.59 / 0.62 (0.67) |

Training losses: small expert flat since step 2,500 (train 0.24-0.25 per 2,500-step block,
validation 0.417 / 0.415 / 0.415 / 0.415 at 5,000-12,500); large expert train 0.119 -> 0.101 -> 0.098,
validation 0.266 -> 0.282 (2,500 -> 5,000).

**Small expert step 15,000 with large expert step 7,500 (job 13474494, 28 min; 2026-12-07).** The
specs now take `FT_SMALL` / `FT_LARGE` (any two fine-tuned snapshots pair; each sigma goes through
one expert, so sigma <= 0.5 reads the small expert and sigma > 0.5 the large one). Output
`ft2x_eval/step15000_l7500/`.

| sigma | 0.05 | 0.2 | 0.5 | 1 | 2 | 5 | 20 |
|---|---|---|---|---|---|---|---|
| sea-level P (step 5,000) | 1.13 (1.20) | 0.96 (1.06) | 0.86 (0.96) | 0.81 (0.82) | 0.83 (0.84) | 0.76 (0.79) | 0.50 (0.56) |
| tide skill, sea level 140-250 km (native-on-native) | 0.97 (0.97) | 0.92 (0.87) | 0.76 (0.72) | 0.13 (0.17) | -0.46 (-0.24) | -1.39 (-0.90) | -2.59 (-2.19) |
| tide skill, velocity 140-250 km | 1.00 (1.00) | 0.99 (1.00) | 0.98 (0.99) | 0.93 (0.95) | 0.89 (0.90) | 0.81 (0.83) | 0.63 (0.67) |
| near-inertial rotation kept, 25-70 km (native on 2x tiles) | 1.00 (1.00) | 0.99 (0.98) | 0.96 (0.91) | 0.85 (0.79) | 0.65 (0.56) | 0.24 (0.18) | |

The large-sigma tide gap closes by about 0.05-0.1 per 2,500 large-expert steps.

**Small 17,500 with large 10,000 (job 13475989, 27 min; 2026-12-07).** Sea-level P 1.13 / 0.95 /
0.85 / 0.80 / 0.82 / 0.73 / 0.46 at sigma 0.05 / 0.2 / 0.5 / 1 / 2 / 5 / 20; tide skill in sea level
0.97 / 0.92 / 0.76 / 0.14 / -0.46 / -1.33 / -2.52 (native-on-native 0.97 / 0.87 / 0.72 / 0.17 / -0.24 /
-0.90 / -2.19); velocity 1.00 / 0.99 / 0.98 / 0.93 / 0.89 / 0.81 / 0.64; near-inertial unchanged. Large
expert 7,500 -> 10,000 gains only 0-0.07 in tide skill (none at sigma 2).

**Small 20,000 with large 12,500 (job 13476336, 27 min; 2026-12-07).** Sea-level P 1.12 / 0.94 /
0.84 / 0.80 / 0.81 / 0.71 / 0.43; tide skill in sea level 0.97 / 0.92 / 0.77 / 0.17 / -0.39 / -1.25 /
-2.45 (target 0.97 / 0.87 / 0.72 / 0.17 / -0.24 / -0.90 / -2.19), so sigma 1 reaches the target;
velocity 1.00 / 0.99 / 0.98 / 0.93 / 0.89 / 0.81 / 0.65; near-inertial unchanged. Large expert gains
about 0.07 per 2,500 steps at sigma 2-20.

**Small 22,500 with large 15,000 (job 13477463, 27 min; 2026-12-07).** Sea-level P 1.12 / 0.94 /
0.84 / 0.80 / 0.81 / 0.69 / 0.40; tide skill in sea level 0.97 / 0.92 / 0.77 / 0.18 / -0.37 / -1.26 /
-2.40 (target 0.97 / 0.87 / 0.72 / 0.17 / -0.24 / -0.90 / -2.19); velocity 1.00 / 0.99 / 0.98 / 0.93 /
0.89 / 0.82 / 0.66; near-inertial unchanged. Gains 12,500 -> 15,000 are 0-0.05. Progress of all tested
snapshots: `ft2x_progress.py` -> `ft2x_eval/fig_ft2x_progress.png`.

**Small 25,000 with large 17,500 (job 13479631, 28 min; 2026-12-07).** Sea-level P 1.12 / 0.94 /
0.83 / 0.79 / 0.80 / 0.68 / 0.39; tide skill in sea level 0.97 / 0.92 / 0.76 / 0.20 / -0.35 / -1.22 /
-2.28 (target 0.97 / 0.87 / 0.72 / 0.17 / -0.24 / -0.90 / -2.19); velocity 1.00 / 0.99 / 0.98 / 0.93 /
0.89 / 0.82 / 0.66. Sigma 1 is now above the target.

**Final small expert (29,000; the end of training is in `ckpt.pt`, linked on RCC as
`checkpoints/ckpt_step0029000.pt`) with large 20,000 (job 13480916, 28 min; 2026-12-07).** Sea-level P
1.12 / 0.94 / 0.84 / 0.79 / 0.80 / 0.67 / 0.38; tide skill in sea level 0.97 / 0.92 / 0.76 / 0.21 /
-0.33 / -1.16 / -2.26 (target 0.97 / 0.87 / 0.72 / 0.17 / -0.24 / -0.90 / -2.19); velocity 1.00 / 0.99 /
0.98 / 0.93 / 0.89 / 0.82 / 0.67 (target 1.00 / 1.00 / 0.99 / 0.95 / 0.90 / 0.83 / 0.67).
This pair runs the chained 24 h test (`chain2xft_{train,val}.spec`, jobs 13480911 / 13480912).

**Small 29,000 with large 22,500 (job 13482386; 2026-12-08).** Sea-level P 1.12 / 0.94 / 0.84 / 0.79 /
0.80 / 0.66 / 0.37; tide skill in sea level 0.97 / 0.92 / 0.76 / 0.22 / -0.32 / -1.16 / -2.23; velocity
as at large 20,000. The large expert has levelled off (changes of 0.00-0.03).

**Small 29,000 with large 25,000 and 27,500 (2026-12-08).** Tide skill in sea level at sigma 1 / 2 / 5 /
20: 0.22 / -0.31 / -1.15 / -2.20 (large 25,000) and 0.22 / -0.30 / -1.15 / -2.18 (large 27,500; job
13482803); sea-level P 0.79 / 0.80 / 0.66 / 0.36; velocity unchanged. Plateau.
The final large expert (29,500, `ckpt.pt` linked as `checkpoints/ckpt_step0029500.pt`; job 13483536)
gives 0.22 / -0.30 / -1.14 / -2.19, identical within 0.01. Training of both experts is finished.

## Chained 24 h SBDA with the 2x fine-tuned experts (small 29,000, large 20,000; 2026-12-08)

Same setup as the chained 2x run above (8 sequences per split, K = 8, same observations, seed 0),
with the fine-tuned pair and cases built on the 2x store (`chain2x_case.py --store2x`; the island
cells are filled, and masked in every metric). Specs `chain2xft_{train,val}.spec`, jobs 13480911 /
13480912 (4.4 h each, ada4500). Output `aws_runs/runs/tide_nt_sda_chain_2xft/s0029000_l0020000/`;
analysis `aws_runs/analysis/chain2xft_2026-12-08/` (`summary_new/tables_fields.txt`,
`compare_new/fig_seq_compare.png`, `new_{patch,tile}/`). All 16 sequences finished; three bf16
spikes on val (seq 2 window 5, seq 3 window 6, seq 7 window 3) were redone in fp32 and recovered.
Final misfit 0.30-0.38.

Error of the guided ensemble mean, prior-std units (native | 2x-ft patch | 2x-ft tile):

| | sea level | temperature | salinity | u | v |
|---|---|---|---|---|---|
| train | 0.17 / 0.10 / 0.13 | 0.21 / 0.21 / 0.23 | 0.31 / 0.27 / 0.35 | 0.54 / 0.47 / 0.49 | 0.59 / 0.51 / 0.53 |
| val | 0.55 / 0.40 / 0.50 | 0.24 / 0.25 / 0.29 | 0.77 / 0.78 / 1.05 | 0.80 / 0.83 / 0.91 | 0.88 / 0.92 / 0.98 |
| val, spread / error | 0.52 / 0.32 / 0.34 | 0.31 / 0.25 / 0.26 | 0.51 / 0.36 / 0.32 | 0.70 / 0.53 / 0.52 | 0.68 / 0.52 / 0.51 |

Waves (correlation of the guided ensemble mean with the real 24 h fit, mean of 8 sequences):

| | native | 2x-ft patch | 2x-ft tile |
|---|---|---|---|
| semidiurnal sea level, train / val | 0.20 / 0.00 | 0.50 / 0.01 | 0.59 / -0.03 |
| semidiurnal velocity, train / val | 0.44 / 0.10 | 0.71 / 0.14 | 0.75 / 0.12 |
| near-inertial amplitude, train / val | 0.51 / 0.25 | 0.74 / 0.21 | 0.71 / 0.17 |
| semidiurnal amplitude members / real, train / val | 0.81 / 0.83 | 0.88 / 0.82 | 0.85 / 0.69 |

Findings:

- The fine-tune fixes the old 2x run: no sequence diverges (5 of 13 before); control member sea-level
  power at 60-120 km is 0.70-0.88 of real (0.05-0.07 before); on the shared subset the tide
  correlation is 0.73 / 0.67 (patch / tile) against -0.17 / 0.02, near-inertial 0.85 / 0.80 against
  0.60 / 0.61; no excess semidiurnal power under SWOT (0.92-1.43, was 1.4-2.2).
- On training dates it beats the native run in every channel and every wave diagnostic.
- **Memorisation flag:** the fine-tuned control (no observations) correlates 0.21-0.22 with the real
  near-inertial field on training dates (native 0.05) and 0.03-0.04 on val. Part of the training-date
  gain is the prior remembering those dates; the val split is the honest comparison.
- On validation dates it is level with native or slightly worse: sea level better in the patch (0.40
  against 0.55) but the tile recovers less at 120-250 km (0.62 against 0.85); salinity in the tile is
  poor (error 1.05, 0.02 recovered at 120-250 km); velocity power 0.33-0.50 of real; no semidiurnal
  skill in either method; near-inertial 0.17-0.21 against 0.25.
- The fine-tuned ensemble is overconfident on val (sea-level spread / error 0.32-0.34, native 0.52).

## Pilot + chained SBDA on the 2x grid (fine-tuned experts; 2026-12-17/18)

The two-pass method of `sda/README_chain.md` ("the pilot") on the case, members, seed and pair of the
run above (small 29,000, large 20,000): a blended run (`chain2x.slurm` stage `blend`,
`sda.assimilate_video`, member batch 2 = 66 GB), then the chain with `--pilot` (member m takes its
6 h mean temperature target from blended member m, error 0.05). Specs `chain2xft_pilot_{train,val}.spec`,
jobs 13523929 / 13523930 on leep_q (3 GPUs, 4.5 h each: blend 132 min, chain 137-141 min). All 16
sequences finished; two bf16 spikes on val (seq 2 and seq 4, window 5) redone in fp32. The control is
the one of the plain 2x chain (linked). The smoke spec covers the blend pass only: the chain refuses a
pilot that does not hold every sequence of the case. Output `aws_runs/runs/tide_nt_sda_2xft/`
(blended) and `aws_runs/runs/tide_nt_sda_chain_2xft_pilot/`; analysis
`aws_runs/analysis/chain2xft_pilot_2026-12-18/` (`summary_pilot/`, `summary_blend/`,
`pilot_{tile,patch}/`, `compare_{tile,patch}/`).

Temperature of the guided ensemble, prior-std units (2x patch / 2x tile; native pilot run in brackets):

| | plain 2x chain | pilot + chain | blended 2x |
|---|---|---|---|
| error, train | 0.21 / 0.23 | 0.14 / 0.18 (0.16) | 0.14 / 0.18 |
| error, val | 0.25 / 0.29 | 0.18 / 0.23 (0.17) | 0.18 / 0.23 |
| spread / error, train | 0.32 / 0.33 | 0.88 / 0.85 (1.03) | 0.91 / 0.89 |
| spread / error, val | 0.25 / 0.26 | 0.90 / 0.94 (1.06) | 0.94 / 0.97 |

- The pilot fixes temperature on the 2x grid as it did on the native grid, and changes nothing else:
  sea level, salinity and velocity errors move by 0.01 or less (val sea level 0.41 / 0.51, salinity
  0.77 / 1.05, sea-level spread / error 0.29 / 0.33).
- The blended 2x run has the blended defects: val sea-level error 0.59 / 0.67 and hourly sea-level
  change 2.4-2.6 times real (chain 0.9).
- Waves (`compare_tile`, pilot minus plain chain): no difference beyond 0.01 (24 h tide correlation of the
  guided mean 0.58 / -0.03 train / val, tidal velocity 0.75 / 0.11, near-inertial 0.71 / 0.17).
- The open problems of the 2x run on validation dates (tile sea level at 120-250 km 0.64 against native
  0.84, tile salinity, overconfidence in sea level, no tide skill) are untouched.
