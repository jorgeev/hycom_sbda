# Assimilation over sequences of frames with the two-expert video prior

New files beside the single-frame layer (`sda/README.md`) and the unguided video
evaluation (`eval/README_video.md`); nothing existing was edited.

| file | role |
|---|---|
| `diffusion/video_sequence.py` | `SequenceDenoiser`: a prior over L frames from the 6-frame experts (overlapping windows, blended); `two_stage` sampler; stability measure |
| `sda/obs_video.py` | `SeqTerm`: an `sda.obs.ObsTerm` applied to a weighted mean of frames; YAML keys `time`, `detide`, `thin` |
| `sda/case_video.py` | store -> `case_video_<size>.npz`: sequences, crops under the SWOT passes, observation terms, truth misfit per term |
| `sda/assimilate_video.py` | case + expert pair -> `samples_sda_video_<size>.npz` (guided) / `..._free.npz` (control) |
| `sda/diagnostics_sda_video.py` | skill, skill by time from a pass, observation misfit, persistence, seams |
| `sda/configs/gs_video_obs.yaml` | the observing system for the `ssh_nt` state |
| `assimilate_video.slurm` | driver (lanes per GPU; also runs by hand with `bash`) |

Selftests (CPU, no store; the last two take a few minutes):

```bash
python -m diffusion.video_sequence --selftest
python -m sda.obs_video --selftest
python -m sda.case_video --selftest
python -m sda.assimilate_video --selftest
python -m sda.diagnostics_sda_video --selftest
```

## The state and the prior over a sequence

The state is `x (L, C, H, W)`: L hourly frames (24, starting at 00:00 UTC), the
seven channels of the experts, one 256 crop. The experts take exactly 6 frames
(`TemporalAttention` refuses anything else) and were trained with one noise
level for the whole window. So the prior over L frames is built from windows:
at every sampler call, 6-frame windows at stride S are denoised and their
estimates averaged frame by frame (`--blend hat|uniform|center`, `--stride`).
With L = 6 this is the plain prior, and `--stride 6` puts the windows side by
side with no overlap.

**What this construction cannot do.** With exact window denoisers on a Gaussian
sequence (`python -m diffusion.video_sequence --selftest`):

* a field with hour-to-hour correlation 0.999 keeps 46 to 69 % of its variance
  and correlates 0.11 at 12 h, where the truth has 0.99; a field with 0.7 is
  reproduced. Weights, stride 1 to 3, Langevin corrections, a junction-tree
  composition and time-dilated windows do not repair it. The loss happens above
  sigma about 1: after a coherent high-noise stage, blending below sigma 0.5
  costs nothing;
* under guidance, one observed hour still improves its neighbours over about
  one window length (error 0.32 of the prior std at the pass, 0.5 at 3 h, 0.8
  at 6 h, about 1 beyond), where windows side by side stop at the window edge.

**Measured on the step-90,000 pair** (unguided, validation dates with the
year-fraction clamp, 4 sequences x 3 members, `val_gate/<prior>/figs_prior_256/`).
Correlation between frames d hours apart, full field:

| | 3 h | 6 h | 12 h | 18 h | hourly change / truth's |
|---|---|---|---|---|---|
| `ssh_nt` truth | 1.00 | 1.00 | 0.99 | 0.98 | 1 |
| `hat_s6` (side by side) | 0.56 | -0.02 | -0.05 | -0.22 | 7.1 (49 at window starts, 0.83 inside) |
| `hat_s3` | 0.94 | 0.78 | 0.31 | 0.04 | 2.5 (3.2 at window starts) |
| `uniform_s3` | 0.94 | 0.78 | 0.31 | 0.04 | 2.6 (4.9 at window starts) |
| `hat_s2` | 0.95 | 0.80 | 0.34 | 0.08 | 2.5 |
| `center_s2` | 0.92 | 0.71 | 0.17 | -0.04 | 3.1 |
| `hat_s1` | 0.95 | 0.82 | 0.39 | 0.14 | 2.3 |
| `sst` truth | 0.97 | 0.92 | 0.81 | 0.71 | 1 |
| `sst`, `hat_s3` | 0.91 | 0.69 | 0.27 | 0.10 | 0.70 |
| `sst`, `hat_s1` | 0.92 | 0.74 | 0.33 | 0.13 | 0.64 |

The toy's prediction holds on the real experts, and stride and weights move it
little (`hat_s1` costs 2.7 times `hat_s3`). Blending also removes variance: the
spread between members falls from 0.89 to 0.74 prior std for `ssh_nt` and from
0.59 to 0.37 for `sst` against windows side by side. Velocities below 75 km
decorrelate at the true rate (0.19 against 0.26 at 3 h). Wind stress correlates
0.3 to 0.4 at 18 to 23 h in every setting, side by side included, where the
truth has 0: the samples share a fixed pattern on these dates.

So read every result as "how far does the blended prior carry an observation",
and look at the persistence table of the reports before the skill tables.
Experts trained with a noise level per frame (the network interface accepts
`sigma (B, T)`; training did not use it) or on longer or sparser windows are
what would remove the limit.

### Open experiment: chained windows (not built)

Kept for later by decision of 2026-11-28. Instead of blending all windows at
every step, assimilate the 6-hour window that holds a pass, then extend outward
one window at a time, each new window constrained to its 3 or 4 overlapping
frames of the previous one as pointwise observation terms (no change to the
experts: the overlap enters through the guidance, not as clean input frames).
On the Gaussian toy this reproduces the exact posterior by distance from the
pass. Known costs: information flows one way from the anchor window, a
daily-mean product has to be approximated per window, and the cost is one
guided run per window. Needs: an anchor/extension loop around
`sda.assimilate_video.sample_members` with `SequenceDenoiser` at L = 6, and an
overlap term built by `sda.obs_video`.

## Observation terms over time (`sda/configs/gs_video_obs.yaml`)

Every term of `sda.obs` acts on one frame and is affine in the state, so a term
on a time mean is the same term on the weighted mean of the frames
(`SeqTerm`). `time:` selects the weights:

| `time` | frames | products |
|---|---|---|
| `each` | one term per frame | `sst_sat` (hourly, clouds), `ssha_swot`, wind stress taken as known |
| `day_mean` | the 24 frames of a UTC day | `ssha_aviso`, `sst_radiometer`, `sss_cmems` |
| `span_mean` | all frames | weekly `sss_sat` (optional term) |

Measured on the store: a daily product is the mean of hours 00..23 UTC of its
day (`sst_radiometer` differs from that mean by 0.02 degC RMS, from the 12:00
frame by 0.11 degC). On a 00:00-aligned 24 h sequence the daily-mean operator
is therefore the product's own definition; the single-frame layer had to demean
the L4 SST and carry 0.20 degC for the mismatch.

The climatology of `sst` and `sss` is monthly and moves up to 0.4 and 0.6 sigma
over a day at the worst pixel, so every term uses the climatology of its own
frames. The case stores the fields of the first and last frame; the linear
interpolation between them is exact to 1e-4 sigma (printed by the builder).

`thin: auto` on a blurred product keeps one pixel per blur sigma. A field
blurred at 65 km over a 256 patch holds about 25 independent values; without
thinning the likelihood counts its 34,000 pixels as independent measurements.

`detide: true` subtracts the tide of the hour (`ssh - ssh_nt`, both in the
store) from a swath. It is off: on a 256 patch it changes nothing measurable
(truth misfit 0.062 m with, 0.063 m without, 16 validation passes). The swath's
misfit against the truth is a smooth, pass-dependent field of 2 to 10 cm that no
choice of hour removes; below about 16 km the swath agrees with the truth to
0.3 to 0.7 cm. The term therefore uses the swath at 6 cm, far above what its
small scales are worth. A term that compares swath and state after removing a
smooth field on the swath would use them at their real accuracy; not built.

Error stds are set a little above the truth's own misfit `rms(y - A(truth))`,
which `sda.case_video` prints and stores (`meta.truth_misfit`):

| term | assumed | truth misfit, validation (8 days) | training dates (8 days) |
|---|---|---|---|
| `sst_sat` | 0.05 degC | 0.033 | 0.021 |
| `ssh_swot` | 0.06 m | 0.063 | 0.028 |
| `ssh_aviso` | 0.015 m | 0.014 | 0.008 |
| `sst_l4` | 0.02 degC | 0.011 | 0.008 |
| `sss_l4` | 0.015 psu | 0.012 | 0.006 |

## Sampler and guidance strength

Two-stage Heun on the experts' own 64-step grid (the sampler the unguided
evaluation validated): the guided large-sigma expert down to the switch, the
guided small-sigma expert after; 127 guided calls. `--order 1` is Euler,
`--sampler vp` is `sda.vpsde.vp_sample`. The control (`--guidance off`) uses the
same sampler and the same seeds.

`gamma` inflates each term's variance by `gamma sigma^2`. GenDA's 0.1 goes with
its 256 small VP steps. On the 64-step grid with churn 10 a step moves the state
0.21 to 0.37 of the way to the guided estimate, and that estimate overshoots a
well-observed mode by up to `1 / gamma`: at 0.1 the misfit grows at every step
(a Gaussian toy reaches 1e5 prior stds), at 0.2 it is stable and the ensemble
spread matches the exact posterior (selftest of `sda.assimilate_video`).
Default: `--gamma-scale 2` (0.2). The script computes
`step fraction x guidance gain` over the grid and refuses to start above 1.9.

**Averaged observations and `--gamma-rows`.** The variance
`std^2 + gamma sigma^2` stands in for `std^2 + diag(A Cov(x | x_sigma) A^T)`.
For a pixel of one frame that diagonal is about `sigma^2`; for a daily mean
blurred at 65 km it is 3e-6 `sigma^2`. One `gamma` for every term therefore
under-weights the daily products by orders of magnitude at the noise levels
where their scales are decided: on the validation run the members miss
`ssh_aviso` by 7.8 and `sst_l4` by 12 error stds (the truth: 0.95 and 0.54). A
Gaussian sequence with the exact 24-frame denoiser reproduces it (9.8 and 20,
where the exact variance gives 1.9 and 1.1). `--gamma-rows C` sets
`gamma_i = gamma min(1, C g_i)`, with `g_i = sum_j a_i . a_j` over the rows of
the same term (`sda.obs_video.overlap_sums`, one backward and one forward of
the operator). A pointwise term has `g = 1` and is unchanged; every term gets
the gain bound `1 / gamma` that the stability check already uses (C = 1), or
half of it (C = 2, the default). On the toy, C = 1.25 gives misfits 2.1 and
1.0, C = 2.5 gives 2.6 and 1.3, all stable. `--gamma-rows 0` is the old rule.

Where pointwise terms already observe the field, they use the whole bound, and
an averaged term on top passes it: with the hourly temperature on 88 % of the
pixel-hours and the daily temperature added, the sampler diverged (validation
sequence 4; the run stops, nothing is written). An averaged row therefore gets
the share that pointwise terms leave on its footprint,
`gamma_i = gamma min(1, C g_i / (1 - f_i))` (`sda.obs_video.pointwise_cover`).

Measured on validation dates (8 x 8, blended windows, `val/hat_s3/all` against
the old rule in `val/hat_s3/all_gamma1`):

| | old rule | `--gamma-rows 2` |
|---|---|---|
| `ssh_nt` skill | 0.21 | 0.49 (0.39 to 0.68) |
| `sst` skill | 0.62 | 0.83 |
| `sss` skill | 0.01 | 0.17 (-0.10 to 0.38) |
| `ssh_nt` error on pass pixels at 0 / 6 / 12 h | 0.59 / 0.88 / 0.98 | 0.37 / 0.51 / 0.56 |
| `ssh_nt` error off the passes | 1.02 | 0.68 |
| `ssh_nt` correlation, frames 12 h apart (truth 0.99) | 0.54 | 0.82 |
| member misfit `ssh_aviso` / `sst_l4` / `sss_l4` (error stds) | 7.8 / 12 / 2.0 | 3.0 / 0.87 / 1.2 |
| spread / error, `ssh_nt` / `sst` | 0.51 / 0.55 | 0.57 / 1.11 |

Still open: `ssh_nt` spread is 0.57 of its error, its hourly change is 2.7
times the truth's (the blended prior's own defect), members fit the swath
closer than the truth does (0.39 against 1.04), and `ssh_aviso` is at 3.0.

bf16 against fp32 on the real pair (validation sequence 0, all terms): the
guidance correction agrees to cosine 0.999 at sigma 2, 0.5 and 0.1 and to 0.958
at sigma 20, with norm ratios within 0.4 %.

## Results, both periods (step-90,000 pair, `--gamma-rows 2`)

8 sequences x 8 members, all terms, `<split>/<prior>/all/figs_sda_video_256/`.
Error of the ensemble mean in prior stds; skill = 1 - error / control's.

| | train, blended | train, side by side | val, blended | val, side by side |
|---|---|---|---|---|
| `ssh_nt` error (skill) | 0.18 (0.82) | 0.43 (0.58) | 0.62 (0.49) | 0.78 (0.39) |
| `sst` skill | 0.81 | 0.75 | 0.83 | 0.79 |
| `sss` skill | 0.64 | 0.54 | 0.17 | 0.15 |
| `uag` / `vag` skill | 0.37 / 0.34 | 0.31 / 0.30 | 0.27 / 0.12 | 0.26 / 0.11 |
| `ssh_nt` correlation of frames 12 h apart (truth 0.99) | 0.91 | 0.39 | 0.82 | 0.39 |
| `ssh_nt` hourly change / truth (at window starts) | 2.1 (2.5) | 8.8 (59) | 2.7 | 7.4 (50) |
| `ssh_nt` spread / error | 1.56 | 1.76 | 0.57 | 0.98 |
| members' misfit to `ssh_aviso`, error stds | 1.3 | 2.7 | 3.0 | 3.8 |

`ssh_nt` error on the pixels of a SWOT pass, by hours from the pass (16 passes
per period; control about 1.0 on training dates, 1.3 on validation dates):

| hours | 0 | 1 | 2 | 3 | 6 | 9 | 12 |
|---|---|---|---|---|---|---|---|
| train, blended | 0.13 | 0.13 | 0.13 | 0.14 | 0.18 | 0.20 | 0.17 |
| train, side by side | 0.26 | 0.30 | 0.32 | 0.45 | 0.56 | 0.43 | 0.35 |
| val, blended | 0.37 | 0.37 | 0.39 | 0.42 | 0.51 | 0.56 | 0.56 |
| val, side by side | 0.37 | 0.49 | 0.54 | 0.65 | 0.85 | 0.78 | 0.68 |

* Blending lowers the `ssh_nt` error in both periods and keeps the analysis
  nearly flat in time from a pass; side by side, the error peaks 6 h from the
  pass and the hourly change at a window start is 50 to 59 times the truth's.
* Training and validation dates differ for `ssh_nt` (0.18 against 0.62) and
  `sss` (skill 0.64 against 0.17), not for `sst`. The validation dates are
  outside the trained part of the year (clamped year fraction).
* `ssh_nt` spread is 1.56 of the error on training dates and 0.57 on
  validation dates.

## Results, validation dates (step-90,000 pair, one `gamma` per term)

The old rule (`--gamma-rows 0`); the table above has the current one.
8 sequences x 8 members, all terms, `val/<prior>/all_gamma1/figs_sda_video_256/`.
Error of the ensemble mean in prior stds; skill = 1 - error / control's.

| channel | blended (`hat_s3`) | control | skill | side by side (`hat_s6`) | skill | spread / error, blended |
|---|---|---|---|---|---|---|
| `ssh_nt` | 0.97 | 1.24 | 0.21 (0.16 to 0.39) | 1.09 | 0.14 | 0.51 |
| `sst` | 0.38 | 0.99 | 0.62 (0.37 to 0.91) | 0.43 | 0.58 | 0.55 |
| `sss` | 0.92 | 0.93 | 0.01 (-0.12 to 0.05) | 0.92 | 0.02 | 0.50 |
| `uag` | 0.86 | 1.13 | 0.24 | 0.88 | 0.24 | 0.58 |
| `vag` | 0.93 | 1.04 | 0.10 | 0.96 | 0.08 | 0.57 |

`ssh_nt` error on the pixels of a SWOT pass, by hours from the pass (16 passes;
control 1.24 to 1.32):

| hours | 0 | 1 | 2 | 3 | 6 | 9 | 12 |
|---|---|---|---|---|---|---|---|
| blended | 0.59 | 0.61 | 0.65 | 0.70 | 0.88 | 1.02 | 0.98 |
| side by side | 0.60 | 0.72 | 0.80 | 0.94 | 1.23 | 1.18 | 1.04 |
| blended, patch mean removed | 0.23 | 0.26 | 0.31 | 0.38 | 0.63 | 0.79 | 0.78 |

* Blending does what the toy said: it carries a pass about 6 h (skill 0.52 at
  the pass, 0.44 at 3 h, 0.31 at 6 h, 0.21 at 12 h), where windows side by side
  have lost it by 6 h (0.05).
* Most of the remaining `ssh_nt` error at the pass is one number per patch and
  hour: 0.59 falls to 0.23 with the mean over the pass pixels removed. The
  swath is demeaned and the altimetry map, which should set that level, is
  hardly used (next point).
* The daily products are not fitted: members miss `ssh_aviso` by 7.8 and
  `sst_l4` by 12 error stds (see `--gamma-rows` above). `sss` has no other
  observation, hence no skill.
* The ensemble is over-confident: spread is half the error in every free
  channel (0.72 for `ssh_nt` with windows side by side).
* Guided `ssh_nt` is no more persistent than the control away from the passes
  (12 h correlation 0.54 against 0.42, truth 0.99) and its hourly change is 3.3
  times the truth's (control 2.5).

## Files

`case_video_<size>.npz` (one entry per sequence; normalised anomaly units):

```
truth_norm (N, L, C, H, W)   labels (N, L, nl)  sod, doy (N, L)  lon (N, H, W)
starts (N,)  time_unix (N, L)  pos (N, 2)  mask, lat (N, H, W)  std, is_log (C,)
clim_first, clim_last (N, C, H, W)   clim_ref (C, NY, NX)  mask_full  lat_full  dx_m
terms (JSON, one per YAML term)      term_of (N, M)  -> index into terms, -1 = unused slot
term_w (N, M, L) frame weights       term_frame (N, M) frame of a snapshot term, else -1
y_grid (N, M, H, W) NaN off-mask     obs_mask (N, M, H, W)      term_label (JSON)
vars, size, split, config, obs_spec, meta (JSON: truth_misfit, pass_cover, ...)
```

Only terms that carry data take a slot (about 77 per 24 h sequence).

`samples_sda_video_<size>.npz` is the `eval.gen_video` schema
(`gen_norm (N, K, L, C, H, W)` and the real side) plus the observation arrays
above, so `eval.diagnostics_video` and `sda.diagnostics_sda_video` both read it.
`meta.sda` records the settings, the stability number, the final
misfit^2 / variance per observation and its trace over the calls.

Members are seeded from `(seed, sequence start, member)` and written one file
each under `<output>.shards/`: a result does not depend on batching, an
out-of-memory retry halves the batch without changing anything, a killed run
resumes at the member, and `--shard i/n` lanes are merged by a final call
without `--shard`.

## Reading the report (`report_sda_video.md`)

Units are each channel's prior std; pixels within 16 px of the patch edge are
not scored.

* **Skill** = 1 - RMSE / RMSE of the control. With 8 sequences the table gives
  the range over sequences and how many are better than the control, not a
  p-value.
* **By time from a pass**: the error on the pixels of each SWOT pass, hour by
  hour. This is the curve that says how far the prior carries an observation.
  "Mean removed" drops the offset over those pixels at each hour.
* **Observation misfit** in units of each term's error std: truth near 1 means
  the assumed std is right; members well below the truth's value mean the
  ensemble fits the observations more closely than the truth does.
* **Persistence**: correlation between frames d hours apart, for the truth, the
  guided members and the control, above and below a wavelength of about 75 km.
  The control row is the blended prior on its own.
* **Hourly increments** relative to the truth's, by position relative to the
  window starts: a larger ratio on the step into a window start is a seam.

## Driver

```bash
# the unguided gate: what does blending do to the prior?
SPLITS=val PRIORS="hat_s3 hat_s6 hat_s2 center_s2 uniform_s3 hat_s1" OBS_ARMS="" \
    SEQS="0,2,4,6" K=3 STAGES="free" LANES=1 bash assimilate_video.slurm
# guided against control, both periods
PRIORS="hat_s3" OBS_ARMS="all" LANES="1 2" sbatch assimilate_video.slurm
# what the frames share: no SWOT, SWOT only, windows side by side
PRIORS="hat_s3 hat_s6" OBS_ARMS="all noswot swot" sbatch assimilate_video.slurm
```

Outputs under `aws_runs/runs/tide_nt_sda/`; knobs are listed in the script
header. `DOY_CLAMP="0 0.38"` is on by default (see `eval/README_video.md`).

Measured on one A100 (bf16, 256 patch, 24 frames, stride 3 = 7 windows): an
unguided call costs 0.135 s and 2 GB per member-window; a guided call with block
checkpointing (`--grad-ckpt`) 0.41 s and 4.8 GB, 34 GB for one member with all
its windows in one network call; without block checkpointing 0.45 s and 23 GB
per member-window. With 127 calls: 2 min per control member, 6 min per guided
member. A case of 8 sequences builds in 2 to 3 min on CPU.
