# internal_tide_check — semidiurnal internal-tide signature in generated sequences

Analysis code (2026-12-04). Question: does the two-expert video prior produce the
semidiurnal internal tide in `ssh_nt`, does the 24-hour blended-sequence method keep it,
and does assimilation recover the real one?

Report with figures and tables: https://claude.ai/artifact/Jkbne4RkB5UzsrWm4y8485

## Method

Per pixel, least-squares fit of mean + trend + M2 cos/sin (12.42 h) over the hourly
frames; the two coefficients form a complex amplitude `C`, sea level ~ `Re(C e^{-iwt})`
with `t` from the window centre. The radial spectrum of `C` gives the wavelength; its
2-D spectrum puts a travelling wave on the side it travels to.

The short fits are calibrated on real data against a Hann-weighted 61 h fit at the same
place and time. They match that reference only above a wavelength limit:

| fit length | reliable above |
|---|---|
| 6 h  | ~120 km |
| 12 h | ~90 km |
| 24 h | ~60 km |

Below the limit the 6 h fit is dominated by faster motion (it amplifies a 6.2 h wave
2.5-6x); do not read it as semidiurnal there.

## Inputs

- `aws_runs/runs/tide_nt_eval_traindates/` — unguided 6-frame windows (256 and full
  frame) and the real windows of the same dates (`real_train/`).
- `aws_runs/runs/tide_nt_sda_nocap/` — 24 h sequences, unguided control (`_free`) and
  guided (`all`), training and validation dates.
- The gulfstream stores (`dynamic/ssh_nt`) for the 61 h reference.

## Run order (from the repo root, `datorch` environment)

```bash
OUT=aws_runs/analysis/internal_tide_gen_2026-12-04
python internal_tide_check/it_compute.py  $OUT ts_d0.5,asis,ts_d0.5_nocap   # 256 windows + 61 h reference
python internal_tide_check/it_analyse.py  $OUT    # spectra, coherence with the reference, sectors
python internal_tide_check/it_null.py     $OUT    # direction null test (shuffled cos/sin parts)
python internal_tide_check/it_full.py     $OUT    # full frame: resolves the ~183 km ring
python internal_tide_check/it_m4.py       $OUT    # joint M2 + M4 fit: the 77 km ring is quarter-diurnal
python internal_tide_check/it_plot.py     $OUT    # fig_internal_tide_generated.png
python internal_tide_check/sda_compute.py $OUT    # 24 h sequences: 6, 12, 24 h fits
python internal_tide_check/sda_analyse.py $OUT    # spectra, direction, skill against truth
python internal_tide_check/sda_swath.py   $OUT    # amplitude on vs off the SWOT footprints
python internal_tide_check/sda_plot.py    $OUT    # fig_internal_tide_sda_nocap.png
python internal_tide_check/sda_plot24.py  $OUT    # fig_internal_tide_sda_nocap_24h.png
python internal_tide_check/uv_compute.py  $OUT    # ssh_nt, uag, vag amplitudes: real 6 h, real 61 h, generated
python internal_tide_check/uv_analyse.py  $OUT    # velocity signatures, fig_internal_tide_velocity.png
python internal_tide_check/sda_uv_compute.py $OUT # same three variables on the 24 h SBDA sequences
python internal_tide_check/sda_uv_analyse.py $OUT # velocity against own sea level and against the real wave
python internal_tide_check/sda_uv_plot.py    $OUT # fig_internal_tide_velocity_sda.png
python internal_tide_check/wave_census.py    $OUT # which wave classes are in the stores: fig_wave_census.png
python internal_tide_check/niw_sda_compute.py $OUT # near-inertial fit on the 24 h SBDA sequences
python internal_tide_check/niw_sda_analyse.py $OUT # tables, fig_niw_sda.png
python internal_tide_check/niw_sda_maps.py    $OUT # lat/lon maps: fig_niw_maps_{train,val,time}.png
```

Each script writes its arrays (`it_*.npz`, `sda_*.npz`) and figures to `$OUT`; the plot
scripts read those arrays.

## Findings (step-90,000 experts)

- Real, full frame: ring at ~183 km (167-200 km bin), 5.9 mm rms amplitude at
  110-200 km, travelling south (-76 deg, atan2(north, east)). A second ring near 77 km
  in the 6 h fit is the quarter-diurnal wave (1.45 mm).
- Unguided 6-frame windows, full frame: peak in the same bin, 7.6 mm (real 6-frame fit
  6.7 mm), net travel south (-87 deg, strength 0.09 vs real 0.13-0.16, shuffled null
  0.02-0.03); 2-5x too much power above 200 km; no 77 km ring.
- 24 h blended sequences: about the real power near 140-160 km, 5-60x too much above
  200 km in the control, and the direction of travel is lost beyond one window
  (0.02-0.04 over 12-24 h, real 0.20-0.35).
- Guided: pattern correlation with the real wave 0.25-0.29 (ensemble mean) on training
  dates, zero on validation dates. On validation dates the guided ensemble mean has
  1.7-2.1x the fitted amplitude on the SWOT footprints as off them (truth and control
  ~1.0): a pass observed at one hour leaves a time-local imprint.

## Ageostrophic velocities (`uv_compute.py`, `uv_analyse.py`)

Is the internal tide in the generated `uag` / `vag`, and does it match the wave in the same
sample's sea level? The stores define `uag = u - ug`, so a linear wave of sea-level amplitude
`eta` has `C_uag = g(-i w eta_x + (w^2/f) eta_y)/(w^2 - f^2)` and
`C_vag = g(-i w eta_y - (w^2/f) eta_x)/(w^2 - f^2)` (surface momentum balance, pointwise).
Unguided full-frame windows, 15 training dates, 3 members; band 140-250 km:

| | real, 61 h reference | real, 6 frames | generated, 6 frames |
|---|---|---|---|
| amplitude uag / vag (cm/s) | 4.2 / 3.8 | 5.7 / 6.1 | 5.0 / 4.2 |
| coherence with the prediction from its own sea level | 0.85 | 0.59 | 0.88 (null 0.04) |
| fit velocity = a x along-gradient + b x across (wave: 1, 1; no wave velocity: 0, 0.64) | 1.01, 1.00 | 0.99, 0.98 | 0.93, 1.02 |
| clockwise / anticlockwise power (free wave: 10-25) | 16.4 | 5.0 | 10.0 |
| net northward travel (null -0.01) | -0.13 | -0.12 | -0.06 |

- Yes: the generated velocities carry the wave. Their spectrum peaks in the 183 km bin
  (2.6 times the 224 km bin, 5.3 times the 289 km bin; real reference 3.5 and 8.1 times), and
  the velocity agrees with what the sample's own sea level implies in amplitude and phase
  (gain 1.00, phase 0.6 degrees), as well as the real reference does.
- The agreement is not a by-product of subtracting `ug`: sea level with no wave velocity
  would give a = 0 and a rotary ratio of 1; the samples give a = 0.93 and 10.
- Southward travel is there but weak (-0.06 against -0.13), as for sea level.
- For velocity the 6-frame fit is not a clean semidiurnal estimate even above 120 km: on real
  data its coherence with the 61 h reference is 0.71 at 140-250 km (0.98-0.99 for sea
  level), because other fast ageostrophic motion leaks in. At 250-500 km the real 6-frame
  amplitude is 4.3 / 4.7 cm/s against 2.0 / 2.1 in the reference; the generated windows have
  2.5 / 2.4, so they hold about half of that non-tidal fast motion.
- Below 140 km the along-gradient coefficient drops in the same way for real and generated
  6-frame fits (0.56 and 0.50 at 100-140 km; reference 0.73).

## Ageostrophic velocities in the SBDA sequences (`sda_uv_*.py`)

Same check on `tide_nt_sda_nocap`: 24-hour blended sequences on 256-pixel patches, 8 sequences
x 8 members per split, unguided control and guided. The runs observe sea level (AVISO, SWOT),
temperature, salinity and wind stress; **no velocity is observed**. A 466 km patch holds the
183 km wave in a few Fourier modes only, so the band is 140-260 km and numbers are coarser
than the full-frame ones. On real patches the velocity fit agrees with the 61 h reference
with coherence 0.82-0.94 (6 h), 0.92-0.94 (12 h), 0.89-0.95 (24 h).

24 h fit, 140-260 km:

| | sea level (mm) | uag / vag (cm/s) | coherence with own sea level | a, b | rotary | net north |
|---|---|---|---|---|---|---|
| training dates, real | 7.6 | 5.5 / 5.1 | 0.74 | 0.93, 0.95 | 18.4 | -0.33 |
| training dates, unguided control | 13.6 | 3.0 / 2.8 | 0.44 | 0.19, 0.24 | 11.2 | -0.18 |
| training dates, guided | 9.7 | 4.0 / 3.5 | 0.53 | 0.42, 0.43 | 14.3 | -0.37 |
| validation dates, real | 7.3 | 5.2 / 4.7 | 0.74 | 0.82, 0.91 | 14.5 | -0.34 |
| validation dates, unguided control | 12.9 | 3.6 / 3.3 | 0.47 | 0.29, 0.32 | 14.5 | -0.08 |
| validation dates, guided | 18.8 | 3.4 / 3.1 | 0.33 | 0.10, 0.14 | 12.6 | -0.17 |

(null coherence, sea level of another sequence: 0.03-0.05.)

Pattern correlation with the real semidiurnal amplitude of the same date (6 / 12 / 24 h fits):

| | control members | guided members | guided ensemble mean | skill of the guided mean |
|---|---|---|---|---|
| training dates, velocity | 0.01 / 0.02 / 0.02 | 0.25 / 0.27 / 0.40 | 0.41 / 0.40 / 0.56 | +0.11 / +0.16 / +0.35 |
| training dates, sea level | 0.03 / -0.01 / -0.02 | 0.15 / 0.16 / 0.18 | 0.28 / 0.28 / 0.29 | -0.39 / -0.38 / -0.65 |
| validation dates, velocity | -0.06 / -0.04 / 0.00 | -0.02 / -0.01 / 0.02 | -0.04 / -0.01 / 0.05 | -0.23 / -0.11 / -0.06 |
| validation dates, sea level | -0.09 / -0.03 / 0.03 | -0.09 / -0.08 / -0.03 | -0.15 / -0.09 / -0.02 | -1.1 / -3.9 / -4.8 |

- **The sequences hold a tidal velocity signal, weaker than real and only partly tied to their
  own sea level.** In the first 6 h (one window) the control is close to real data: 4.8 / 4.2
  cm/s against 5.2 / 4.9, coherence 0.69 against 0.74. Over 24 h the velocity amplitude falls to
  55 % of real while the sea-level amplitude rises to 1.8 times real, and the coherence drops
  to 0.44 (gain 0.23): most of the semidiurnal-band sea level of a long sequence has no wave
  velocity with it. What velocity there is still rotates clockwise like a wave (11-14).
- **Guidance on training dates recovers part of the real tidal velocity without observing
  velocity**: correlation 0.40 per member and 0.56 for the ensemble mean on the 24 h fit
  (control 0.02), positive skill (+0.35; +0.28 against the 61 h reference), southward travel
  back to the real value (-0.37, real -0.33, control -0.18). The spread over sequences is
  wide (0.09 to 0.85 per sequence). This is better than for sea level in the same runs
  (0.18 / 0.29, negative skill).
- The velocity skill does not come through the wave relation: the velocity implied by the
  guided sea level correlates only 0.09 (members) and 0.12 (ensemble mean) with the real one.
- **On validation dates there is no velocity skill** (correlation -0.02 to 0.05), and guidance
  makes the sample less consistent: sea level grows to 18.8 mm (2.6 times real), the velocity
  stays at the control's level, coherence falls from 0.47 to 0.33. The members agree with each
  other in sea level (0.51) but not in velocity (0.08): the imprint of the SWOT passes on sea
  level is not a wave.
- Not settled by these runs: whether the training-date skill is the prior recognising dates
  it was trained on. The validation runs are not a clean test of transfer either, because
  their year fraction (0.40-0.49) is clamped to 0.38, the end of the trained range.

## Other internal waves: census of the stores (`wave_census.py`)

30 days of real hourly fields (hours 1440-2159), 7.3 km blocks. Periods under 26 h hold 37 %
of the variance of `uag`, `vag` but 0.9 % of the variance of `ssh_nt`.

| | velocity variance, (cm/s)^2 | sea-level variance, mm^2 | where |
|---|---|---|---|
| near-inertial, 26-17 h | 81 (23 % of the total 360) | 26, mostly above 500 km | wavelengths above 250 km |
| semidiurnal, 13.2-11.6 h | 21 | 25 | ring at 140-250 km |
| M4, 6.6-5.8 h | 1.8 | 1.3 | 70-100 km |
| rest of 11.6-2 h | 14 | 5.4 | below 70 km (velocity) |

- Near-inertial motion is the largest wave signal in the ageostrophic velocity: 95-98 %
  clockwise, peak period 24.8 / 20.6 / 19.5 h at 31.8 / 34.9 / 38.0 N (local inertial 22.7 /
  20.9 / 19.5 h). It leaves almost nothing in sea level.
- Above the tidal frequency the sea-level energy lies on and below the mode-1 dispersion curve
  `w^2 = f^2 + c^2 k^2`, with c = 3.3 m/s fixed by the 183 km ring; the same curve passes
  through the M4 wave at 77 km. Nothing sits above the curve at wavelengths under ~250 km.
- Out of reach: periods under 2 h, wavelengths under ~15 km, solitary and lee waves.

## Near-inertial motion in the SBDA sequences (`niw_sda_compute.py`, `niw_sda_analyse.py`)

`w = uag + i vag`; per pixel over the 24 h of a sequence, least squares on mean + trend +
clockwise and anticlockwise rotation at the pixel's inertial frequency + the same pair at M2.
The clockwise inertial amplitude `A_cw` is the near-inertial wave. The estimator has unit
response at 19-23 h, zero at M2 and for anticlockwise motion, 0.30 at 48 h. On real data it
agrees with a 97 h reference with coherence 0.92-0.94 (gain 1.07-1.13). Everything is on the
whole patch in physical space: only 16-34 % of the clockwise power is uniform over a patch.
A 24 h window cannot tell which period fits best (the explained variance is flat from 16 to
40 h), so the evidence is the sense of rotation and the agreement with the reference.

| | clockwise amplitude (cm/s) | clockwise / anticlockwise power | correlation with real: members | ensemble mean | phase error of the patch mean |
|---|---|---|---|---|---|
| training dates, real | 11.6 | 9.5 | | | |
| training dates, unguided control | 7.9 | 5.6 | 0.08 | 0.15 | 57 deg |
| training dates, guided | 9.9 | 7.1 | 0.46 | 0.59 | 13 deg |
| validation dates, real | 13.3 | 13.4 | | | |
| validation dates, unguided control | 10.5 | 10.8 | 0.07 | 0.10 | 63 deg |
| validation dates, guided | 9.3 | 7.0 | 0.19 | 0.29 | 47 deg |

- **The sequences hold near-inertial motion**: clockwise, 70-85 % of the real amplitude.
- **Training dates: guidance recovers it.** Correlation 0.46 per member and 0.59 for the
  ensemble mean (control 0.08 / 0.15), skill of the ensemble mean +0.36, better in every
  sequence (guided minus control 0.38, 5-95 % range 0.28-0.48). The patch-mean rotation is
  timed to 13 degrees, under one hour. The pattern inside the patch is also recovered (0.37 /
  0.52 with the patch mean removed).
- **Validation dates: weak but real.** 0.19 per member and 0.29 for the ensemble mean (control
  0.07 / 0.10); guided beats control in 7 of 8 sequences (difference 0.12, range 0.04-0.21);
  skill of the ensemble mean +0.07. Timing error 47 degrees against 63 for the control (90 is
  no information), and the amplitude is 30 % low. Unlike the internal tide, which showed no
  validation skill at all.
- Not tested here: whether the skill comes through the observed wind stress, which is what
  forces these waves.

`niw_sda_maps.py` draws the same amplitudes in longitude / latitude: colour = `|A_cw|`, arrows
= the near-inertial velocity at the middle of the sequence, for the real field, the guided
ensemble mean, one guided member and one unguided member (`fig_niw_maps_{train,val}.png`,
four sequences from best to worst), and the velocity at hours 0, 6, 12, 18 for the best
sequence of each split (`fig_niw_maps_time.png`). The ensemble mean is smoother and weaker
than a member wherever the members disagree on timing, so low amplitude in that column marks
where the observations do not fix the phase.

## Chained windows against blended windows (`run_sequences.sh`, `seq_compare.py`, `seq_segments.py`)

2026-12-05. The sequence scripts (`sda_*.py`, `niw_sda_*.py`) take the run folder as a second
argument (default `tide_nt_sda_nocap`); `run_sequences.sh <out> <run>` runs all of them.
`tide_nt_sda_chain` (chained windows, `sda/assimilate_chain.py`) is compared with
`tide_nt_sda` (blended windows, same first-step guard): same 8 sequences, 8 members, seeds
and observations per split, so differences are paired by sequence.

```bash
OUT=aws_runs/analysis/internal_tide_chain_2026-12-05
bash internal_tide_check/run_sequences.sh $OUT/tide_nt_sda_chain tide_nt_sda_chain
bash internal_tide_check/run_sequences.sh $OUT/tide_nt_sda       tide_nt_sda
python internal_tide_check/seq_compare.py  $OUT blended=$OUT/tide_nt_sda chained=$OUT/tide_nt_sda_chain | tee $OUT/tables_seq_compare.txt
python internal_tide_check/seq_segments.py $OUT blended=tide_nt_sda chained=tide_nt_sda_chain | tee $OUT/tables_seq_segments.txt
```

24 h fits, blended -> chained (5-95 % ranges over sequences are in `tables_seq_compare.txt`):

| | training dates | validation dates | real |
|---|---|---|---|
| **sea level, semidiurnal, 90-260 km** | | | |
| amplitude / real, control | 1.45 -> 0.65 | 1.64 -> 0.68 | 1 |
| amplitude / real, guided | 1.25 -> 0.59 | 2.48 -> 0.75 | 1 |
| power above 220 km / real, control | 20.8 -> 0.7 | 24.9 -> 0.7 | 1 |
| power above 220 km / real, guided | 6.9 -> 0.8 | 33.5 -> 1.0 | 1 |
| net northward travel, control | -0.03 -> -0.21 | -0.01 -> -0.13 | -0.50 / -0.48 |
| net northward travel, guided | -0.19 -> -0.19 | -0.10 -> -0.20 | -0.50 / -0.48 |
| amplitude on / off the SWOT footprints, guided mean | 1.42 -> 1.11 | 1.76 -> 1.29 | 1.17 / 0.96 |
| correlation with the real wave, guided mean | 0.30 -> 0.20 | 0.00 -> 0.00 | |
| **velocity, semidiurnal, 140-260 km** | | | |
| amplitude / real, guided | 0.70 -> 0.82 | 0.65 -> 0.92 | 1 |
| along-gradient coefficient a, control | 0.22 -> 1.28 | 0.29 -> 1.57 | 0.93 / 0.82 |
| along-gradient coefficient a, guided | 0.40 -> 1.24 | 0.10 -> 1.28 | 0.93 / 0.82 |
| clockwise / anticlockwise power, guided | 15.1 -> 19.7 | 11.3 -> 20.7 | 18.4 / 14.5 |
| correlation with the real velocity, guided mean | 0.51 -> 0.44 | 0.05 -> 0.10 | |
| **near-inertial, whole patch** | | | |
| clockwise amplitude / real, guided | 0.86 -> 0.92 | 0.70 -> 0.88 | 1 |
| clockwise / anticlockwise power, guided | 7.3 -> 10.2 | 7.1 -> 14.7 | 9.5 / 13.4 |
| correlation with the real amplitude, members | 0.45 -> 0.39 | 0.20 -> 0.18 | |
| correlation with the real amplitude, guided mean | 0.59 -> 0.51 | 0.29 -> 0.25 | |
| guided minus control (members) | +0.39 -> +0.35 | +0.13 -> +0.17 | |
| timing error against the 97 h reference (deg) | 45 -> 44 | 47 -> 62 | |

Carry of the wave between the two 12 h halves of a sequence (`seq_segments.py`, 140-260 km;
pattern correlation of the two fitted amplitudes at a common time origin):

| | real | blended control / guided | chained control / guided |
|---|---|---|---|
| sea level, training / validation | 0.90 / 0.93 | -0.37, 0.08 / -0.41, 0.11 | 0.49, 0.31 / 0.41, 0.28 |
| velocity, training / validation | 0.57 / 0.52 | 0.14, 0.24 / 0.12, 0.11 | 0.42, 0.41 / 0.24, 0.29 |

- **The chain removes what was not a wave.** The semidiurnal-band sea level of the blended
  sequences was 7 to 34 times too strong above 220 km and, guided, 1.4 to 1.8 times stronger
  on the SWOT footprints. Chained, the power above 220 km is 0.7 to 1.0 of real and the
  footprint excess is mostly gone (members 1.00, ensemble mean 1.1 to 1.3).
- **What is left behaves like a wave over the whole day.** The velocity now follows the
  sample's own sea level over 24 h (a 0.1-0.4 -> 1.2-1.6; rotary 20-23, a free wave gives
  10-25), and the control sequences travel south again (-0.13 to -0.21, blended ~0, real
  -0.5). a above 1 means the sea-level wave is weak for its velocity.
- **The wave is not damped, its phase is only partly carried.** Every 6 h segment of a chained
  sequence has 0.8 to 1.3 of the real sea-level amplitude, but the 24 h fit gives 0.6 to 0.75
  because the segments agree with each other at 0.3 to 0.5 where the real wave agrees at 0.9.
  For velocity the carry is closer to real (0.24 to 0.42 against 0.52 to 0.57).
- **Recovery of the real wave is not better.** Validation dates: still none for the internal
  tide (sea level 0.00, velocity 0.10 with a range over sequences that includes zero).
  Training dates: slightly lower than blended (sea level 0.30 -> 0.20, velocity 0.51 -> 0.44),
  within the spread of 8 sequences except for velocity members (-0.08, range -0.15 to -0.02).
- **Near-inertial motion: more of it and a cleaner rotation, recovered about as before.**
  Amplitude 0.88 to 0.92 of real, rotary ratio close to real. Correlation with the real
  motion is a little lower on training dates (members -0.06, range -0.12 to -0.01) and
  unchanged on validation dates (-0.02, range -0.07 to +0.03); guidance still beats the
  control there (+0.17, range 0.06 to 0.27, 6 of 8 sequences).

Not used as evidence: the coherence between a sample's velocity and the wave prediction from
its own sea level. It is 0.86 for a sample with no wave velocity at all (the prediction and
`uag = u - ug` share the geostrophic term), so only a, b and the rotary ratio are reported.
The 24 h near-inertial fit also responds to diurnal motion (0.84-0.93 at O1 / K1).

Limits: 15 full-frame dates and 8 sequences per split; surface only; semidiurnal only
(the box is poleward of the diurnal critical latitudes); for generated samples the wave
is identified by wavelength and direction, not by a measured frequency.

## Runs on another grid (`grid.py`, 2026-12-05)

The sequence scripts (`sda_*`, `niw_sda_*`, `seq_*`) take the grid from `grid.py`:
`ITC_COARSEN` (default 1) is the block-mean factor applied to store frames and to the pixel
size, `ITC_N` (default 256) the side of the run's fields in pixels. With the defaults the
stored native tables are reproduced exactly. For the run on the 2x grid:
`ITC_COARSEN=2 ITC_N=256` for the whole tile, `ITC_COARSEN=2 ITC_N=128` for the tile cut to
the native patch. `seq_compare.py` reads each run's grid from its own files, so runs on
different grids can be put side by side. Results: `scale_transfer_check/README.md`, section
"Chained 24 h SBDA on the 2x grid".
