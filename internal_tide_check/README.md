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

Limits: 15 full-frame dates and 8 sequences per split; surface only; semidiurnal only
(the box is poleward of the diurnal critical latitudes); for generated samples the wave
is identified by wavelength and direction, not by a measured frequency.
