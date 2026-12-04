# sst_sss_monthly_check — cross-channel correlation by month

Analysis code (2026-12-04). The cross-channel figure of
`prior_gulfstream_256_anneal_ft_hisig` (step 1,260,000) shows a real sst-sss correlation
of 0.12 against 0.50 generated. Question: is the real value a bug?

It is not. The eval's real side is the validation split (26 May - 1 Jul 2017), where sst
and sss are weakly coupled; the model was trained on January to late May.

| | Jan | Feb | Mar | Apr | May | Jun | generated |
|---|---|---|---|---|---|---|---|
| pooled sst-sss correlation | 0.79 | 0.71 | 0.50 | 0.33 | 0.25 | 0.20 | 0.51 |
| per-256-patch median | 0.70 | 0.76 | 0.72 | 0.43 | 0.43 | 0.18 | 0.68 |

Over the splits: train 0.49 pooled / 0.66 per patch, validation 0.16 / 0.17. These are
computed without the eval's interior mask; with it the validation and generated pooled
values are the figure's 0.12 and 0.50.

`tau_x`-`tau_y` shifts the same way (0.10-0.20 in Jan-Apr, 0.45 / 0.43 in May / Jun,
generated 0.19). So the sst-sss and tau_x-tau_y cells of the eval's "generated - real"
matrix are mostly a train/validation seasonal shift; compare against `--split train`
real fields before reading them as model error.

## Run (from the repo root, `datorch` environment)

```bash
OUT=aws_runs/analysis/sst_sss_monthly_2026-12-04
python sst_sss_monthly_check/monthly_compute.py $OUT/monthly_corr.npz   # real 7x7 matrices per month
python sst_sss_monthly_check/monthly_plot.py    $OUT                    # fig_monthly_crosschannel.png
```

`monthly_compute.py` rebuilds the anomalies from the stores with the run's own
climatology and normalisation (checked bit-exact against the saved eval patches), every
8th hour, full frame, pixels weighted by the eval's stride-64 256-tile coverage.
