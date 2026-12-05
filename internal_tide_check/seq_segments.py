"""Is the semidiurnal wave of a 24 h sequence carried from one part of the day to the next?

    python internal_tide_check/seq_segments.py <out dir> <label>=<run name> [<label>=<run name> ...]

For each sequence the 24 h are cut into four 6 h segments (hours 0-5, 6-11, 12-17, 18-23) and,
separately, into two 12 h halves. Each segment gets its own M2 fit (mean + trend + cos/sin),
for sea level and for the two ageostrophic velocity components, giving a complex amplitude
C_s. Referred to one time origin (G_s = C_s e^{i w t_s}, t_s the segment centre) a steady wave
has the same G in every segment.

* amplitude: band power of each segment relative to the real sequence, same segment, same fit;
* carry: pattern correlation (real part, so the phase must advance at the M2 rate) between the
  G of two segments 6, 12 and 18 h apart (12 h for the halves), for members of the run and
  for the real sequence;
* correlation of each segment with the real wave of that segment.

If the segments have the real amplitude but do not correlate with each other, the wave is
there in each window and its phase is not carried; if the amplitude itself falls, it is damped.
The 6-frame fit amplifies frame-to-frame noise about six times (sine part), which lowers the
measured carry of a generated sequence; the 12 h halves (noise gain 0.4-0.7) are the check.
Band 140-260 km (the 6-frame fit is valid above ~120 km). Writes ``seq_segments.json``.
"""
import json
import sys

import numpy as np

OUT = sys.argv[1]
RUNS = [a.split("=", 1) for a in sys.argv[2:]]
W = 2 * np.pi / 12.4206012; DX = 1.8183302; N = 256
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY); M = (KR >= 1 / 260) & (KR < 1 / 140)
yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
han = np.outer(np.hanning(N), np.hanning(N))
CH = {"sea level": [0], "velocity": [3, 4]}


def seg_amp(x, L):
    """x (..., 24, N, N) real -> band coefficients of G_s for the 24 // L segments, shape (S, ..., n_modes)."""
    t = np.arange(L) - (L - 1) / 2; P = np.linalg.pinv(np.stack([np.ones(L), t, np.cos(W * t), np.sin(W * t)], 1))
    out = []
    for s in range(24 // L):
        xs = np.moveaxis(x[..., L * s:L * s + L, :, :], -3, 0).astype(np.float64)
        C = np.tensordot(P[-2], xs, axes=(0, 0)) + 1j * np.tensordot(P[-1], xs, axes=(0, 0))
        sh = C.shape; c = C.reshape(-1, N * N); c = c - (c @ PA.T) @ A.T
        out.append((np.fft.fft2(c.reshape(-1, N, N) * han).reshape(sh)[..., M]) * np.exp(1j * W * (L * s + (L - 1) / 2)))
    return np.stack(out)


def carry(G, lag):
    """mean pattern correlation between segments ``lag`` apart; G (S, comp, n[, K], modes), components pooled."""
    v = []
    for s in range(G.shape[0] - lag):
        a, b = G[s], G[s + lag]
        num = (a * np.conj(b)).sum((0, -1)).real; den = np.sqrt((np.abs(a) ** 2).sum((0, -1)) * (np.abs(b) ** 2).sum((0, -1)))
        v.append(num / den)
    return float(np.mean(v))


f3 = lambda v: ", ".join(f"{x:.2f}" for x in v)
res = {}
for lab, run in RUNS:
    for split in ("train", "val"):
        root = f"aws_runs/runs/{run}/s0090000_l0090000/{split}/hat_s3"
        z = np.load(f"{root}/samples_sda_video_256_free.npz", allow_pickle=True); std = z["std"]
        tn = z["truth_norm"]; gf = z["gen_norm"]; ga = np.load(f"{root}/all/samples_sda_video_256.npz", allow_pickle=True)["gen_norm"]
        print(f"\n===== {lab} ({run}), {'training' if split == 'train' else 'validation'} dates, 140-260 km", flush=True)
        for L in (6, 12):
            lags = range(1, 24 // L)
            for var, ch in CH.items():
                G = {"real": np.stack([seg_amp(tn[:, :, c] * std[c], L) for c in ch], 1),               # (S, comp, n, modes)
                     "control": np.stack([seg_amp(gf[:, :, :, c] * std[c], L) for c in ch], 1),           # (S, comp, n, K, modes)
                     "guided": np.stack([seg_amp(ga[:, :, :, c] * std[c], L) for c in ch], 1)}
                pw = {k: (np.abs(g) ** 2).sum((1, -1)) for k, g in G.items()}                             # (S, n[, K])
                r = {"real": dict(carry=[carry(G["real"], lag) for lag in lags])}
                gt = G["real"][:, :, :, None]
                for k in ("control", "guided"):
                    amp = np.sqrt(pw[k].mean(-1).sum(1) / pw["real"].sum(1))                              # per segment, pooled over sequences
                    num = (G[k] * np.conj(gt)).sum((1, -1)).real; den = np.sqrt((np.abs(G[k]) ** 2).sum((1, -1)) * (np.abs(gt) ** 2).sum((1, -1)))
                    r[k] = dict(amp=amp.tolist(), carry=[carry(G[k], lag) for lag in lags], corr_real=(num / den).mean((1, 2)).tolist())
                apart = " / ".join(str(L * lag) for lag in lags)
                print(f"  {L} h segments, {var}: carry of the real wave {apart} h apart: {f3(r['real']['carry'])}")
                for k in ("control", "guided"):
                    print(f"     {k:8s} amplitude / real by segment: {f3(r[k]['amp'])} | carry {apart} h apart: {f3(r[k]['carry'])} | correlation with the real wave by segment: {f3(r[k]['corr_real'])}", flush=True)
                res[f"{lab}_{split}_{L}_{var}"] = r
        del tn, gf, ga, z
json.dump(res, open(f"{OUT}/seq_segments.json", "w"), indent=1)
print("\nwrote", f"{OUT}/seq_segments.json")
