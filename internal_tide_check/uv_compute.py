"""Semidiurnal complex amplitudes of ssh_nt, uag and vag: real 6-frame, real 61 h reference, generated.

    python internal_tide_check/uv_compute.py <out dir>

Full-frame (576x928) training-date windows of the unguided two-expert video prior
(``tide_nt_eval_traindates``, arm ts_d0.5). Same fit as ``it_full.py``: per pixel, mean + trend
+ M2 cos/sin over the 6 hourly frames, ``C = a + i b`` so the field is ``Re(C e^{-iwt})``; the
reference is a Hann-weighted 61 h fit (with t^2 and diurnal terms) read from the stores.
Writes ``uv_amplitudes.npz`` with ``ref61``, ``real6`` (3, n, NY, NX) and ``gen6`` (3, n, k, NY, NX),
variables in the order ssh_nt (m), uag, vag (m/s).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr

OUT = sys.argv[1]
W = 2 * np.pi / 12.4206012; HALF = 30
VARS = ["ssh_nt", "uag", "vag"]; CH = [0, 3, 4]


def design(t, long):
    cols = [np.ones_like(t), t]
    if long:
        cols += [t * t, np.cos(2 * np.pi * t / 24), np.sin(2 * np.pi * t / 24)]
    return np.stack(cols + [np.cos(W * t), np.sin(W * t)], 1)


def fit(x, t, long=False, w=None):
    G = design(t, long)
    if w is not None:
        G = G * w[:, None]; x = x * w.reshape(-1, *([1] * (x.ndim - 1)))
    P = np.linalg.pinv(G)
    return (np.tensordot(P[-2], x, axes=(0, 0)) + 1j * np.tensordot(P[-1], x, axes=(0, 0))).astype(np.complex64)


g = np.load("aws_runs/runs/tide_nt_eval_traindates/s0090000_l0090000/ts_d0.5/samples_video_full.npz", allow_pickle=True)
names = json.loads(str(g["vars"])); assert [names[c] for c in CH] == VARS
std = g["std"]; starts = g["starts"]; pos = g["pos"]; n = len(starts)
t6 = np.arange(6) - 2.5
truth = g["truth_norm"]; NY, NX = truth.shape[-2:]
real6 = np.stack([fit(np.nan_to_num(np.moveaxis(truth[:, :, c], 1, 0)) * std[c], t6) for c in CH])
del truth
gen = g["gen_norm"]
gen6 = np.stack([fit(np.moveaxis(gen[:, :, :, c], 2, 0) * std[c], t6) for c in CH])
del gen
print("full frame", NY, NX, "windows", n, "members", gen6.shape[2], "starts", starts.tolist())

root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]


def read(v, h):
    for off, m, z in stores:
        if off <= h < off + m:
            return np.asarray(z[f"dynamic/{v}"][h - off])


ref61 = np.zeros((3, n, NY, NX), np.complex64); nfr = np.zeros(n, int)
for i in range(n):
    s = int(starts[i]); y, x = map(int, pos[i])
    hrs = np.arange(s + 2 - HALF, s + 3 + HALF); hrs = hrs[(hrs >= 0) & (hrs < 4367)]; nfr[i] = len(hrs)
    t = hrs - (s + 2.5); w = np.cos(0.5 * np.pi * t / (HALF + 1)) ** 2
    for j, v in enumerate(VARS):
        with ThreadPoolExecutor(8) as ex:
            fr = np.stack(list(ex.map(lambda h: read(v, int(h))[y:y + NY, x:x + NX], hrs)))
        ref61[j, i] = fit(np.nan_to_num(fr - np.nanmean(fr, 0)), t, long=True, w=w)
    print("window", i, "start hour", s, "reference frames", nfr[i], flush=True)
np.savez(f"{OUT}/uv_amplitudes.npz", ref61=ref61, real6=real6, gen6=gen6, nfr=nfr, starts=starts,
         lat=g["lat"][0], lon=g["lon"][0], dx_m=float(g["dx_m"]), vars=json.dumps(VARS))
print("wrote", f"{OUT}/uv_amplitudes.npz")
