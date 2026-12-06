"""Near-inertial motion in the ageostrophic velocities of the SBDA sequences (tide_nt_sda_nocap).

    python internal_tide_check/niw_sda_compute.py <out dir>

``w = uag + i vag``. Per pixel, over the 24 hourly frames of a sequence, least squares on

    w(t) = c0 + c1 t + A_cw e^{-i f t} + A_acw e^{+i f t} + B_cw e^{-i w2 t} + B_acw e^{+i w2 t}

with ``f`` the local inertial frequency of the pixel's row and ``w2`` the M2 frequency. A
near-inertial wave in the northern hemisphere is the clockwise term ``A_cw``. Sources: the real
sequence (truth), the unguided control (free) and the guided members (all), training and
validation dates. Reference on real data: the same model plus t^2, Hann-weighted over 97 h
centred on the sequence, read from the stores.

Also stored: the patch-mean ``w`` time series (for hodographs) and, for a scan of trial periods
(same period over the whole patch), the share of the detrended variance explained by the pair
of rotating terms, to see which period the motion prefers.

Writes ``niw_sda_amplitudes.npz``: ``{split}_{src}`` complex (4, n[, K], N, N) in m/s, order
A_cw, A_acw, B_cw, B_acw; ``{split}_ts_{src}``; ``{split}_scan_{src}``; ``{split}_lat``.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr

OUT = sys.argv[1]
RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"      # run folder under aws_runs/runs
ROOT = f"aws_runs/runs/{RUN}/s0090000_l0090000"
from grid import N, cut
W2 = 2 * np.pi / 12.4206012; OMEGA = 7.2921e-5; T = 24; HALF = 48
PERIODS = np.array([13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28, 32, 40, 60])
t = np.arange(T) - (T - 1) / 2


def design(tt, f, quad=False):
    cols = [np.ones_like(tt, dtype=complex), tt.astype(complex)]
    if quad:
        cols.append((tt * tt).astype(complex))
    return np.stack(cols + [np.exp(-1j * f * tt), np.exp(1j * f * tt), np.exp(-1j * W2 * tt), np.exp(1j * W2 * tt)], 1)


print("24 h estimator: response of A_cw to a unit clockwise rotation of the given period (local inertial period 21 h)")
P21 = np.linalg.pinv(design(t, 2 * np.pi / 21))
print("   " + "  ".join(f"{p} h: {abs(P21[2] @ np.exp(-1j * 2 * np.pi * t / p)):.2f}" for p in (12.42, 16, 19, 21, 23, 26, 32, 48, 96, 240))
      + f" | to an anticlockwise 21 h rotation {abs(P21[2] @ np.exp(1j * 2 * np.pi * t / 21)):.2f} | white-noise gain {np.linalg.norm(P21[2]):.2f}")

root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]


def read(v, h):
    for off, m, z in stores:
        if off <= h < off + m:
            return np.asarray(z[f"dynamic/{v}"][h - off])


# scan: orthonormal bases with and without the rotating pair
def qbasis(cols):
    return np.linalg.qr(np.stack(cols, 1))[0]


base = [np.ones(T, complex), t.astype(complex), np.exp(-1j * W2 * t), np.exp(1j * W2 * t)]
Q0 = qbasis(base); QP = [qbasis(base + [np.exp(-1j * 2 * np.pi * t / p), np.exp(1j * 2 * np.pi * t / p)]) for p in PERIODS]


def scan(w):                                                   # w (..., T, N, N) -> explained share (..., nP)
    w = np.moveaxis(w, -3, 0)                                  # (T, ..., N, N)
    tot = (np.abs(w) ** 2).sum((0, -1, -2))
    e0 = (np.abs(np.tensordot(Q0.conj().T, w, axes=(1, 0))) ** 2).sum((0, -1, -2))
    return np.stack([((np.abs(np.tensordot(q.conj().T, w, axes=(1, 0))) ** 2).sum((0, -1, -2)) - e0) / (tot - e0) for q in QP], -1)


out = {"periods": PERIODS}
for split in ("train", "val"):
    free = np.load(f"{ROOT}/{split}/hat_s3/samples_sda_video_256_free.npz", allow_pickle=True)
    names = json.loads(str(free["vars"])); iu, iv = names.index("uag"), names.index("vag")
    std = free["std"]; starts = free["starts"]; pos = free["pos"]; lat = free["lat"].astype(np.float64); n = len(starts)
    tn = free["truth_norm"]; gn = free["gen_norm"]
    W = {"truth": (tn[:, :, iu] * std[iu] + 1j * tn[:, :, iv] * std[iv]).astype(np.complex64),
         "free": (gn[:, :, :, iu] * std[iu] + 1j * gn[:, :, :, iv] * std[iv]).astype(np.complex64)}
    del tn, gn, free
    gd = np.load(f"{ROOT}/{split}/hat_s3/all/samples_sda_video_256.npz", allow_pickle=True)
    assert np.array_equal(gd["starts"], starts) and np.array_equal(gd["pos"], pos)
    gn = gd["gen_norm"]; W["all"] = (gn[:, :, :, iu] * std[iu] + 1j * gn[:, :, :, iv] * std[iv]).astype(np.complex64); del gn, gd
    f_row = 2 * OMEGA * np.sin(np.deg2rad(lat.mean(2))) * 3600.0                                  # (n, N) rad per hour
    print(f"[{split}] starts {starts.tolist()}; inertial period at the patch centre "
          + str(np.round(2 * np.pi / f_row[:, N // 2], 1).tolist()), flush=True)
    P = np.stack([[np.linalg.pinv(design(t, f))[2:] for f in f_row[i]] for i in range(n)])        # (n, N, 4, T)
    out[f"{split}_truth"] = np.einsum("nyct,ntyx->cnyx", P, W["truth"]).astype(np.complex64)
    for s in ("free", "all"):
        out[f"{split}_{s}"] = np.stack([np.einsum("nyct,ntyx->cnyx", P, W[s][:, k]) for k in range(W[s].shape[1])], 2).astype(np.complex64)
    for s in W:
        out[f"{split}_ts_{s}"] = W[s].mean((-1, -2)); out[f"{split}_scan_{s}"] = np.stack([scan(W[s][i]) for i in range(n)])
    # reference: 97 h, Hann weights, from the stores
    ref = np.zeros((4, n, N, N), np.complex64); nfr = np.zeros(n, int)
    for i in range(n):
        s0 = int(starts[i]); y, x = map(int, pos[i])
        hrs = np.arange(s0 + 12 - HALF, s0 + 12 + HALF); hrs = hrs[(hrs >= 0) & (hrs < 4367)]; nfr[i] = len(hrs)
        with ThreadPoolExecutor(8) as ex:
            u = np.stack(list(ex.map(lambda h: cut(read("uag", int(h)), y, x), hrs)))
            v = np.stack(list(ex.map(lambda h: cut(read("vag", int(h)), y, x), hrs)))
        wl = np.nan_to_num(u + 1j * v); tc = hrs - (s0 + 11.5); hw = np.cos(0.5 * np.pi * tc / (HALF + 1)) ** 2
        k = np.isin(hrs, s0 + np.arange(T)); a = wl[k] - wl[k].mean(0); b = W["truth"][i] - W["truth"][i].mean(0)
        Pr = np.stack([np.linalg.pinv(design(tc, f, quad=True) * hw[:, None])[3:] for f in f_row[i]])   # (N, 4, nt)
        ref[:, i] = np.einsum("yct,tyx->cyx", Pr, wl * hw[:, None, None])
        print(f"   sequence {i}: reference frames {nfr[i]}, store vs saved truth (time mean removed) max |diff| {np.abs(a - b).max():.1e}", flush=True)
    out[f"{split}_ref"] = ref; out[f"{split}_nfr"] = nfr; out[f"{split}_lat"] = lat; out[f"{split}_starts"] = starts; out[f"{split}_pos"] = pos
np.savez(f"{OUT}/niw_sda_amplitudes.npz", **out)
print("wrote", f"{OUT}/niw_sda_amplitudes.npz")
