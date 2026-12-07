"""Near-inertial velocity of the real windows of the video checks, from a 97 h fit on the stores.

    python scale_transfer_check/niw_truth.py <inputs_video.npz> <lat_video.npy> <out.npz>

For each window (6 hourly full frames starting at ``hours``), per pixel, ``w = uag + i vag`` over
the 98 hours centred on the window, Hann weights, least squares on

    w(t) = c0 + c1 t + c2 t^2 + A_cw e^{-i f t} + A_acw e^{+i f t} + B_cw e^{-i w2 t} + B_acw e^{+i w2 t}

(as the reference of ``internal_tide_check/niw_sda_compute.py``; f the local inertial frequency of
the row, w2 = M2). The near-inertial velocity of the window is the f-terms evaluated at its 6
hours. Writes ``w_ni`` complex64 (n, 6, H, W) in m/s, the fitted amplitudes ``a_cw`` / ``a_acw``,
and per window the share of the time-varying (window mean removed) real velocity it accounts for.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr

SRC, LAT, DST = sys.argv[1:4]
W2 = 2 * np.pi / 12.4206012; OMEGA = 7.2921e-5; HALF = 49
root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]
NH = max(o + m for o, m, _ in stores)


def read(v, h):
    for off, m, z in stores:
        if off <= h < off + m:
            return np.asarray(z[f"dynamic/{v}"][h - off])
    raise KeyError(h)


def design(tt, f):
    return np.stack([np.ones_like(tt), tt, tt * tt, np.exp(-1j * f * tt), np.exp(1j * f * tt),
                     np.exp(-1j * W2 * tt), np.exp(1j * W2 * tt)], 1).astype(complex)


z = np.load(SRC, allow_pickle=True)
names = json.loads(str(z["vars"])); iu, iv = names.index("uag"), names.index("vag"); std = z["std"]
n, T, _, H, Wd = z["x"].shape
lat = np.load(LAT).astype(np.float64); assert lat.shape == (H, Wd)
f_row = 2 * OMEGA * np.sin(np.deg2rad(lat.mean(1))) * 3600.0                     # rad per hour, per row
print(f"{n} windows, inertial period {2 * np.pi / f_row.max():.1f}-{2 * np.pi / f_row.min():.1f} h")
w_ni = np.zeros((n, T, H, Wd), np.complex64); a_cw = np.zeros((n, H, Wd), np.complex64); a_acw = np.zeros_like(a_cw)
share = np.zeros(n); cwshare = np.zeros(n)
for i, s0 in enumerate(z["hours"].astype(int)):
    c = s0 + (T - 1) / 2
    hrs = np.arange(int(np.floor(c)) - HALF + 1, int(np.floor(c)) + HALF + 1); hrs = hrs[(hrs >= 0) & (hrs < NH)]
    with ThreadPoolExecutor(8) as ex:
        u = np.stack(list(ex.map(lambda h: read("uag", int(h))[:H, :Wd], hrs)))
        v = np.stack(list(ex.map(lambda h: read("vag", int(h))[:H, :Wd], hrs)))
    wl = np.nan_to_num(u + 1j * v); tc = hrs - c; hw = np.cos(0.5 * np.pi * tc / (HALF + 1)) ** 2
    tw = np.arange(T) - (T - 1) / 2
    for y in range(H):
        P = np.linalg.pinv(design(tc, f_row[y]) * hw[:, None])                    # (7, nt)
        coef = P @ (wl[:, y] * hw[:, None])                                        # (7, W)
        a_cw[i, y], a_acw[i, y] = coef[3], coef[4]
        w_ni[i, :, y] = np.exp(-1j * f_row[y] * tw)[:, None] * coef[3] + np.exp(1j * f_row[y] * tw)[:, None] * coef[4]
    # check: store window equals the packed truth (time mean removed; the climatology is slow)
    k = np.isin(hrs, s0 + np.arange(T)); a = wl[k] - wl[k].mean(0)
    b = z["x"][i, :, iu] * std[iu] + 1j * z["x"][i, :, iv] * std[iv]; b = b - b.mean(0)
    ok = z["mask"]
    wt = a[:, ok]; wn = w_ni[i][:, ok] - w_ni[i][:, ok].mean(0)
    share[i] = 1 - (np.abs(wt - wn) ** 2).sum() / (np.abs(wt) ** 2).sum()
    cwshare[i] = (np.abs(a_cw[i][ok]) ** 2).sum() / ((np.abs(a_cw[i][ok]) ** 2).sum() + (np.abs(a_acw[i][ok]) ** 2).sum())
    print(f"window {i} hour {s0} ({len(hrs)} h): store vs packed max |diff| {np.abs(a - b)[:, ok].max():.1e} m/s; "
          f"near-inertial rms {np.sqrt((np.abs(w_ni[i][:, ok]) ** 2).mean()) * 100:.1f} cm/s, clockwise share {cwshare[i]:.2f}, "
          f"explains {share[i]:.2f} of the time-varying velocity", flush=True)
np.savez(DST, w_ni=w_ni, a_cw=a_cw, a_acw=a_acw, hours=z["hours"], share=share, cwshare=cwshare,
         meta=json.dumps({"inputs": SRC, "half": HALF, "model": "mean+trend+t2+cw/acw f+cw/acw M2, Hann"}))
print("wrote", DST)
