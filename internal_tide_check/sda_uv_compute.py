"""Semidiurnal complex amplitudes of ssh_nt, uag and vag on the SBDA sequences (tide_nt_sda_nocap).

    python internal_tide_check/sda_uv_compute.py <out dir>

Same sequences and fits as ``sda_compute.py`` (24-hour blended sequences, 256x256 patches, 8
sequences x 8 members, training and validation dates; unguided control "free" and guided "all";
fits over the first 6 h, first 12 h and all 24 h), now for the three variables that carry the
internal tide. Reference = Hann-weighted 61 h fit from the stores centred on each analysis window.
Writes ``sda_uv_amplitudes.npz``: ``{split}_{T}_{ref,truth}`` (3, n, N, N) and
``{split}_{T}_{free,all}`` (3, n, K, N, N), variables in the order ssh_nt (m), uag, vag (m/s).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr

OUT = sys.argv[1]
RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"      # run folder under aws_runs/runs
ROOT = f"aws_runs/runs/{RUN}/s0090000_l0090000"
from grid import DX, N, cut
W = 2 * np.pi / 12.4206012; HALF = 30
LENS = (6, 12, 24); KW = {6: {}, 12: {}, 24: {"quad": True}}
VARS = ["ssh_nt", "uag", "vag"]; CH = [0, 3, 4]


def design(t, quad=False, diurnal=False):
    cols = [np.ones_like(t), t]
    if quad:
        cols.append(t * t)
    if diurnal:
        cols += [np.cos(2 * np.pi * t / 24), np.sin(2 * np.pi * t / 24)]
    return np.stack(cols + [np.cos(W * t), np.sin(W * t)], 1)


def fit(x, t, w=None, **kw):
    G = design(t, **kw)
    if w is not None:
        G = G * w[:, None]; x = x * w.reshape(-1, *([1] * (x.ndim - 1)))
    P = np.linalg.pinv(G)
    return (np.tensordot(P[-2], x, axes=(0, 0)) + 1j * np.tensordot(P[-1], x, axes=(0, 0))).astype(np.complex64)


root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]


def read(v, h):
    for off, m, z in stores:
        if off <= h < off + m:
            return np.asarray(z[f"dynamic/{v}"][h - off])


out = {}
for split in ("train", "val"):
    free = np.load(f"{ROOT}/{split}/hat_s3/samples_sda_video_256_free.npz", allow_pickle=True)
    names = json.loads(str(free["vars"])); assert [names[c] for c in CH] == VARS
    std = free["std"]; starts = free["starts"]; pos = free["pos"]; n = len(starts)
    tn = free["truth_norm"]; gn = free["gen_norm"]
    truth = np.stack([tn[:, :, c] * std[c] for c in CH]); gfree = np.stack([gn[:, :, :, c] * std[c] for c in CH])
    out[f"{split}_lat"] = free["lat"]; out[f"{split}_lon"] = free["lon"]; out[f"{split}_mask"] = free["mask"]
    del tn, gn, free
    gd = np.load(f"{ROOT}/{split}/hat_s3/all/samples_sda_video_256.npz", allow_pickle=True)
    assert np.array_equal(gd["starts"], starts) and np.array_equal(gd["pos"], pos)
    gn = gd["gen_norm"]; gall = np.stack([gn[:, :, :, c] * std[c] for c in CH]); del gn
    obs_lab = json.loads(str(gd["term_label"]))
    print(f"[{split}] observation terms:", sorted({t.split('@')[0] for lab in obs_lab for t in lab}), flush=True)
    del gd
    out[f"{split}_starts"] = starts; out[f"{split}_pos"] = pos
    out[f"{split}_swot"] = np.array([([int(t.split('@')[1]) for t in lab if t.startswith('ssh_swot')] + [-1, -1])[:2] for lab in obs_lab])

    def long(i, v):
        s = int(starts[i]); y, x = map(int, pos[i])
        hrs = np.arange(s - 28, s + 24 + 30); hrs = hrs[(hrs >= 0) & (hrs < 4367)]
        with ThreadPoolExecutor(8) as ex:
            fr = np.stack(list(ex.map(lambda h: cut(read(v, int(h)), y, x), hrs)))
        return hrs, np.nan_to_num(fr - np.nanmean(fr, 0))

    recs = [[long(i, v) for i in range(n)] for v in VARS]
    for j, v in enumerate(VARS):
        chk = 0.0
        for i in range(n):
            hrs, fr = recs[j][i]; k = np.isin(hrs, starts[i] + np.arange(24))
            chk = max(chk, np.abs((fr[k] - fr[k].mean(0)) - (truth[j, i] - truth[j, i].mean(0))).max())
        print(f"[{split}] {v}: store vs saved truth (time mean removed), max |diff| {chk:.1e}", flush=True)
    for T in LENS:
        t = np.arange(T) - (T - 1) / 2
        ref = np.zeros((3, n, N, N), np.complex64); nfr = np.zeros(n, int)
        for j in range(3):
            for i in range(n):
                hrs, fr = recs[j][i]; tc = hrs - (starts[i] + (T - 1) / 2); k = np.abs(tc) <= HALF + 0.5
                ref[j, i] = fit(fr[k], tc[k], w=np.cos(0.5 * np.pi * tc[k] / (HALF + 1)) ** 2, quad=True, diurnal=True); nfr[i] = k.sum()
        out[f"{split}_{T}_ref"] = ref; out[f"{split}_{T}_nfr"] = nfr
        out[f"{split}_{T}_truth"] = np.stack([fit(np.moveaxis(truth[j, :, :T], 1, 0), t, **KW[T]) for j in range(3)])
        out[f"{split}_{T}_free"] = np.stack([fit(np.moveaxis(gfree[j, :, :, :T], 2, 0), t, **KW[T]) for j in range(3)])
        out[f"{split}_{T}_all"] = np.stack([fit(np.moveaxis(gall[j, :, :, :T], 2, 0), t, **KW[T]) for j in range(3)])
        print(f"   T={T}: reference frames per sequence {nfr.tolist()}", flush=True)
np.savez(f"{OUT}/sda_uv_amplitudes.npz", vars=json.dumps(VARS), dx_km=DX, **out)
print("wrote", f"{OUT}/sda_uv_amplitudes.npz")
