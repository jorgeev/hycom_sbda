"""Semidiurnal fit on the tide_nt_sda_nocap sequences: first 6 h, first 12 h, all 24 h.
truth / unguided control ("free") / guided ("all"), training and validation dates.
Reference = Hann-weighted 61 h fit from the stores centred on each analysis window."""
import sys, json, numpy as np, zarr
from concurrent.futures import ThreadPoolExecutor
OUT = sys.argv[1]
RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"      # run folder under aws_runs/runs
ROOT = f"aws_runs/runs/{RUN}/s0090000_l0090000"
from grid import DX, N, cut
W = 2 * np.pi / 12.4206012; HALF = 30
LENS = (6, 12, 24)
def design(t, quad=False, diurnal=False):
    cols = [np.ones_like(t), t]
    if quad: cols.append(t * t)
    if diurnal: cols += [np.cos(2 * np.pi * t / 24), np.sin(2 * np.pi * t / 24)]
    return np.stack(cols + [np.cos(W * t), np.sin(W * t)], 1)
def fit(x, t, w=None, **kw):
    G = design(t, **kw)
    if w is not None: G = G * w[:, None]; x = x * w.reshape(-1, *([1] * (x.ndim - 1)))
    P = np.linalg.pinv(G)
    return np.tensordot(P[-2], x, axes=(0, 0)) + 1j * np.tensordot(P[-1], x, axes=(0, 0))
KW = {6: {}, 12: {}, 24: {"quad": True}}
print("estimator response |C| to a unit oscillation (cos phase / sin phase), and white-noise gain")
for T in LENS:
    t = np.arange(T) - (T - 1) / 2; P = np.linalg.pinv(design(t, **KW[T]))
    row = []
    for per in (4, 6.21, 8, 12.42, 18, 24, 48, 240):
        c = abs(fit(np.cos(2 * np.pi * t / per)[:, None], t, **KW[T])[0]); s = abs(fit(np.sin(2 * np.pi * t / per)[:, None], t, **KW[T])[0])
        row.append("%sh %.2f/%.2f" % (per, c, s))
    print("  T=%2d: noise gain cos %.2f sin %.2f | " % (T, np.linalg.norm(P[-2]), np.linalg.norm(P[-1])) + "  ".join(row))
root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]
def read(h):
    for off, m, z in stores:
        if off <= h < off + m: return np.asarray(z["dynamic/ssh_nt"][h - off])
out = {}
for split in ("train", "val"):
    free = np.load(f"{ROOT}/{split}/hat_s3/samples_sda_video_256_free.npz", allow_pickle=True)
    std = float(free["std"][0]); starts = free["starts"]; pos = free["pos"]; n = len(starts)
    truth = free["truth_norm"][:, :, 0] * std                     # (n, 24, N, N)
    gfree = free["gen_norm"][:, :, :, 0] * std                    # (n, K, 24, N, N)
    del free
    gd = np.load(f"{ROOT}/{split}/hat_s3/all/samples_sda_video_256.npz", allow_pickle=True)
    assert np.array_equal(gd["starts"], starts) and np.array_equal(gd["pos"], pos)
    gall = gd["gen_norm"][:, :, :, 0] * std; obs_lab = json.loads(str(gd["term_label"])); del gd
    # long record around each sequence, once
    def long(i):
        s = int(starts[i]); y, x = map(int, pos[i])
        hrs = np.arange(s - 28, s + 24 + 30); hrs = hrs[(hrs >= 0) & (hrs < 4367)]
        with ThreadPoolExecutor(8) as ex: fr = np.stack(list(ex.map(lambda h: cut(read(int(h)), y, x), hrs)))
        return hrs, np.nan_to_num(fr - np.nanmean(fr, 0))
    recs = [long(i) for i in range(n)]
    chk = max(np.abs((recs[i][1][np.isin(recs[i][0], starts[i] + np.arange(24))] - recs[i][1][np.isin(recs[i][0], starts[i] + np.arange(24))].mean(0)) - (truth[i] - truth[i].mean(0))).max() for i in range(n))
    print(f"[{split}] starts {starts.tolist()} | store vs saved truth, max |diff| {chk:.1e} m | SWOT pass hours:", [[int(t.split('@')[1]) for t in lab if t.startswith('ssh_swot')] for lab in obs_lab])
    out[f"{split}_starts"] = starts; out[f"{split}_pos"] = pos
    out[f"{split}_swot"] = np.array([([int(t.split('@')[1]) for t in lab if t.startswith('ssh_swot')] + [-1, -1])[:2] for lab in obs_lab])
    for T in LENS:
        t = np.arange(T) - (T - 1) / 2
        ref = np.zeros((n, N, N), complex); nfr = np.zeros(n, int)
        for i in range(n):
            hrs, fr = recs[i]; tc = hrs - (starts[i] + (T - 1) / 2); k = np.abs(tc) <= HALF + 0.5
            ref[i] = fit(fr[k], tc[k], w=np.cos(0.5 * np.pi * tc[k] / (HALF + 1)) ** 2, quad=True, diurnal=True); nfr[i] = k.sum()
        out[f"{split}_{T}_ref"] = ref.astype(np.complex64); out[f"{split}_{T}_nfr"] = nfr
        out[f"{split}_{T}_truth"] = fit(np.moveaxis(truth[:, :T], 1, 0), t, **KW[T]).astype(np.complex64)
        out[f"{split}_{T}_free"] = fit(np.moveaxis(gfree[:, :, :T], 2, 0), t, **KW[T]).astype(np.complex64)
        out[f"{split}_{T}_all"] = fit(np.moveaxis(gall[:, :, :T], 2, 0), t, **KW[T]).astype(np.complex64)
        print(f"   T={T}: reference frames per sequence {nfr.tolist()}")
np.savez(f"{OUT}/sda_amplitudes.npz", dx_km=DX, **out)
