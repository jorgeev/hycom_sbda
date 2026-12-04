"""Is the ~77 km peak of the real 6-frame estimate the quarter-diurnal (M4) wave? Fit M2 and M4 together over 61 h."""
import sys, json, numpy as np, zarr
from concurrent.futures import ThreadPoolExecutor
OUT = sys.argv[1]; W = 2 * np.pi / 12.4206012; HALF = 30; DX = 1.8183302; NY, NX = 576, 928
root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]
def read(h):
    for off, m, z in stores:
        if off <= h < off + m: return np.asarray(z["dynamic/ssh_nt"][h - off])[:NY, :NX]
starts = [215, 645, 1075, 1505, 1935, 2365, 2795, 3225]
ky = np.fft.fftfreq(NY, DX); kx = np.fft.fftfreq(NX, DX); KX, KY = np.meshgrid(kx, ky); KR = np.hypot(KX, KY)
han = np.outer(np.hanning(NY), np.hanning(NX)); hn = (han ** 2).mean()
edges = np.concatenate([np.arange(1, 22) / 1000.0, 1 / np.array([44, 38, 32, 25, 18, 12])]); lam = 1 / np.sqrt(edges[:-1] * edges[1:])
rings = [(KR >= a) & (KR < b) for a, b in zip(edges[:-1], edges[1:])]
acc = {k: 0 for k in ("M2", "M4", "six")}
t6 = np.arange(6) - 2.5; G6 = np.stack([np.ones(6), t6, np.cos(W * t6), np.sin(W * t6)], 1); P6 = np.linalg.pinv(G6)
for s in starts:
    hrs = np.arange(s + 2 - HALF, s + 3 + HALF); t = hrs - (s + 2.5)
    with ThreadPoolExecutor(8) as ex: fr = np.stack(list(ex.map(lambda h: read(int(h)), hrs)))
    fr = np.nan_to_num(fr - np.nanmean(fr, 0)); w = np.cos(0.5 * np.pi * t / (HALF + 1)) ** 2
    G = np.stack([np.ones_like(t), t, t * t, np.cos(2 * np.pi * t / 24), np.sin(2 * np.pi * t / 24), np.cos(W * t), np.sin(W * t), np.cos(2 * W * t), np.sin(2 * W * t)], 1) * w[:, None]
    P = np.linalg.pinv(G); x = fr * w[:, None, None]
    C = {"M2": np.tensordot(P[5], x, 1) + 1j * np.tensordot(P[6], x, 1), "M4": np.tensordot(P[7], x, 1) + 1j * np.tensordot(P[8], x, 1)}
    k = np.flatnonzero(np.isin(hrs, s + np.arange(6)))
    C["six"] = np.tensordot(P6[2], fr[k], 1) + 1j * np.tensordot(P6[3], fr[k], 1)
    for name, c in C.items():
        acc[name] = acc[name] + np.abs(np.fft.fft2((c - c.mean()) * han)) ** 2 * DX ** 2 / (NY * NX * hn) / len(starts)
print("wavelength km |  PSD M2 (61 h) |  PSD M4 (61 h) | 6-frame estimate")
for j, m in enumerate(rings):
    print("%8.0f | %.2e | %.2e | %.2e" % (lam[j], acc["M2"][m].mean(), acc["M4"][m].mean(), acc["six"][m].mean()))
def rms(P, lo, hi):
    m = (KR >= 1 / hi) & (KR < 1 / lo); return 1e3 * np.sqrt(P[m].sum() / (NY * NX * DX * DX))
print("rms amplitude mm, 60-95 km: M2 %.2f  M4 %.2f  six-frame %.2f   (six-frame response to a 6.21 h wave is 2.5-6x)" % (rms(acc["M2"], 60, 95), rms(acc["M4"], 60, 95), rms(acc["six"], 60, 95)))
print("rms amplitude mm, 110-200 km: M2 %.2f  M4 %.2f  six-frame %.2f" % (rms(acc["M2"], 110, 200), rms(acc["M4"], 110, 200), rms(acc["six"], 110, 200)))
np.savez(f"{OUT}/it_m4.npz", lam=lam, **{f"r_{k}": np.array([v[m].mean() for m in rings]) for k, v in acc.items()})
