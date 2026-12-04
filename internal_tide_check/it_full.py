"""Full-frame (576x928) version: fine wavenumber resolution, so the mode-1 ring is resolved."""
import sys, json, numpy as np, zarr
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, sys.argv[1]); OUT = sys.argv[1]
W = 2 * np.pi / 12.4206012; HALF = 30; DX = 1.8183302
def design(t, long):
    cols = [np.ones_like(t), t]
    if long: cols += [t * t, np.cos(2 * np.pi * t / 24), np.sin(2 * np.pi * t / 24)]
    return np.stack(cols + [np.cos(W * t), np.sin(W * t)], 1)
def fit(x, t, long=False, w=None):
    G = design(t, long)
    if w is not None: G = G * w[:, None]; x = x * w.reshape(-1, *([1] * (x.ndim - 1)))
    P = np.linalg.pinv(G)
    return np.tensordot(P[-2], x, axes=(0, 0)) + 1j * np.tensordot(P[-1], x, axes=(0, 0))
g = np.load("aws_runs/runs/tide_nt_eval_traindates/s0090000_l0090000/ts_d0.5/samples_video_full.npz", allow_pickle=True)
std = float(g["std"][0]); starts = g["starts"]; pos = g["pos"]; n = len(starts)
t6 = np.arange(6) - 2.5
truth = g["truth_norm"][:, :, 0] * std; NY, NX = truth.shape[-2:]
C6 = fit(np.moveaxis(truth, 1, 0), t6)
G = fit(np.moveaxis(g["gen_norm"][:, :, :, 0] * std, 2, 0), t6)
print("full frame", NY, NX, "windows", n, "members", G.shape[1], "starts", starts.tolist(), "pos", np.unique(pos, axis=0).tolist())
root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]
def read(h):
    for off, m, z in stores:
        if off <= h < off + m: return np.asarray(z["dynamic/ssh_nt"][h - off])
def long_window(i):
    s = int(starts[i]); y, x = map(int, pos[i])
    hrs = np.arange(s + 2 - HALF, s + 3 + HALF); hrs = hrs[(hrs >= 0) & (hrs < 4367)]
    with ThreadPoolExecutor(8) as ex: fr = np.stack(list(ex.map(lambda h: read(int(h))[y:y + NY, x:x + NX], hrs)))
    t = hrs - (s + 2.5); fr = np.nan_to_num(fr - np.nanmean(fr, 0))
    return fit(fr, t, long=True, w=np.cos(0.5 * np.pi * t / (HALF + 1)) ** 2), len(hrs)
C61 = np.zeros((n, NY, NX), complex); nfr = np.zeros(n, int)
for i in range(n): C61[i], nfr[i] = long_window(i)
print("reference frames per window", nfr.tolist())
ok = nfr == 61
ky = np.fft.fftfreq(NY, DX); kx = np.fft.fftfreq(NX, DX); KX, KY = np.meshgrid(kx, ky); KR = np.hypot(KX, KY)
yy, xx = np.mgrid[0:NY, 0:NX]; A = np.stack([np.ones(NY * NX), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
han = np.outer(np.hanning(NY), np.hanning(NX)); hn = (han ** 2).mean()
def F(C):
    sh = C.shape; c = C.reshape(-1, NY * NX); c = c - (c @ PA.T) @ A.T
    return np.fft.fft2(c.reshape(-1, NY, NX) * han).reshape(sh)
def psd2(f): return np.abs(f) ** 2 * DX ** 2 / (NY * NX * hn)
edges = np.concatenate([np.arange(1, 16) / 1000.0, 1 / np.array([62, 55, 48, 40, 32, 25, 18, 12, 8, 5])])
lam = 1 / np.sqrt(edges[:-1] * edges[1:])
rings = [(KR >= a) & (KR < b) for a, b in zip(edges[:-1], edges[1:])]
def radial(P): return np.stack([P[..., m].mean(-1) for m in rings], -1)
def band_rms(P, lo, hi):
    m = (KR >= 1 / hi) & (KR < 1 / lo); return np.sqrt((P[..., m].sum(-1) / (NY * NX * DX * DX)).mean())
def net(f, lo, hi):
    P = np.abs(f) ** 2; m = (KR >= 1 / hi) & (KR < 1 / lo)
    return (P[..., m] * (KX[m] / KR[m])).sum(-1) / P[..., m].sum(-1), (P[..., m] * (KY[m] / KR[m])).sum(-1) / P[..., m].sum(-1)
F61 = F(C61[ok]); F6 = F(C6[ok]); FG = F(G[ok])
P61, P6, PG = psd2(F61), psd2(F6), psd2(FG)
r61, r6, rg = radial(P61.mean(0)), radial(P6.mean(0)), radial(PG.mean((0, 1)))
num = F6 * np.conj(F61)
coh = np.array([np.abs(num[..., m].sum()) / np.sqrt((np.abs(F6[..., m]) ** 2).sum() * (np.abs(F61[..., m]) ** 2).sum()) for m in rings])
print("wavelength km | PSD ref61   real6    gen6  | k*PSD ref61 (variance-preserving) | coh(real6,ref61) | gen6/real6 | gen6/ref61")
for j in range(len(lam)):
    kc = 1 / lam[j]
    print("%8.0f | %.2e %.2e %.2e | %.2e | %.2f | %.2f | %.2f" % (lam[j], r61[j], r6[j], rg[j], r61[j] * kc * kc * 2 * np.pi, coh[j], rg[j] / r6[j], rg[j] / r61[j]))
for lo, hi in ((110, 200), (60, 110), (200, 500), (500, 2000)):
    u61 = net(F61, lo, hi); u6 = net(F6, lo, hi); ug = net(FG, lo, hi)
    f = lambda u: (np.hypot(np.mean(u[0]), np.mean(u[1])), np.degrees(np.arctan2(np.mean(u[1]), np.mean(u[0]))), np.median(np.hypot(*u)))
    print("band %d-%d km: rms amplitude mm ref61 %.2f real6 %.2f gen6 %.2f | net one-way (ensemble magnitude, direction deg, per-sample median): ref61 %.2f %+.0f %.2f | real6 %.2f %+.0f %.2f | gen6 %.2f %+.0f %.2f" % (lo, hi, 1e3 * band_rms(P61, lo, hi), 1e3 * band_rms(P6, lo, hi), 1e3 * band_rms(PG, lo, hi), *f(u61), *f(u6), *f(ug)))
np.savez(f"{OUT}/it_full.npz", lam=lam, r61=r61, r6=r6, rg=rg, coh=coh, kx=np.fft.fftshift(kx), ky=np.fft.fftshift(ky),
         p2_61=np.fft.fftshift(P61.mean(0)).astype(np.float32), p2_6=np.fft.fftshift(P6.mean(0)).astype(np.float32), p2_g=np.fft.fftshift(PG.mean((0, 1))).astype(np.float32),
         C61=C61[ok][:3].astype(np.complex64), C6=C6[ok][:3].astype(np.complex64), G=G[ok][:3].astype(np.complex64), starts=starts[ok], lat=g["lat"][0], lon=g["lon"][0])
