"""Semidiurnal (M2) internal-tide signature in ssh_nt: real 61 h fit (reference),
real 6-frame fit, generated 6-frame fit. Same patches, same dates, same estimator.

eta(t) ~ Re(C exp(-i w t)), t measured from the centre of the 6-frame window, so a
plane wave cos(k.x - w t) has C = exp(i k.x) and the 2-D spectrum of C puts its
energy at +k (the propagation direction)."""
import sys, json, numpy as np, zarr
from concurrent.futures import ThreadPoolExecutor
OUT = sys.argv[1]
RUNS = "aws_runs/runs/tide_nt_eval_traindates"
ARMS = sys.argv[2].split(",")
W_M2 = 2 * np.pi / 12.4206012          # rad / hour
HALF = 30                               # reference window = centre +- 30 h
DX = 1.8183302

def design(t, long):
    cols = [np.ones_like(t), t]
    if long:
        cols += [t * t, np.cos(2 * np.pi * t / 24), np.sin(2 * np.pi * t / 24)]
    cols += [np.cos(W_M2 * t), np.sin(W_M2 * t)]
    return np.stack(cols, 1)

def fit(x, t, long=False, w=None):
    """x (T, ...) -> complex amplitude C (...) of the M2 term."""
    G = design(t, long)
    if w is not None:
        G = G * w[:, None]; x = x * w.reshape(-1, *([1] * (x.ndim - 1)))
    P = np.linalg.pinv(G)               # (p, T)
    a = np.tensordot(P[-2], x, axes=(0, 0)); b = np.tensordot(P[-1], x, axes=(0, 0))
    return a + 1j * b

t6 = np.arange(6) - 2.5
# response of the 6-frame estimator, for the write-up
G6 = design(t6, False); P6 = np.linalg.pinv(G6)
print("6-frame fit: noise gain (white, per unit sd) cos %.2f sin %.2f; cond %.0f" % (np.linalg.norm(P6[-2]), np.linalg.norm(P6[-1]), np.linalg.cond(G6)))
for per in (3, 4, 6, 8, 12.42, 18, 24, 48, 240):
    r = fit(np.exp(-1j * 2 * np.pi * t6 / per).real[:, None], t6)[0], fit(np.exp(-1j * 2 * np.pi * t6 / per).imag[:, None] * -1, t6)[0]
    print("   response to a unit oscillation of period %6.2f h: |C| = %.2f (cos phase) %.2f (sin phase)" % (per, abs(r[0]), abs(r[1])))

ref = np.load(f"{RUNS}/real_train/samples_video_256.npz", allow_pickle=True)
std = float(ref["std"][0]); starts = ref["starts"]; pos = ref["pos"]; n = len(starts)
truth = ref["truth_norm"][:, :, 0] * std           # (n, 6, 256, 256) metres, anomaly
print("windows", n, "starts", starts.min(), starts.max(), "ssh_nt std", std)

# ---- reference: 61 hourly frames around each window, from the stores
root = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man = json.load(open(root + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(root + s["path"], mode="r")) for s in man["stores"].values()]
def read(h):
    for off, m, z in stores:
        if off <= h < off + m: return np.asarray(z["dynamic/ssh_nt"][h - off])
tl = np.arange(-HALF, HALF + 1) + 0.0     # hours from window centre (frames at -30.5+..); see below
def long_window(i):
    s = int(starts[i]); y, x = map(int, pos[i])
    hrs = np.arange(s + 3 - HALF - 1, s + 3 + HALF)          # 61 frames, centred on s+2.5 within 0.5 h
    hrs = hrs[(hrs >= 0) & (hrs < 4367)]
    fr = np.stack([read(int(h))[y:y + 256, x:x + 256] for h in hrs])
    t = hrs - (s + 2.5)
    return i, hrs, t, fr
C61 = np.zeros((n, 256, 256), complex); C6s = np.zeros_like(C61); nfr = np.zeros(n, int)
with ThreadPoolExecutor(16) as ex:
    for i, hrs, t, fr in ex.map(long_window, range(n)):
        fr = np.nan_to_num(fr - np.nanmean(fr, 0))
        w = np.cos(0.5 * np.pi * t / (HALF + 1)) ** 2          # Hann taper in time
        C61[i] = fit(fr, t, long=True, w=w); nfr[i] = len(hrs)
        k = np.flatnonzero(np.isin(hrs, starts[i] + np.arange(6)))
        C6s[i] = fit(fr[k], hrs[k] - (starts[i] + 2.5))
C6 = fit(np.moveaxis(truth, 1, 0), t6)
print("reference frames per window: min %d max %d" % (nfr.min(), nfr.max()))
print("check, 6-frame fit from the stores vs from the saved real windows: max |diff| %.2e m (signal rms %.2e)" % (np.abs(C6 - C6s).max(), np.abs(C6).std()))
out = dict(C61=C61.astype(np.complex64), C6=C6.astype(np.complex64), starts=starts, pos=pos, nfr=nfr, dx=DX)
for arm in ARMS:
    g = np.load(f"{RUNS}/s0090000_l0090000/{arm}/samples_video_256.npz", allow_pickle=True)
    assert np.array_equal(g["starts"], starts) and np.array_equal(g["pos"], pos), arm
    x = g["gen_norm"][:, :, :, 0] * std                       # (n, K, 6, 256, 256)
    out[f"G_{arm}"] = fit(np.moveaxis(x, 2, 0), t6).astype(np.complex64)
    out[f"x0_{arm}"] = x[:4].astype(np.float32)               # a few raw windows for panels
    print("arm", arm, x.shape)
out["truth0"] = truth[:4].astype(np.float32)
np.savez(f"{OUT}/it_amplitudes.npz", **out)
