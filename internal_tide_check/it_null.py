import sys, numpy as np
OUT = sys.argv[1]
d = np.load(f"{OUT}/it_amplitudes.npz"); ref = np.load("aws_runs/runs/tide_nt_eval_traindates/real_train/samples_video_256.npz")
lat = ref["lat"][0]; lon = ref["lon"][0]
print("orientation: d(lat)/d(row) %.5f deg/px, d(lon)/d(col) %.5f deg/px" % ((lat[-1, 128] - lat[0, 128]) / 255, (lon[128, -1] - lon[128, 0]) / 255))
DX = float(d["dx"]); N = 256; ok = d["nfr"] == 61
kx = np.fft.fftfreq(N, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY); ang = np.degrees(np.arctan2(KY, KX))
yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
han = np.outer(np.hanning(N), np.hanning(N))
def F(C):
    sh = C.shape; c = C.reshape(-1, N * N); c = c - (c @ PA.T) @ A.T
    return np.fft.fft2(c.reshape(-1, N, N) * han).reshape(sh)
def net(f, lo, hi):
    """net one-way fraction per sample: |sum_k P(k) khat| / sum_k P(k) in the band, and the direction (deg, atan2(ky,kx))."""
    P = np.abs(f) ** 2; m = (KR >= 1 / hi) & (KR < 1 / lo)
    ux = (P[..., m] * (KX[m] / KR[m])).sum(-1) / P[..., m].sum(-1); uy = (P[..., m] * (KY[m] / KR[m])).sum(-1) / P[..., m].sum(-1)
    return np.hypot(ux, uy), np.degrees(np.arctan2(uy, ux)), ux, uy
rng = np.random.default_rng(0)
def shuffled(C):
    """null: pair the cos-part of one sample with the sin-part of another -> no quadrature relation."""
    c = C.reshape(-1, N, N); p = rng.permutation(len(c))
    while (p == np.arange(len(c))).any(): p = rng.permutation(len(c))
    return c.real + 1j * c[p].imag
sets = {"ref61": d["C61"][ok], "real6": d["C6"][ok]}
for k in d.files:
    if k.startswith("G_"): sets[k[2:]] = d[k][ok]
for lo, hi in ((90, 220), (50, 90)):
    print(f"--- band {lo}-{hi} km")
    dirs = {}
    for name, C in sets.items():
        f = F(C); m, a, ux, uy = net(f, lo, hi)
        m0, a0, ux0, uy0 = net(F(shuffled(C)), lo, hi)
        # ensemble-mean direction: vector mean of unit-normalised net flux
        mux, muy = ux.mean(), uy.mean()
        print("  %-14s net one-way fraction per sample: median %.2f (null %.2f) | ensemble-mean vector: magnitude %.2f direction %+.0f deg (null magnitude %.2f)" % (name, np.median(m), np.median(m0), np.hypot(mux, muy), np.degrees(np.arctan2(muy, mux)), np.hypot(ux0.mean(), uy0.mean())))
        dirs[name] = (ux, uy)
    # agreement of direction between real6 and ref61, per window, and gen vs real per window (same place, same date)
    def cosang(a, b): return (a[0] * b[0] + a[1] * b[1]) / (np.hypot(*a) * np.hypot(*b))
    print("  per-window direction agreement (mean cosine): real6 vs ref61 %.2f" % cosang(dirs["real6"], dirs["ref61"]).mean())
    for name in sets:
        if name in ("ref61", "real6"): continue
        g = dirs[name]
        c = cosang((g[0], g[1]), (dirs["ref61"][0][:, None], dirs["ref61"][1][:, None]))
        cm = cosang((g[0][:, 0], g[1][:, 0]), (g[0][:, 1], g[1][:, 1]))
        perm = rng.permutation(len(c))
        cs = cosang((g[0][perm], g[1][perm]), (dirs["ref61"][0][:, None], dirs["ref61"][1][:, None]))
        print("  %-14s vs ref61 at the same place/date %.2f; vs ref61 of another window %.2f; between its two members %.2f" % (name, c.mean(), cs.mean(), cm.mean()))
