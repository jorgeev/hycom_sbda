"""Field errors of the chained run on the 2x grid against the native chained run.

    python scale_transfer_check/chain2x_summary.py <out dir> [<native run>] [<2x run>]

Three sets of fields, all compared with the real sequence on the SAME grid (3.64 km pixels):

* ``native``    the native run (1.82 km, 466 km patch), block-averaged 2x AFTER sampling;
* ``2x patch``  the run on the 2x grid, cut to the same 466 km patch (same water as native);
* ``2x tile``   the run on the 2x grid, whole 931 km tile.

Per channel, in units of the prior std: error of the ensemble mean, the same with each frame's
area mean removed, member spread, hourly change over the real one, and the pattern correlation
between the first and the last frame. Then the share of the real variance that the ensemble
mean recovers, by wavelength band: ``1 - |mean - real|^2 / |real|^2`` (fields with the time
mean of the sequence kept, a plane removed per frame, Hann window). Control = no observations.
Writes ``chain2x_summary.json`` and prints the tables.
"""
import json
import sys

import numpy as np

OUT = sys.argv[1]
NAT = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_chain"
CO = sys.argv[3] if len(sys.argv) > 3 else "tide_nt_sda_chain_2x"
PAIR = "s0090000_l0090000"
DX = 2 * 1.8183302
CH = [0, 1, 2, 3, 4]; NAMES = ["ssh_nt", "sst", "sss", "uag", "vag"]
BANDS = [(250, 1e9), (120, 250), (60, 120), (30, 60), (15, 30), (7.3, 15)]
m2 = lambda a: a.reshape(*a.shape[:-2], a.shape[-2] // 2, 2, a.shape[-1] // 2, 2).mean((-3, -1))


def grid(n):
    kx = np.fft.fftfreq(n, DX); KX, KY = np.meshgrid(kx, kx); KR = np.hypot(KX, KY)
    yy, xx = np.mgrid[0:n, 0:n]; A = np.stack([np.ones(n * n), xx.ravel(), yy.ravel()], 1)
    return KR, A, np.linalg.pinv(A), np.outer(np.hanning(n), np.hanning(n))


def spec(x, g):
    """|FFT|^2 of ``x (..., n, n)`` after removing a plane and applying a Hann window."""
    KR, A, PA, han = g
    n = x.shape[-1]; c = x.reshape(-1, n * n).astype(np.float64); c = c - (c @ PA.T) @ A.T
    return (np.abs(np.fft.fft2(c.reshape(-1, n, n) * han)) ** 2).reshape(x.shape)


def metrics(truth, gen, ocean):
    """truth (n, L, C, h, w), gen (n, K, L, C, h, w), ocean (n, h, w) -> dict of per-channel lists."""
    h = truth.shape[-1]; g = grid(h)
    oc = ocean[:, None, None].astype(np.float32)                              # (n, 1, 1, h, w)
    truth = truth * oc; gen = gen * oc[:, None]
    npx = ocean.sum((-1, -2)).astype(np.float64)                              # ocean pixels per sequence
    tot = npx.sum() * truth.shape[1]                                          # ... x frames

    def dm(a):                                                                # each frame's area mean removed
        w = oc if a.ndim == 5 else oc[:, None]
        return a - a.sum((-1, -2), keepdims=True) / npx.reshape((-1,) + (1,) * (a.ndim - 1)) * w

    mean = gen.mean(1); err = mean - truth
    rmse = np.sqrt((err ** 2).sum((0, 1, 3, 4)) / tot)
    rmse_dm = np.sqrt((dm(err) ** 2).sum((0, 1, 3, 4)) / tot)
    spread = np.sqrt(gen.var(1, ddof=1).sum((0, 1, 3, 4)) / tot)
    inc_g = np.sqrt((np.diff(gen, axis=2) ** 2).mean((0, 1, 2, 4, 5))); inc_t = np.sqrt((np.diff(truth, axis=1) ** 2).mean((0, 1, 3, 4)))

    def c23(a):                                                               # (..., L, C, h, w)
        a = dm(a); x, y = a[..., 0, :, :, :], a[..., -1, :, :, :]
        return (x * y).sum((-1, -2)) / np.sqrt((x ** 2).sum((-1, -2)) * (y ** 2).sum((-1, -2)))
    out = {"rmse": rmse, "rmse_dm": rmse_dm, "spread": spread, "ssr": spread / rmse, "hourly": inc_g / inc_t,
           "c23_truth": c23(truth).mean(0), "c23": c23(gen).mean((0, 1))}
    KR = g[0]; rec = []
    pe = spec(err, g).sum((0, 1)); pt = spec(truth, g).sum((0, 1)); pm = spec(mean, g).sum((0, 1))     # (C, h, w)
    pg = sum(spec(gen[i], g).sum((0, 1)) for i in range(gen.shape[0])) / gen.shape[1]                 # members, mean over K
    for lo, hi in BANDS:
        b = (KR >= 1 / hi) & (KR < 1 / lo)
        rec.append([1 - pe[:, b].sum(-1) / pt[:, b].sum(-1), pm[:, b].sum(-1) / pt[:, b].sum(-1), pg[:, b].sum(-1) / pt[:, b].sum(-1)])
    out["recovered"] = np.array(rec)[:, 0]; out["power_ratio"] = np.array(rec)[:, 1]                  # (band, C)
    out["member_power"] = np.array(rec)[:, 2]
    return {k: np.asarray(v).tolist() for k, v in out.items()}


res = {}
for split in ("train", "val"):
    sets = {}
    for arm, rel in (("control", "hat_s3/samples_sda_video_256_free.npz"), ("guided", "hat_s3/all/samples_sda_video_256.npz")):
        zn = np.load(f"aws_runs/runs/{NAT}/{PAIR}/{split}/{rel}", allow_pickle=True)
        zc = np.load(f"aws_runs/runs/{CO}/{PAIR}/{split}/{rel}", allow_pickle=True)
        assert np.array_equal(zn["starts"], zc["starts"])
        mc = json.loads(str(zc["meta"]))["sda"]; cm = mc["case_meta"]; h = cm["native_size_in_tile"]
        seqs = list(mc.get("sequences", range(len(cm["native_in_tile"]))))
        sub = json.loads(str(zc["meta"])).get("subset")             # a chain2x_subset.py copy keeps some entries
        if sub:
            seqs = [seqs[i] for i in sub["sequences"]]
        inner = [cm["native_in_tile"][i] for i in seqs]
        tc = zc["truth_norm"][:, :, CH]; gc = zc["gen_norm"][:, :, :, CH]; oc = zc["mask"] > 0.5
        crop = lambda a: np.stack([a[i][..., y:y + h, x:x + h] for i, (y, x) in enumerate(inner)])
        ocp = crop(oc)
        tn = m2(zn["truth_norm"][:, :, CH]); gn = m2(zn["gen_norm"][:, :, :, CH])
        chk = float(np.abs((tn - crop(tc)) * ocp[:, None, None]).max())
        sets[arm] = {"native": metrics(tn, gn, ocp), "2x patch": metrics(crop(tc), crop(gc), ocp), "2x tile": metrics(tc, gc, oc)}
        print(f"[{split}] {arm}: real fields of the two runs on the common patch differ by at most {chk:.1e}", flush=True)
        del zn, zc, tc, gc, tn, gn
    res[split] = sets
    for arm in ("control", "guided"):
        S = sets[arm]
        print(f"\n################ {split} dates, {arm} (prior-std units; native | 2x patch | 2x tile)")
        for key, name in (("rmse", "error of the ensemble mean"), ("rmse_dm", "  same, area mean of each frame removed"), ("spread", "member spread"),
                          ("ssr", "spread / error"), ("hourly", "hourly change / real"), ("c23", "pattern correlation, first and last frame")):
            print(f"   {name:44s}" + "".join(f" | {v}: " + " / ".join(f"{S[k][key][j]:.2f}" for k in S) for j, v in enumerate(NAMES)))
        print(f"   {'  real, first and last frame':44s}" + "".join(f" | {v}: " + " / ".join(f"{S[k]['c23_truth'][j]:.2f}" for k in S) for j, v in enumerate(NAMES)))
        for key, name in (("recovered", "share of real variance recovered by the ensemble mean"), ("power_ratio", "power of the ensemble mean / real"),
                          ("member_power", "power of a member / real")):
            print(f"   --- {name}, by wavelength (native | 2x patch | 2x tile)")
            for bi, (lo, hi) in enumerate(BANDS):
                lab = f"> {lo} km" if hi > 1e8 else f"{lo}-{hi} km"
                print(f"   {lab:44s}" + "".join(f" | {v}: " + " / ".join(f"{S[k][key][bi][j]:.2f}" for k in S) for j, v in enumerate(NAMES)))
json.dump({"bands_km": BANDS, "vars": NAMES, **res}, open(f"{OUT}/chain2x_summary.json", "w"), indent=1)
print("\nwrote", f"{OUT}/chain2x_summary.json")
