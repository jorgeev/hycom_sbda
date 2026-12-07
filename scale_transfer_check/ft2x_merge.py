"""Put a 2x fine-tuned pair's results beside the native prior's, so the existing analyses read them.

    python scale_transfer_check/ft2x_merge.py <native dir> <ft dir> <tag> <out dir>

``<native dir>`` holds the native prior's ``denoise_video.npz``, ``tide_video.npz``, ``tide_uv_video.npz``
and ``inputs/``; ``<ft dir>`` the fine-tuned pair's ``*_<tag>.npz`` (run on the ``mean2`` tiles only, with
the same tiles, noise seeds and sigmas). Each output file is the native file with every ``*_mean2`` array
replaced by the fine-tuned one, so in ``denoise_analyse.py`` / ``tide_analyse.py`` / ``tide_uv_analyse.py``
"native" is the native prior on native tiles (the target) and "mean2" the fine-tuned pair on 2x tiles;
"skip2" stays the native prior and is not meaningful here. Also prints the paired comparison of the two
priors on the same noisy 2x tiles: error ratio and power kept by wavelength.
"""
import json
import os
import sys

import numpy as np

NAT, FT, TAG, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
if not os.path.exists(os.path.join(OUT, "inputs")):
    os.symlink(os.path.abspath(os.path.join(NAT, "inputs")), os.path.join(OUT, "inputs"))
for base in ("denoise_video", "tide_video", "tide_uv_video"):
    fn = os.path.join(FT, f"{base}_{TAG}.npz")
    if not os.path.exists(fn):
        print("missing", fn); continue
    n = np.load(os.path.join(NAT, f"{base}.npz"), allow_pickle=True); f = np.load(fn, allow_pickle=True)
    assert np.array_equal(n["sigmas"], f["sigmas"]) and np.array_equal(n["tiles_mean2"], f["tiles_mean2"]), base
    out = {k: n[k] for k in n.files}
    keys = [k for k in f.files if k.endswith("_mean2")]
    out.update({k: f[k] for k in keys})
    meta = json.loads(str(n["meta"])); meta["mean2_from"] = json.loads(str(f["meta"]))
    out["meta"] = json.dumps(meta)
    np.savez(os.path.join(OUT, f"{base}.npz"), **out)
    print(f"{base}: {len(keys)} mean2 arrays from {fn}")
    if base == "denoise_video":
        sig = n["sigmas"]; names = json.loads(str(n["vars"])); sel = (sig >= 0.05) & (sig <= 5)
        r = f["mse_mean2"].mean(0) / n["mse_mean2"].mean(0)                       # (nsig, C)
        print("\npaired, same noisy 2x tiles: error of the fine-tuned pair / error of the native pair")
        print("  sigma   " + " ".join(f"{c:>7s}" for c in names))
        for i, s in enumerate(sig):
            print(f"  {s:6g}  " + " ".join(f"{v:7.3f}" for v in r[i]))
        print("  geometric mean over sigma 0.05-5: " + "; ".join(f"{c} {np.exp(np.log(r[sel, k]).mean()):.3f}" for k, c in enumerate(names)))
        bp = n["band_px"]
        for s0 in (0.2, 0.5, 1.0):
            i = int(np.argmin(np.abs(sig - s0)))
            kn = n["band_den_mean2"][:, i].sum(0) / n["band_truth_mean2"].sum(0)    # (C, band)
            kf = f["band_den_mean2"][:, i].sum(0) / f["band_truth_mean2"].sum(0)
            ke = n["band_den_native"][:, i].sum(0) / n["band_truth_native"].sum(0)
            print(f"\n  power of the denoised field / truth at sigma {sig[i]:g}, by pixel wavelength {bp.tolist()} px "
                  "(on 2x tiles 1 px = 3.64 km): native pair on native tiles | native pair on 2x | fine-tuned on 2x")
            for k, c in enumerate(names):
                print(f"    {c:7s} " + " ".join(f"{a:5.2f}" for a in ke[k]) + " | " + " ".join(f"{a:5.2f}" for a in kn[k])
                      + " | " + " ".join(f"{a:5.2f}" for a in kf[k]))
