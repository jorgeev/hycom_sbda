"""Does the video prior keep the near-inertial velocity when it denoises a window, on native and on
2x-subsampled tiles?

    python scale_transfer_check/niw_compute.py --prior video --inputs inputs_video.npz \
        --niw niw_video.npz --small <ckpt.pt> --large <ckpt.pt> --cache-dir <dir> --out <dir> --sigmas ...

Same tiles, noise seeds and denoiser call as ``tide_uv_compute.py``. The near-inertial velocity
``w_ni = uag_ni + i vag_ni`` of each window comes from a 97 h fit on the real stores
(``niw_truth.py``); 6 frames cannot separate a ~21 h rotation from the mean flow, the long fit can.
For ``w = uag + i vag`` of the truth (``t``), noisy input (``n``) and denoised window (``d``), per
tile, noise level and band of physical wavelength (Hann-windowed fft2 of each frame, summed over
the 6 frames), these sums are stored; ``'`` means the window mean is removed (the rotation within
the window, which is what marks a near-inertial wave in 6 hours):

* ``ni``  |w_ni'|^2       ``ni0`` |w_ni|^2        ``t_v`` |w_t'|^2      ``t_x`` Re<w_t', w_ni'>
* ``{n,d}_v``  |w'|^2     ``{n,d}_x``  Re<w', w_ni'>
* ``{n,d}_e``  |w' - w_t'|^2   ``{n,d}_xe`` Re<w' - w_t', w_ni'>   (rotation kept: 1 + sum xe / sum ni)
* ``{n,d}_e0`` |w - w_t|^2     ``{n,d}_xe0`` Re<w - w_t, w_ni>     (instantaneous near-inertial velocity kept)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiles import N, VARIANTS, cut, tile_list  # noqa: E402
from denoise_compute import load_video  # noqa: E402
from tide_compute import DX  # noqa: E402

EDGES_KM = [2000, 500, 250, 140, 70, 25]          # band k: EDGES_KM[k+1] <= wavelength < EDGES_KM[k]


def rings_for(var, device):
    k = np.fft.fftfreq(N, DX[var]); kx, ky = np.meshgrid(k, k); kr = np.hypot(kx, ky)
    r = np.stack([(kr > 1 / hi) & (kr <= 1 / lo) for hi, lo in zip(EDGES_KM[:-1], EDGES_KM[1:])])
    return torch.from_numpy(r.astype(np.float32)).to(device)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prior", default="video", choices=["video"])
    ap.add_argument("--inputs", required=True); ap.add_argument("--niw", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--small", required=True); ap.add_argument("--large", required=True); ap.add_argument("--cache-dir")
    ap.add_argument("--sigmas", type=float, nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit-boxes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.__version__, flush=True)
    from diffusion.video_prior import stack_ctx
    z = np.load(args.inputs, allow_pickle=True)
    x_all = z["x"]; names = json.loads(str(z["vars"])); std = z["std"]
    n, t, c, h, w = x_all.shape
    iu, iv = names.index("uag"), names.index("vag"); su, sv = float(std[iu]), float(std[iv])
    zn = np.load(args.niw or os.path.join(os.path.dirname(args.inputs), "niw_video.npz"), allow_pickle=True)
    w_ni_all = zn["w_ni"]; assert w_ni_all.shape == (n, t, h, w) and np.array_equal(zn["hours"], z["hours"])
    d_fn, meta = load_video(args.small, args.large, args.cache_dir, device)
    han = torch.from_numpy(np.outer(np.hanning(N), np.hanning(N)).astype(np.float32)).to(device)
    vel = lambda a: torch.complex(a[:, :, iu] * su, a[:, :, iv] * sv)          # (B, T, C, N, N) -> (B, T, N, N) m/s
    dm = lambda a: a - a.mean(1, keepdim=True)
    F = lambda a: torch.fft.fft2(a * han)

    sig = [float(s) for s in args.sigmas]; nb = len(EDGES_KM) - 1
    out = {"sigmas": np.array(sig), "edges_km": np.array(EDGES_KM),
           "meta": json.dumps(dict(meta, inputs=args.inputs, seed=args.seed, std_uv=[su, sv]))}
    t0 = time.time()
    for var in args.variants:
        rings = rings_for(var, device)
        band = lambda p: torch.einsum("btyx,nyx->bn", p, rings).cpu().numpy().astype(np.float64)
        tl = tile_list(n, h, w, var, args.limit_boxes); nt = len(tl)
        acc = {k: np.zeros((nt, nb)) for k in ("ni", "ni0", "t_v", "t_x")}
        for p in ("n", "d"):
            acc.update({f"{p}_{k}": np.zeros((nt, len(sig), nb)) for k in ("v", "x", "e", "xe", "e0", "xe0")})
        for lo in range(0, nt, args.batch):
            rows = tl[lo:lo + args.batch]; sl = slice(lo, lo + len(rows))
            x0 = torch.from_numpy(np.stack([cut(x_all[f], y, x, var, q) for f, b, q, y, x in rows])).float().to(device)
            ni = torch.from_numpy(np.stack([cut(w_ni_all[f], y, x, var, q) for f, b, q, y, x in rows])).to(torch.complex64).to(device)
            ctx = stack_ctx([{"cond": torch.zeros(t, 0, N, N), "labels": torch.from_numpy(z["labels"][f]),
                              "sod": torch.from_numpy(z["sod"][f]), "doy": torch.from_numpy(z["doy"][f].astype(np.float32)),
                              "lon": torch.from_numpy(np.ascontiguousarray(cut(z["lon"], y, x, var, q)).astype(np.float32))}
                             for f, b, q, y, x in rows], device)
            wt = vel(x0); Ft, Ft0 = F(dm(wt)), F(wt); Fn, Fn0 = F(dm(ni)), F(ni)
            acc["ni"][sl] = band(Fn.abs() ** 2); acc["ni0"][sl] = band(Fn0.abs() ** 2)
            acc["t_v"][sl] = band(Ft.abs() ** 2); acc["t_x"][sl] = band((Ft * Fn.conj()).real)
            for si, s in enumerate(sig):
                eps = torch.stack([torch.randn((t, c, N, N), generator=torch.Generator().manual_seed(
                    int(np.random.SeedSequence([args.seed, VARIANTS.index(var), lo + j, int(round(s * 1e4))])
                        .generate_state(1, np.uint64)[0] % (2 ** 63 - 1)))) for j in range(len(rows))]).to(device)
                xn = x0 + s * eps
                dd = d_fn(xn, s, ctx).float()
                for p, a in (("n", xn), ("d", dd)):
                    wa = vel(a); Fa, Fa0 = F(dm(wa)), F(wa)
                    acc[f"{p}_v"][sl, si] = band(Fa.abs() ** 2); acc[f"{p}_x"][sl, si] = band((Fa * Fn.conj()).real)
                    acc[f"{p}_e"][sl, si] = band((Fa - Ft).abs() ** 2); acc[f"{p}_xe"][sl, si] = band(((Fa - Ft) * Fn.conj()).real)
                    acc[f"{p}_e0"][sl, si] = band((Fa0 - Ft0).abs() ** 2); acc[f"{p}_xe0"][sl, si] = band(((Fa0 - Ft0) * Fn0.conj()).real)
            print(f"[niw] {var}: tiles {min(lo + args.batch, nt)}/{nt}  {time.time() - t0:.0f} s", flush=True)
        out.update({f"{k}_{var}": v for k, v in acc.items()}); out[f"tiles_{var}"] = tl
        kept = 1 + acc["d_xe"].sum(0) / acc["ni"].sum(0)
        print(f"[niw] {var}: near-inertial rotation kept by the denoiser, per sigma, bands {EDGES_KM}:\n"
              + "\n".join(f"   sigma {s:g}: " + " ".join(f"{v:6.2f}" for v in kept[si]) for si, s in enumerate(sig)), flush=True)
    os.makedirs(args.out, exist_ok=True)
    name = f"niw_video{'_' + args.tag if args.tag else ''}.npz"
    np.savez(os.path.join(args.out, name), **out)
    print(f"wrote {os.path.join(args.out, name)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
