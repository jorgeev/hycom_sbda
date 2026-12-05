"""Does the video prior keep the semidiurnal internal tide when it denoises a window?

    python scale_transfer_check/tide_compute.py --prior video --inputs inputs_video.npz \
        --small <ckpt.pt> --large <ckpt.pt> --cache-dir <dir> --out <dir> --sigmas 0.05 0.2 ...

Same tiles, noise seeds and denoiser call as ``denoise_compute.py``. For the truth window, the
noisy window and the denoised window, sea level (``ssh_nt``, metres) is fitted per pixel with
mean + trend + M2 cos/sin over the 6 hourly frames; the two coefficients form the complex
amplitude ``C`` (sea level ~ Re(C e^{-iwt})), as in ``internal_tide_check``. The 2-D spectra of
``C`` are summed in bands of PHYSICAL wavelength (the pixel is 1.8 km on native tiles and 3.6 km
on subsampled ones), per tile and sigma:

* ``pt``, ``pd``, ``pn``: power of truth, denoised, noisy;  ``ed``, ``en``: power of the error
* ``xd``: cross-spectrum denoised x conj(truth);  ``net_*``: east / north travel sums.

The 6-frame fit is a semidiurnal estimate only above ~120 km wavelength.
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

W = 2 * np.pi / 12.4206012
DX = {"native": 1.8183302, "mean2": 2 * 1.8183302, "skip2": 2 * 1.8183302}
EDGES_KM = [500, 250, 140, 100, 70, 50, 35, 25]          # band k: EDGES_KM[k+1] <= wavelength < EDGES_KM[k]


def geometry(var, device):
    k = np.fft.fftfreq(N, DX[var]); kx, ky = np.meshgrid(k, k); kr = np.hypot(kx, ky)
    rings = np.stack([(kr > 1 / hi) & (kr <= 1 / lo) for hi, lo in zip(EDGES_KM[:-1], EDGES_KM[1:])])
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = np.nan_to_num(kx / kr), np.nan_to_num(ky / kr)
    f = lambda a: torch.from_numpy(a.astype(np.float32)).to(device)
    return f(rings), f(ux), f(uy)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prior", default="video", choices=["video"])
    ap.add_argument("--inputs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--small", required=True); ap.add_argument("--large", required=True); ap.add_argument("--cache-dir")
    ap.add_argument("--sigmas", type=float, nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit-boxes", type=int, default=None)
    ap.add_argument("--example-sigmas", type=float, nargs="+", default=[0.2, 1.0])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--doy-clamp", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="clip the year fraction given to the network (dates outside the trained range)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.__version__, flush=True)
    from diffusion.video_prior import stack_ctx
    z = np.load(args.inputs, allow_pickle=True)
    x_all = z["x"]; names = json.loads(str(z["vars"])); std0 = float(z["std"][0])
    n, t, c, h, w = x_all.shape
    assert names[0] == "ssh_nt"
    d_fn, meta = load_video(args.small, args.large, args.cache_dir, device)
    doy = z["doy"].astype(np.float32)
    if args.doy_clamp:
        print(f"year fraction {doy.min():.3f}..{doy.max():.3f} clipped to {args.doy_clamp}", flush=True)
        doy = np.clip(doy, *args.doy_clamp).astype(np.float32)
    tt = np.arange(t) - (t - 1) / 2
    P = np.linalg.pinv(np.stack([np.ones(t), tt, np.cos(W * tt), np.sin(W * tt)], 1))
    pc, ps = (torch.from_numpy(P[i].astype(np.float32)).to(device) for i in (2, 3))
    yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1)
    A_t = torch.from_numpy(A.astype(np.float32)).to(device); PA_t = torch.from_numpy(np.linalg.pinv(A).astype(np.float32)).to(device)
    han = torch.from_numpy(np.outer(np.hanning(N), np.hanning(N)).astype(np.float32)).to(device)

    def camp(a):                                   # (B, T, N, N) metres -> complex (B, N, N)
        return torch.complex(torch.einsum("t,btyx->byx", pc, a), torch.einsum("t,btyx->byx", ps, a))

    def spec(cc):                                  # plane removed, Hann, fft2
        v = cc.reshape(cc.shape[0], -1)
        fit = torch.complex((v.real @ PA_t.T) @ A_t.T, (v.imag @ PA_t.T) @ A_t.T)
        return torch.fft.fft2((v - fit).reshape(cc.shape) * han)

    sig = [float(s) for s in args.sigmas]; nb = len(EDGES_KM) - 1
    ex_si = [sig.index(s) for s in args.example_sigmas if s in sig]
    out = {"sigmas": np.array(sig), "edges_km": np.array(EDGES_KM), "example_sigmas": np.array([sig[i] for i in ex_si]),
           "meta": json.dumps(dict(meta, inputs=args.inputs, seed=args.seed, doy_clamp=args.doy_clamp, std_ssh_nt=std0))}
    t0 = time.time()
    for var in args.variants:
        rings, ux, uy = geometry(var, device)
        band = lambda p: torch.einsum("byx,nyx->bn", p, rings).cpu().numpy()
        tl = tile_list(n, h, w, var, args.limit_boxes); nt = len(tl)
        nex = min(nt, 4 if var == "native" else 1)
        acc = {k: np.zeros((nt, len(sig), nb)) for k in ("pd", "pn", "ed", "en", "xd_re", "xd_im", "net_d_e", "net_d_n")}
        pt = np.zeros((nt, nb)); net_t = np.zeros((nt, 2, nb))
        ex_t = np.zeros((nex, N, N), np.complex64); ex_d = np.zeros((nex, len(ex_si), N, N), np.complex64)
        for lo in range(0, nt, args.batch):
            rows = tl[lo:lo + args.batch]; sl = slice(lo, lo + len(rows))
            x0 = torch.from_numpy(np.stack([cut(x_all[f], y, x, var, q) for f, b, q, y, x in rows])).float().to(device)
            ctx = stack_ctx([{"cond": torch.zeros(t, 0, N, N), "labels": torch.from_numpy(z["labels"][f]),
                              "sod": torch.from_numpy(z["sod"][f]), "doy": torch.from_numpy(doy[f]),
                              "lon": torch.from_numpy(np.ascontiguousarray(cut(z["lon"], y, x, var, q)).astype(np.float32))}
                             for f, b, q, y, x in rows], device)
            ct = camp(x0[:, :, 0] * std0); ft = spec(ct); p_t = ft.abs() ** 2
            pt[sl] = band(p_t); net_t[sl, 0] = band(p_t * ux); net_t[sl, 1] = band(p_t * uy)
            for j in range(len(rows)):
                if lo + j < nex:
                    ex_t[lo + j] = ct[j].cpu().numpy()
            for si, s in enumerate(sig):
                eps = torch.stack([torch.randn((t, c, N, N), generator=torch.Generator().manual_seed(
                    int(np.random.SeedSequence([args.seed, VARIANTS.index(var), lo + j, int(round(s * 1e4))])
                        .generate_state(1, np.uint64)[0] % (2 ** 63 - 1)))) for j in range(len(rows))]).to(device)
                xn = x0 + s * eps
                dd = d_fn(xn, s, ctx).float()
                cd = camp(dd[:, :, 0] * std0); fd = spec(cd); fn = spec(camp(xn[:, :, 0] * std0))
                p_d = fd.abs() ** 2; xc = fd * ft.conj()
                acc["pd"][sl, si] = band(p_d); acc["pn"][sl, si] = band(fn.abs() ** 2)
                acc["ed"][sl, si] = band((fd - ft).abs() ** 2); acc["en"][sl, si] = band((fn - ft).abs() ** 2)
                acc["xd_re"][sl, si] = band(xc.real); acc["xd_im"][sl, si] = band(xc.imag)
                acc["net_d_e"][sl, si] = band(p_d * ux); acc["net_d_n"][sl, si] = band(p_d * uy)
                if si in ex_si:
                    for j in range(len(rows)):
                        if lo + j < nex:
                            ex_d[lo + j, ex_si.index(si)] = cd[j].cpu().numpy()
            print(f"[tide] {var}: tiles {min(lo + args.batch, nt)}/{nt}  {time.time() - t0:.0f} s", flush=True)
        out.update({f"{k}_{var}": v for k, v in acc.items()})
        out.update({f"pt_{var}": pt, f"net_t_{var}": net_t, f"tiles_{var}": tl, f"ex_t_{var}": ex_t, f"ex_d_{var}": ex_d})
        k = 1                                                       # 140-250 km band
        print(f"[tide] {var}, 140-250 km: skill of denoised per sigma "
              + str(np.round(1 - acc['ed'][:, :, k].sum(0) / pt[:, k].sum(), 3).tolist())
              + "; of the noisy input " + str(np.round(1 - acc['en'][:, :, k].sum(0) / pt[:, k].sum(), 3).tolist()), flush=True)
    os.makedirs(args.out, exist_ok=True)
    name = f"tide_video{'_' + args.tag if args.tag else ''}.npz"
    np.savez(os.path.join(args.out, name), **out)
    print(f"wrote {os.path.join(args.out, name)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
