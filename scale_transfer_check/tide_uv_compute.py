"""Does the video prior keep the internal tide in the ageostrophic velocities when it denoises a
window, on native and on 2x-subsampled tiles?

    python scale_transfer_check/tide_uv_compute.py --prior video --inputs inputs_video.npz \
        --lat lat_video.npy --small <ckpt.pt> --large <ckpt.pt> --cache-dir <dir> --out <dir> --sigmas ...

Same tiles, noise seeds and denoiser call as ``tide_compute.py`` (so the sea-level numbers of
that run pair with these). For the truth, noisy and denoised windows the complex semidiurnal
amplitude (6-frame fit) of ``ssh_nt``, ``uag`` and ``vag`` is computed, and per tile, noise level
and band of PHYSICAL wavelength these sums are stored (prefix ``t_`` truth, ``n_`` noisy, ``d_``
denoised):

* ``v`` power of (uag, vag);  ``e`` power of the error against the truth;  ``x`` cross-spectrum with the truth
* ``cw`` / ``acw`` clockwise / anticlockwise power;  ``ne`` / ``nn`` east / north travel sums
* ``pp`` power of the velocity predicted from the SAME window's sea level by the linear wave
  relations (``internal_tide_check/uv_analyse.py``), ``xp`` its cross-spectrum with the velocity,
  and ``aa, bb, ab, ay, by`` the sums of the two-term fit velocity = a x along + b x across.

For velocity the 6-frame fit also picks up other fast ageostrophic motion (coherence 0.71 with a
61 h fit on real full frames), so "truth" here is the 6-frame amplitude of the real window.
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
from tide_compute import DX, EDGES_KM, W, geometry  # noqa: E402

WS = W / 3600.0; G0 = 9.81; OMEGA = 7.2921e-5


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prior", default="video", choices=["video"])
    ap.add_argument("--inputs", required=True); ap.add_argument("--lat", default=None); ap.add_argument("--out", required=True)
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
    x_all = z["x"]; names = json.loads(str(z["vars"])); std = z["std"]
    n, t, c, h, w = x_all.shape
    ch = [names.index(v) for v in ("ssh_nt", "uag", "vag")]
    sc = torch.tensor([float(std[i]) for i in ch], dtype=torch.float32, device=device).view(1, 1, 3, 1, 1)
    lat = np.load(args.lat or os.path.join(os.path.dirname(args.inputs), "lat_video.npy")); assert lat.shape == (h, w)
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

    def camp(a):                                   # (B, T, 3, N, N) physical units -> complex (B, 3, N, N)
        return torch.complex(torch.einsum("t,btcyx->bcyx", pc, a), torch.einsum("t,btcyx->bcyx", ps, a))

    def spec(cc):                                  # (..., N, N): plane removed, Hann, fft2
        v = cc.reshape(-1, N * N)
        fit = torch.complex((v.real @ PA_t.T) @ A_t.T, (v.imag @ PA_t.T) @ A_t.T)
        return torch.fft.fft2((v - fit).reshape(cc.shape) * han)

    def terms(eta, f, dxm):                        # eta (B, N, N) complex metres -> along, across (B, 2, N, N)
        gr = lambda a, d: torch.gradient(a, dim=d)[0] / dxm
        ex = torch.complex(gr(eta.real, -1), gr(eta.imag, -1)); ey = torch.complex(gr(eta.real, -2), gr(eta.imag, -2))
        den = WS ** 2 - f ** 2
        return (torch.stack([-1j * G0 * WS * ex / den, -1j * G0 * WS * ey / den], 1),
                torch.stack([G0 * (WS ** 2 / f) * ey / den, -G0 * (WS ** 2 / f) * ex / den], 1))

    sig = [float(s) for s in args.sigmas]; nb = len(EDGES_KM) - 1
    ex_si = [sig.index(s) for s in args.example_sigmas if s in sig]
    out = {"sigmas": np.array(sig), "edges_km": np.array(EDGES_KM), "example_sigmas": np.array([sig[i] for i in ex_si]),
           "meta": json.dumps(dict(meta, inputs=args.inputs, seed=args.seed, doy_clamp=args.doy_clamp, std=[float(std[i]) for i in ch]))}
    REAL = ("v", "cw", "acw", "ne", "nn", "pp", "aa", "bb"); CPLX = ("xp", "ab", "ay", "by")
    t0 = time.time()
    for var in args.variants:
        rings, ux, uy = geometry(var, device); dxm = DX[var] * 1e3
        band = lambda p: torch.einsum("...yx,nyx->...n", p, rings).cpu().numpy().astype(np.float64)
        cband = lambda p: band(p.real) + 1j * band(p.imag)

        def stats(cc, f):                          # cc (B, 3, N, N) -> spectrum of the velocity, sums
            fv = spec(cc[:, 1:]); al, ac = terms(cc[:, 0], f, dxm); fa, fb = spec(al), spec(ac); fp = fa + fb
            pv = fv.abs() ** 2
            return fv, {"v": band(pv), "cw": band((fv[:, 0] + 1j * fv[:, 1]).abs() ** 2), "acw": band((fv[:, 0] - 1j * fv[:, 1]).abs() ** 2),
                        "ne": band(pv.sum(1) * ux), "nn": band(pv.sum(1) * uy), "pp": band((fp.abs() ** 2).sum(1)),
                        "xp": cband((fv * fp.conj()).sum(1)), "aa": band((fa.abs() ** 2).sum(1)), "bb": band((fb.abs() ** 2).sum(1)),
                        "ab": cband((fa.conj() * fb).sum(1)), "ay": cband((fa.conj() * fv).sum(1)), "by": cband((fb.conj() * fv).sum(1))}

        tl = tile_list(n, h, w, var, args.limit_boxes); nt = len(tl)
        nex = min(nt, 4 if var == "native" else 1)
        shp = lambda k, lead: lead + ((2, nb) if k == "v" else (nb,))
        acc = {f"t_{k}": np.zeros(shp(k, (nt,)), complex if k in CPLX else float) for k in REAL + CPLX}
        for p in ("d", "n"):
            acc.update({f"{p}_{k}": np.zeros(shp(k, (nt, len(sig))), complex if k in CPLX else float) for k in REAL + CPLX})
            acc[f"{p}_e"] = np.zeros((nt, len(sig), 2, nb)); acc[f"{p}_x"] = np.zeros((nt, len(sig), 2, nb), complex)
        ex_t = np.zeros((nex, 3, N, N), np.complex64); ex_d = np.zeros((nex, len(ex_si), 3, N, N), np.complex64)
        for lo in range(0, nt, args.batch):
            rows = tl[lo:lo + args.batch]; sl = slice(lo, lo + len(rows))
            x0 = torch.from_numpy(np.stack([cut(x_all[f], y, x, var, q) for f, b, q, y, x in rows])).float().to(device)
            ctx = stack_ctx([{"cond": torch.zeros(t, 0, N, N), "labels": torch.from_numpy(z["labels"][f]),
                              "sod": torch.from_numpy(z["sod"][f]), "doy": torch.from_numpy(doy[f]),
                              "lon": torch.from_numpy(np.ascontiguousarray(cut(z["lon"], y, x, var, q)).astype(np.float32))}
                             for f, b, q, y, x in rows], device)
            fc = torch.from_numpy(np.stack([2 * OMEGA * np.sin(np.deg2rad(np.asarray(cut(lat, y, x, var, q), np.float64)))
                                            for f, b, q, y, x in rows]).astype(np.float32)).to(device)
            ct = camp(x0[:, :, ch] * sc); ft, st = stats(ct, fc)
            for k, v_ in st.items():
                acc[f"t_{k}"][sl] = v_
            for j in range(len(rows)):
                if lo + j < nex:
                    ex_t[lo + j] = ct[j].cpu().numpy()
            for si, s in enumerate(sig):
                eps = torch.stack([torch.randn((t, c, N, N), generator=torch.Generator().manual_seed(
                    int(np.random.SeedSequence([args.seed, VARIANTS.index(var), lo + j, int(round(s * 1e4))])
                        .generate_state(1, np.uint64)[0] % (2 ** 63 - 1)))) for j in range(len(rows))]).to(device)
                xn = x0 + s * eps
                dd = d_fn(xn, s, ctx).float()
                cd = camp(dd[:, :, ch] * sc)
                for p, cc in (("d", cd), ("n", camp(xn[:, :, ch] * sc))):
                    fx, sx = stats(cc, fc)
                    for k, v_ in sx.items():
                        acc[f"{p}_{k}"][sl, si] = v_
                    acc[f"{p}_e"][sl, si] = band((fx - ft).abs() ** 2); acc[f"{p}_x"][sl, si] = cband(fx * ft.conj())
                if si in ex_si:
                    for j in range(len(rows)):
                        if lo + j < nex:
                            ex_d[lo + j, ex_si.index(si)] = cd[j].cpu().numpy()
            print(f"[tide-uv] {var}: tiles {min(lo + args.batch, nt)}/{nt}  {time.time() - t0:.0f} s", flush=True)
        out.update({f"{k}_{var}": v for k, v in acc.items()})
        out.update({f"tiles_{var}": tl, f"ex_t_{var}": ex_t, f"ex_d_{var}": ex_d})
        k = 1                                                       # 140-250 km band
        tot = acc["t_v"][:, :, k].sum()
        print(f"[tide-uv] {var}, 140-250 km: skill of denoised velocity per sigma "
              + str(np.round(1 - acc['d_e'][:, :, :, k].sum((0, 2)) / tot, 3).tolist())
              + "; of the noisy input " + str(np.round(1 - acc['n_e'][:, :, :, k].sum((0, 2)) / tot, 3).tolist()), flush=True)
    os.makedirs(args.out, exist_ok=True)
    name = f"tide_uv_video{'_' + args.tag if args.tag else ''}.npz"
    np.savez(os.path.join(args.out, name), **out)
    print(f"wrote {os.path.join(args.out, name)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
