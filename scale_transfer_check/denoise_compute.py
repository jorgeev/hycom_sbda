"""One denoiser call per tile and noise level: error of a prior on native and 2x-subsampled tiles.

    python scale_transfer_check/denoise_compute.py --prior single --inputs inputs_single.npz \
        --ckpt <ckpt.pt> --out <dir> --sigmas 0.02 0.05 ...
    python scale_transfer_check/denoise_compute.py --prior video --inputs inputs_video.npz \
        --small <ckpt.pt> --large <ckpt.pt> --cache-dir <dir with _clim_cache.npz> --out <dir> --sigmas ...

For every variant (see ``tiles.py``), tile and sigma: ``D = denoiser(x0 + sigma * eps, sigma)``
in fp32 with noise drawn on the CPU from a seed (so two machines get the same noise), then

* ``mse[tile, sigma, channel]``: masked mean of ``(D - x0)^2``
* ``band_truth[tile, channel, band]``, ``band_den`` / ``band_err[tile, sigma, channel, band]``:
  Hann-windowed power of the truth, of ``D`` and of ``D - x0`` in octaves of pixel wavelength.

``--save-d`` keeps ``D`` itself (use with ``--limit-boxes``); ``--check-against`` compares it
with a file written that way on another machine.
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
from tiles import N, VARIANTS, cut, cut_mask, tile_list  # noqa: E402

BAND_EDGES = 1.0 / np.array([181.0, 91.0, 45.0, 23.0, 11.0, 5.7, 2.8])   # cycles per pixel
BAND_PX = [128, 64, 32, 16, 8, 4]


def band_masks(device):
    k = np.fft.fftfreq(N)
    kr = np.hypot(*np.meshgrid(k, k))
    return torch.from_numpy(np.stack([(kr >= a) & (kr < b) for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:])])
                            .astype(np.float32)).to(device)


def band_power(a, han, rings):
    """``a (B, T, C, N, N)`` -> ``(B, C, band)``: windowed power per octave, mean over frames."""
    a = a - a.mean((-2, -1), keepdim=True)
    p = torch.fft.fft2(a * han).abs() ** 2 / (N * N * (han ** 2).mean())
    return torch.einsum("btcyx,nyx->bcn", p, rings) / a.shape[1]


def load_single(ckpt, device):
    from diffusion.sample import config_from_ckpt
    from diffusion.train import build_net
    from sda.vpsde import PriorDenoiser
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = config_from_ckpt(sd["config"])
    net = build_net(cfg, "diffusion").to(device)
    net.load_state_dict(sd["ema"])
    d = PriorDenoiser(net, 0, autocast_dtype=None)
    meta = {"ckpt": ckpt, "step": int(sd.get("step", -1)) + 1, "weights": "ema", "vars": list(cfg.target),
            "sigma_data": float(cfg.sigma_data)}
    return (lambda x, s, ctx: d(x[:, 0], s)[:, None]), meta


def load_video(small, large, cache_dir, device):
    from diffusion.video_prior import VideoPrior
    prior = VideoPrior.load(small, large, device, cache_dir=cache_dir, precision="fp32")
    meta = dict(prior.meta(), small=small, large=large, vars=list(prior.cfg.target),
                sigma_data=float(prior.cfg.sigma_data))
    return (lambda x, s, ctx: prior.denoiser(ctx, "auto", guard=False)(x, float(s))), meta


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prior", required=True, choices=["single", "video"])
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt"); ap.add_argument("--small"); ap.add_argument("--large"); ap.add_argument("--cache-dir")
    ap.add_argument("--sigmas", type=float, nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit-boxes", type=int, default=None)
    ap.add_argument("--save-d", action="store_true")
    ap.add_argument("--check-against", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.__version__,
          torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    if device.type == "cuda":
        print("arch list", torch.cuda.get_arch_list(), flush=True)

    z = np.load(args.inputs, allow_pickle=True)
    x_all = z["x"]; mask = z["mask"]; names = json.loads(str(z["vars"]))
    n, t, c, h, w = x_all.shape
    if args.prior == "single":
        d_fn, meta = load_single(args.ckpt, device)
    else:
        d_fn, meta = load_video(args.small, args.large, args.cache_dir, device)
    if meta["vars"] != names:
        raise SystemExit(f"{args.inputs} holds {names}, the prior generates {meta['vars']}")
    han = torch.from_numpy(np.outer(np.hanning(N), np.hanning(N)).astype(np.float32)).to(device)
    rings = band_masks(device)
    sig = [float(s) for s in args.sigmas]
    out = {"sigmas": np.array(sig), "vars": json.dumps(names), "band_px": np.array(BAND_PX),
           "meta": json.dumps(dict(meta, inputs=args.inputs, seed=args.seed, device=str(device),
                                   torch=torch.__version__, precision="fp32"))}
    ref = np.load(args.check_against) if args.check_against else None
    worst = 0.0
    t0 = time.time()
    for vi, var in enumerate(args.variants):
        tl = tile_list(n, h, w, var, args.limit_boxes)
        nt = len(tl)
        mse = np.zeros((nt, len(sig), c)); bt = np.zeros((nt, c, len(BAND_PX)))
        bd = np.zeros((nt, len(sig), c, len(BAND_PX))); be = np.zeros_like(bd)
        keep = np.zeros((nt, len(sig), t, c, N, N), np.float32) if args.save_d else None
        for lo in range(0, nt, args.batch):
            rows = tl[lo:lo + args.batch]
            x0 = torch.from_numpy(np.stack([cut(x_all[f], y, x, var, q) for f, b, q, y, x in rows])).float().to(device)
            m = torch.from_numpy(np.stack([cut_mask(mask, y, x, var, q) for f, b, q, y, x in rows])).to(device)
            m = m[:, None, None].float()                                    # (B,1,1,N,N)
            ctx = None
            if args.prior == "video":
                from diffusion.video_prior import stack_ctx
                ctx = stack_ctx([{"cond": torch.zeros(t, 0, N, N),
                                  "labels": torch.from_numpy(z["labels"][f]),
                                  "sod": torch.from_numpy(z["sod"][f]),
                                  "doy": torch.from_numpy(z["doy"][f].astype(np.float32)),
                                  "lon": torch.from_numpy(np.ascontiguousarray(cut(z["lon"], y, x, var, q)).astype(np.float32))}
                                 for f, b, q, y, x in rows], device)
            bt[lo:lo + len(rows)] = band_power(x0, han, rings).cpu().numpy()
            for si, s in enumerate(sig):
                eps = torch.stack([torch.randn((t, c, N, N), generator=torch.Generator().manual_seed(
                    int(np.random.SeedSequence([args.seed, VARIANTS.index(var), lo + j, int(round(s * 1e4))])
                        .generate_state(1, np.uint64)[0] % (2 ** 63 - 1))))
                    for j in range(len(rows))]).to(device)
                dd = d_fn(x0 + s * eps, s, ctx).float()
                e = dd - x0
                mse[lo:lo + len(rows), si] = ((e ** 2 * m).sum((1, 3, 4)) / (m.sum((1, 3, 4)) * t)).cpu().numpy()
                bd[lo:lo + len(rows), si] = band_power(dd, han, rings).cpu().numpy()
                be[lo:lo + len(rows), si] = band_power(e, han, rings).cpu().numpy()
                if keep is not None:
                    keep[lo:lo + len(rows), si] = dd.cpu().numpy()
                if ref is not None:
                    r = torch.from_numpy(ref[f"d_{var}"][lo:lo + len(rows), si]).to(device)
                    rel = float(((dd - r) ** 2).mean().sqrt() / (r ** 2).mean().sqrt())
                    worst = max(worst, rel)
                    print(f"  check {var} sigma {s:g}: relative difference from the reference {rel:.2e}", flush=True)
            print(f"[{args.prior}] {var}: tiles {min(lo + args.batch, nt)}/{nt}  {time.time() - t0:.0f} s", flush=True)
        out.update({f"mse_{var}": mse, f"band_truth_{var}": bt, f"band_den_{var}": bd, f"band_err_{var}": be,
                    f"tiles_{var}": tl})
        if keep is not None:
            out[f"d_{var}"] = keep
        print(f"[{args.prior}] {var}: mean MSE per sigma", np.round(mse.mean((0, 2)), 5).tolist(), flush=True)
    os.makedirs(args.out, exist_ok=True)
    name = f"denoise_{args.prior}{'_' + args.tag if args.tag else ''}.npz"
    np.savez(os.path.join(args.out, name), **out)
    print(f"wrote {os.path.join(args.out, name)} in {time.time() - t0:.0f} s", flush=True)
    if ref is not None:
        print(f"worst relative difference from the reference: {worst:.2e}")
        if worst > 1e-3:
            raise SystemExit("the outputs do not match the reference")


if __name__ == "__main__":
    main()
