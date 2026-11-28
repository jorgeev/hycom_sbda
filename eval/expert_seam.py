"""Where should the two experts hand over? A denoiser-space check, no sampling.

    python -m eval.expert_seam --small <run|.pt> --large <run|.pt> \
        --real-from <dir|samples_video_<size>.npz> --out <dir> [--n 16] [--batch 4]

Real validation windows (from a file written by ``eval.gen_video``, so the
store is not opened) are noised at a ladder of sigmas and handed to BOTH
experts at every sigma, inside and outside their trained ranges:

* ``mse[expert][sigma][channel]``: denoising error against the clean window.
  The sigma where the two curves cross is where the switch belongs; a switch
  placed where one expert is clearly worse costs sample quality for nothing.
* ``disagree``: rms(D_small - D_large) / rms(D_large - x0), how different the
  two answers are at the seam (a jump in the sampling trajectory there).
* out of range: the large expert at sigma 231 / 400 / 1000 (where the current
  samplers query it) against the Gaussian fallback the sigma guard returns.
* the bf16 / fp32 precision gate of ``diffusion.video_prior``.

Writes ``seam.json`` and ``fig_seam.png``. This ranks SIGMAS, not checkpoints:
denoising error is the validation loss by another name, and that did not track
sample quality for the single-frame priors.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from diffusion.video_prior import VideoPrior, precision_gate, seeded, stack_ctx

SEAM = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.6, 2.0]
WIDE = [0.002, 0.01, 5.0, 20.0, 80.0, 200.0]
BEYOND = [231.25, 400.0, 1000.0]
GATE = [200.0, 20.0, 2.0, 0.5, 0.05]


def _ctx(z, idx, device, doy_clamp=None):
    t, h, w = z["truth_norm"].shape[1], *z["truth_norm"].shape[-2:]
    doy = z["doy"] if doy_clamp is None else np.clip(z["doy"], *sorted(doy_clamp))
    return stack_ctx([{"cond": torch.zeros(t, 0, h, w),
                       "labels": torch.from_numpy(z["labels"][i]),
                       "sod": torch.from_numpy(z["sod"][i]),
                       "doy": torch.from_numpy(doy[i].astype(np.float32)),
                       "lon": torch.from_numpy(z["lon"][i])} for i in idx], device)


def crossing(sig, a, b):
    """Sigma where curve ``a`` (small) stops being better than ``b`` (large):
    log-linear interpolation of the first sign change of ``a - b``."""
    d = np.asarray(a) - np.asarray(b)
    for i in range(len(sig) - 1):
        if d[i] <= 0 < d[i + 1]:
            f = -d[i] / (d[i + 1] - d[i])
            return float(np.exp(np.log(sig[i]) + f * (np.log(sig[i + 1]) - np.log(sig[i]))))
    return None


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--small", required=True)
    ap.add_argument("--large", required=True)
    ap.add_argument("--real-from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16, help="windows used")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--doy-clamp", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="clip the year fraction given to the networks (see eval.gen_video)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = args.real_from
    if os.path.isdir(path):
        c = sorted(f for f in os.listdir(path)
                   if f.startswith("samples_video_") and f.endswith(".npz"))
        if len(c) != 1:
            raise SystemExit(f"{path}: expected one samples_video_*.npz, found {c}; "
                             "give the file")
        path = os.path.join(path, c[0])
    z = np.load(path)
    names = json.loads(str(z["vars"]))
    prior = VideoPrior.load(args.small, args.large, device, weights=args.weights,
                            cache_dir=args.cache_dir)
    if list(prior.cfg.target) != names:
        raise SystemExit(f"{path} holds {names}, the experts generate {prior.cfg.target}")
    total = z["truth_norm"].shape[0]
    idx_all = np.linspace(0, total - 1, min(args.n, total)).round().astype(int)
    c = len(names)
    sig_all = sorted(set(SEAM + WIDE))
    acc = {e: {s: np.zeros(c) for s in sig_all} for e in ("small", "large")}
    dis = {s: [0.0, 0.0] for s in sig_all}
    beyond = {s: {"large": np.zeros(c), "guard": np.zeros(c)} for s in BEYOND}
    nb = 0
    gate = None
    for lo in range(0, idx_all.size, args.batch):
        idx = idx_all[lo:lo + args.batch]
        ctx = _ctx(z, idx, device, args.doy_clamp)
        x0 = torch.from_numpy(z["truth_norm"][idx]).to(device)
        m = torch.from_numpy(z["mask"][idx]).to(device)[:, None, None]      # (B,1,1,H,W)
        wsum = m.sum() * x0.shape[1]
        d_s = prior.denoiser(ctx, "small", guard=False)
        d_l = prior.denoiser(ctx, "large", guard=False)
        chan = lambda e: ((e ** 2) * m).sum(dim=(0, 1, 3, 4)).cpu().numpy() / float(wsum)
        for s in sig_all + BEYOND:
            g = [seeded(device, args.seed, int(i), int(round(s * 1e4))) for i in idx]
            noise = torch.stack([torch.randn(x0.shape[1:], device=device, generator=gg)
                                 for gg in g])
            x = x0 + s * noise
            if s in beyond:
                beyond[s]["large"] += chan(d_l(x, s) - x0)
                beyond[s]["guard"] += chan(x / (1.0 + s ** 2) - x0)
                continue
            a, b = d_s(x, s), d_l(x, s)
            acc["small"][s] += chan(a - x0)
            acc["large"][s] += chan(b - x0)
            dis[s][0] += float((((a - b) ** 2) * m).sum())
            dis[s][1] += float((((b - x0) ** 2) * m).sum())
        if gate is None:
            gate = precision_gate(prior, x0, ctx, GATE, generator=seeded(device, args.seed, 9))
        nb += 1
        print(f"  windows {min(lo + args.batch, idx_all.size)}/{idx_all.size}", flush=True)

    res = {"vars": names, "sigmas": sig_all, "n_windows": int(idx_all.size),
           "doy_clamp": args.doy_clamp,
           "real_from": path, "prior": prior.meta(),
           "mse": {e: {str(s): (acc[e][s] / nb).tolist() for s in sig_all} for e in acc},
           "disagree": {str(s): float(np.sqrt(dis[s][0] / max(dis[s][1], 1e-30)))
                        for s in sig_all},
           "beyond": {str(s): {k: (v / nb).tolist() for k, v in beyond[s].items()}
                      for s in BEYOND},
           "precision_gate": gate}
    tot = {e: np.array([np.mean(acc[e][s]) / nb for s in sig_all]) for e in acc}
    res["mse_total"] = {e: tot[e].tolist() for e in tot}
    res["crossing_total"] = crossing(sig_all, tot["small"], tot["large"])
    res["crossing"] = {v: crossing(sig_all, [acc["small"][s][ci] for s in sig_all],
                                   [acc["large"][s][ci] for s in sig_all])
                       for ci, v in enumerate(names)}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "seam.json"), "w") as f:
        json.dump(res, f, indent=1)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    sg = np.array(sig_all)
    ax = axes[0]
    for e, col in (("small", "tab:blue"), ("large", "crimson")):
        lo_, hi_ = (prior.small_lo, prior.small_hi) if e == "small" else (prior.large_lo, prior.large_hi)
        ax.plot(sg, tot[e] / sg ** 2, "o-", color=col, ms=3,
                label=f"{e} expert (trained {lo_:g}-{hi_:g})")
        ax.axvspan(lo_, hi_, color=col, alpha=0.05)
    ax.axvline(prior.sigma_divide, color="k", ls="--", lw=1, label=f"switch {prior.sigma_divide:g}")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sigma")
    ax.set_ylabel("denoising MSE / sigma^2"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("all channels", fontsize=10); ax.grid(alpha=0.25, which="both", lw=0.4)
    ax = axes[1]
    sel = [i for i, s in enumerate(sig_all) if s in SEAM]
    for ci, v in enumerate(names):
        r = np.array([acc["small"][sig_all[i]][ci] / acc["large"][sig_all[i]][ci] for i in sel])
        ax.plot(sg[sel], r, "o-", ms=3, label=v)
    ax.axhline(1, color="k", lw=1); ax.axvline(prior.sigma_divide, color="k", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sigma")
    ax.set_title("MSE small / MSE large  (< 1: small expert better)", fontsize=10)
    ax.legend(fontsize=7, ncol=2, frameon=False); ax.grid(alpha=0.25, which="both", lw=0.4)
    ax = axes[2]
    ax.plot(sg[sel], [res["disagree"][str(sig_all[i])] for i in sel], "o-", color="k", ms=3)
    ax.axvline(prior.sigma_divide, color="k", ls="--", lw=1)
    ax.set_xscale("log"); ax.set_xlabel("sigma"); ax.grid(alpha=0.25, which="both", lw=0.4)
    ax.set_title("rms(D_small - D_large) / rms(D_large - truth)", fontsize=10)
    cr = res["crossing_total"]
    fig.suptitle(f"Expert seam: steps small {prior.step_small} / large {prior.step_large}, "
                 f"{idx_all.size} real windows; errors cross at "
                 f"{'sigma %.2f' % cr if cr else 'no sigma in the ladder'}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(args.out, "fig_seam.png"), dpi=120)
    plt.close(fig)

    print(f"[seam] total error crosses at sigma {cr}; per channel {res['crossing']}")
    for s in BEYOND:
        b = res["beyond"][str(s)]
        print(f"[seam] sigma {s:g}: large expert MSE {np.mean(b['large']):.3f}, "
              f"Gaussian fallback {np.mean(b['guard']):.3f}")
    for r in gate:
        print(f"[seam] bf16 vs fp32 at sigma {r['sigma']:g} ({r['expert']}): cos "
              f"{r['cos_F']:.4f}, norm {r['norm_F']:.3f}, rel err {r['rel_err']:.3f}")
    print(f"[seam] wrote {args.out}/seam.json, fig_seam.png")


if __name__ == "__main__":
    main()
