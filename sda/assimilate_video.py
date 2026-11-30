"""Observation-guided sampling of sequences with the two-expert video prior.

    python -m sda.assimilate_video --small <run|.pt> --large <run|.pt> \
        --case <dir>/case_video_256.npz --out-dir <arm dir> [--k 8] \
        [--guidance on|off] [--stride 3] [--blend hat] [--gamma-scale 2] \
        [--doy-clamp 0 0.38] [--terms a,b] [--grad-ckpt] [--shard i/n]
    -> <arm dir>/samples_sda_video_256.npz      (guidance off: ..._free.npz)

For every sequence of the case (``sda.case_video``) it draws ``K`` members of
``x (L, C, H, W)``, all frames at once:

* prior over ``L`` frames: :class:`diffusion.video_sequence.SequenceDenoiser`,
  overlapping 6-frame windows of each expert blended at every call
  (``--stride 6`` = windows side by side, sharing nothing but the observations;
  a case with ``L = 6`` = the plain prior);
* likelihood: :class:`sda.guidance.GaussianGuidance` over the terms of
  :mod:`sda.obs_video`, gradient through the networks;
* sampler: two-stage Heun on the experts' own grid (large-sigma expert to the
  switch, small-sigma expert after), the sampler the unguided evaluation
  validated. ``--order 1`` = Euler, ``--sampler vp`` = ``sda.vpsde.vp_sample``.

``--guidance off`` is the control: same sampler, same seeds, no observations.

Guidance strength. ``gamma`` inflates every term's variance by
``gamma sigma^2``. GenDA's 0.1 goes with its 256 small VP steps; on the 64-step
grid with churn a step moves the state up to 34 % of the way to the guided
estimate, and the estimate of a well-observed mode overshoots by ``1 / gamma``:
at 0.1 the misfit grows at every step and the sample diverges, at 0.2 it is
stable and the spread is right (selftest). Hence ``--gamma-scale 2`` by
default, and a refusal to start when ``step fraction / gamma`` exceeds 1.9.

Members are seeded one by one from ``(seed, sequence start, member)`` and
written one file each, so a result does not depend on batching, an
out-of-memory retry halves the batch without changing anything, and a killed
run resumes at the member.

Output: the ``eval.gen_video`` schema (``gen_norm (N, K, L, C, H, W)``,
``truth_norm (N, L, C, H, W)``, the networks' inputs, geometry) plus the case's
observation arrays, so ``eval.diagnostics_video`` and
``sda.diagnostics_sda_video`` both read it.

    python -m sda.assimilate_video --selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from diffusion.video_prior import plan_from_cfg, seeded
from diffusion.video_sequence import (BLENDS, SequenceDenoiser, guidance_stiffness,
                                      step_fractions, two_stage, window_starts)
from sda import obs_video as OV
from sda.case_video import case_ctx, case_terms, load_case_video
from sda.guidance import GaussianGuidance, wrap_checkpoint

STIFF_MAX = 1.9
COPY_KEYS = ("truth_norm", "labels", "sod", "doy", "lon", "starts", "time_unix", "pos",
             "mask", "lat", "std", "is_log", "clim_ref", "mask_full", "lat_full", "dx_m",
             "clim_first", "clim_last", "term_of", "term_w", "term_frame", "y_grid",
             "obs_mask")


# ---------------------------------------------------------------------------
# one batch of members
# ---------------------------------------------------------------------------
class _Trace:
    """Records ``log p`` after every guided call (per member, per observation)."""

    def __init__(self, guid, n_obs: int, batch: int):
        self.g, self.norm, self.rows = guid, max(n_obs * batch, 1), []

    def __call__(self, x, sigma):
        out = self.g(x, sigma)
        if getattr(self.g, "last_log_p", None) is not None:
            self.rows.append((float(sigma), -2.0 * self.g.last_log_p / self.norm))
        return out


def sample_members(prior, case: dict, i: int, members: list[int], args, device, plan,
                   k_node: int, terms: list, max_batch: int | None) -> tuple:
    """``(x (B, L, C, H, W), info)`` for members ``members`` of sequence ``i``."""
    b = len(members)
    seq_len, c = case["truth_norm"].shape[1:3]
    h, w = case["truth_norm"].shape[-2:]
    shape = (b, seq_len, c, h, w)
    ctx = case_ctx(case, i, b, device, args.doy_clamp)
    kw = dict(stride=args.stride, blend=args.blend, max_batch=max_batch,
              guard=not args.no_guard, precision=args.precision)
    guided = args.guidance == "on" and sum(t.n for t in terms) > 0
    if guided:
        A = OV.build_seq_operator(terms)
        y, std, gam = OV.concat_seq_y(terms, 1, device)
        n_obs = int(y.shape[1])
        if args.gamma_rows > 0:
            # an averaged observation: gamma scaled by the overlap of its row
            g_rows = OV.overlap_sums(terms, shape[1:], device)
            # ... and by what pointwise terms leave of the gain bound on its footprint
            left = (1.0 - OV.pointwise_cover(terms, shape[1:], device)).clamp_min(1e-3)
            gam = torch.minimum(gam, gam * args.gamma_rows * g_rows / left)

    def wrap(seq):
        if not guided:
            return seq, None
        g = GaussianGuidance(seq, A, y[0], std, gam, detach=args.detach).to(device)
        tr = _Trace(g, n_obs, b)
        return tr, tr

    start = int(case["starts"][i])
    info: dict = {"n_obs": n_obs if guided else 0}
    if args.sampler == "vp":
        from sda.vpsde import vp_sample
        seq = SequenceDenoiser(prior, ctx, "auto", **kw)
        d, tr = wrap(seq)
        g = seeded(device, args.seed, start, int(members[0]), 77)   # one stream per batch
        x = vp_sample(d, shape, steps=args.vp_steps, corrections=args.corrections,
                      tau=args.tau, generator=g, device=device)
        traces = [tr]
        info["windows"] = seq.n_windows
    else:
        top = "large" if prior.two_experts else "small"
        seq_l = SequenceDenoiser(prior, ctx, top, **kw)
        seq_s = SequenceDenoiser(prior, ctx, "small", **kw)
        (d_l, tr_l), (d_s, tr_s) = wrap(seq_l), wrap(seq_s)
        gens = [seeded(device, args.seed, start, int(m)) for m in members]
        x = two_stage(d_l, d_s, shape, plan, k_node, s_noise=float(prior.cfg.s_noise),
                      generator=gens, device=device, order=args.order)
        traces = [tr_l, tr_s]
        info["windows"] = seq_l.n_windows
    rows = [r for t in traces if t is not None for r in t.rows]
    if rows:
        info["chi2_first"], info["chi2_last"] = rows[0][1], rows[-1][1]
        info["chi2_max"] = max(r[1] for r in rows)
        info["trace"] = [[round(s, 5), round(v, 4)] for s, v in rows]
    if not bool(torch.isfinite(x).all()) or float(x.abs().max()) > 1e3:
        raise FloatingPointError(
            f"sequence {i}, members {members}: the sample left the data range "
            f"(max |x| = {float(x.abs().max()):.3g}). The guided sampler is unstable "
            "with these settings: raise --gamma-scale or use more, smaller steps.")
    return x, info


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def run_key(args, prior, case_path: str, k_node: int, plan) -> dict:
    keys = ("guidance", "sampler", "order", "stride", "blend", "gamma_scale", "terms",
            "std_scale", "doy_clamp", "precision", "detach", "seed", "vp_steps",
            "corrections", "tau", "no_guard", "steps", "s_churn", "sigma_divide")
    key = {k: getattr(args, k) for k in keys}
    if args.gamma_rows > 0:                 # absent when off: earlier runs keep their key
        key["gamma_rows"] = float(args.gamma_rows)
        key["gamma_rows_rule"] = "overlap/(1-pointwise cover)"
    key.update(case=os.path.abspath(case_path), case_mtime=os.path.getmtime(case_path),
               prior=prior.meta(), node=int(k_node), sigma_max=float(plan.sigmas[0]))
    return key


def shard_dir(out_path: str, key: dict) -> str:
    """Per-member files live beside the output, keyed by the run's settings."""
    d = out_path[:-4] + ".shards"
    os.makedirs(d, exist_ok=True)
    blob = json.dumps(key, sort_keys=True, default=str)
    kp = os.path.join(d, "key.json")
    if os.path.exists(kp):
        with open(kp) as f:
            old = f.read()
        if old != blob:
            raise SystemExit(
                f"{d} holds members of a run with other settings. Remove it, or give "
                "this run another --out / --out-dir.")
    else:
        with open(kp, "w") as f:
            f.write(blob)
    return d


def member_path(d: str, i: int, m: int) -> str:
    return os.path.join(d, f"seq{i:03d}_m{m:03d}.npy")


def _save_member(path: str, arr: np.ndarray, info: dict) -> None:
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    with open(path[:-4] + ".json", "w") as f:
        json.dump(info, f)
    os.replace(tmp, path)


def merge(out_path: str, d: str, case: dict, n_seq: list[int], k: int, meta: dict,
          cfg_small, cfg_large, gen_dtype: str, keep: bool) -> bool:
    """Assemble the output when every member file is there."""
    paths = [[member_path(d, i, m) for m in range(k)] for i in n_seq]
    missing = sum(not os.path.exists(p) for row in paths for p in row)
    if missing:
        print(f"[sda-video] {missing} member files still missing; not merged")
        return False
    first = np.load(paths[0][0])
    gen = np.zeros((len(n_seq), k) + first.shape, dtype=gen_dtype)
    infos = []
    for a, row in enumerate(paths):
        for m, p in enumerate(row):
            gen[a, m] = np.load(p)
            with open(p[:-4] + ".json") as f:
                infos.append(json.load(f))
    sel = np.asarray(n_seq)
    payload = {kk: (case[kk][sel] if np.ndim(case[kk]) and case[kk].shape[0] == case["truth_norm"].shape[0]
                    and kk not in ("std", "is_log", "clim_ref", "mask_full", "lat_full")
                    else case[kk]) for kk in COPY_KEYS}
    chi = [x["chi2_last"] for x in infos if "chi2_last" in x]
    meta = dict(meta)
    meta["sda"].update(
        seconds=float(sum(x.get("seconds", 0.0) for x in infos)),
        peak_gb=float(max((x.get("peak_gb", 0.0) for x in infos), default=0.0)),
        chi2_last_mean=float(np.mean(chi)) if chi else None,
        chi2_max=float(max((x.get("chi2_max", 0.0) for x in infos), default=0.0)) if chi else None,
        trace=next((x["trace"] for x in infos if "trace" in x), None),
        sequences=[int(v) for v in n_seq])
    payload.update(
        gen_norm=gen, vars=json.dumps(case["vars"]), size=case["size"], split=case["split"],
        config_small=json.dumps(cfg_small), config_large=json.dumps(cfg_large),
        terms=json.dumps(case["terms"]),
        term_label=json.dumps([case["term_label"][i] for i in n_seq]),
        obs_spec=json.dumps(case["obs_spec"]), meta=json.dumps(meta))
    tmp = out_path + ".tmp.npz"
    np.savez(tmp, **payload)
    os.replace(tmp, out_path)
    print(f"[sda-video] wrote {out_path}: gen_norm {gen.shape} {gen.dtype}")
    if not keep:
        for row in paths:
            for p in row:
                os.remove(p)
                os.remove(p[:-4] + ".json")
        os.remove(os.path.join(d, "key.json"))
        try:
            os.rmdir(d)
        except OSError:
            pass
    return True


# ---------------------------------------------------------------------------
# precision check
# ---------------------------------------------------------------------------
@torch.no_grad()
def check_precision(prior, case: dict, args, device, terms: list) -> list[dict]:
    """bf16 against fp32 for the guided estimate and its correction, sequence 0."""
    seq_len, c = case["truth_norm"].shape[1:3]
    h, w = case["truth_norm"].shape[-2:]
    ctx = case_ctx(case, 0, 1, device, args.doy_clamp)
    A = OV.build_seq_operator(terms)
    y, std, gam = OV.concat_seq_y(terms, 1, device)
    x0 = torch.from_numpy(case["truth_norm"][0]).to(device)[None]
    rows = []
    for s in (20.0, 2.0, 0.5, 0.1):
        expert = "large" if (prior.two_experts and s > prior.sigma_divide) else "small"
        x = x0 + s * torch.randn(x0.shape, device=device,
                                 generator=seeded(device, args.seed, 9, int(s * 100)))
        out = {}
        for prec in ("bf16", "fp32"):
            seq = SequenceDenoiser(prior, ctx, expert, stride=args.stride, blend=args.blend,
                                   max_batch=args.max_batch, precision=prec)
            g = GaussianGuidance(seq, A, y[0], std, gam).to(device)
            d = seq(x, s)
            out[prec] = (d, g(x, s) - d)
        (d16, c16), (d32, c32) = out["bf16"], out["fp32"]
        cos = float((c16 * c32).sum() / (c16.norm() * c32.norm() + 1e-30))
        rows.append({"sigma": s, "expert": expert, "cos_correction": cos,
                     "norm_correction": float(c16.norm() / (c32.norm() + 1e-30)),
                     "rel_err_D": float((d16 - d32).norm() / ((d32 - x0).norm() + 1e-30)),
                     "correction_over_error": float(c32.norm() / ((d32 - x0).norm() + 1e-30))})
        print(f"[precision] sigma {s:g} ({expert}): guidance correction bf16 vs fp32 cos "
              f"{cos:.4f}, norm ratio {rows[-1]['norm_correction']:.3f}; D rel err "
              f"{rows[-1]['rel_err_D']:.3f}")
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--small", default=None, help="small-sigma expert (run dir or .pt)")
    ap.add_argument("--large", default=None, help="large-sigma expert (run dir or .pt)")
    ap.add_argument("--case", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--out", default=None, help="file name inside --out-dir")
    ap.add_argument("--k", type=int, default=8, help="members per sequence")
    ap.add_argument("--member-batch", type=int, default=None,
                    help="members sampled together (default: all K)")
    ap.add_argument("--max-batch", type=int, default=None,
                    help="members x windows per network call (default: all at once)")
    ap.add_argument("--sequences", default=None, help="case entries to run, e.g. 0,2")
    ap.add_argument("--stride", type=int, default=3, help="frames between window starts")
    ap.add_argument("--blend", default="hat", choices=list(BLENDS))
    ap.add_argument("--guidance", default="on", choices=["on", "off"])
    ap.add_argument("--gamma-scale", type=float, default=2.0,
                    help="multiplies every term's gamma (YAML 0.1 -> 0.2)")
    ap.add_argument("--gamma-rows", type=float, default=2.0, metavar="C",
                    help="0 = one gamma per term. C > 0 (default 2): gamma_i = gamma min(1, "
                         "C g_i), g_i the overlap sum of observation i's row "
                         "(sda.obs_video.overlap_sums); 1 gives an averaged term the gain "
                         "bound of a pointwise one, 2 half of it")
    ap.add_argument("--terms", default=None, help="YAML term names to use")
    ap.add_argument("--std-scale", default=None, help="NAME=factor,... on error stds")
    ap.add_argument("--sampler", default="two_stage", choices=["two_stage", "vp"])
    ap.add_argument("--order", type=int, default=2, choices=[1, 2], help="2 Heun, 1 Euler")
    ap.add_argument("--steps", type=int, default=None, help="grid steps (config: 64)")
    ap.add_argument("--s-churn", type=float, default=None)
    ap.add_argument("--sigma-divide", type=float, default=None)
    ap.add_argument("--vp-steps", type=int, default=256)
    ap.add_argument("--corrections", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--doy-clamp", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="clip the year fraction given to the networks (0 0.38 for dates "
                         "outside January to May)")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="checkpoint every UNet block (less memory, one more forward)")
    ap.add_argument("--detach", action="store_true",
                    help="drop the network Jacobian from the guidance gradient")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--force", action="store_true", help="run past the stability check")
    ap.add_argument("--weights", default="ema", choices=["ema", "model"])
    ap.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default=None, help="i/n: run sequences with index % n == i")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--gen-dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--check-precision", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    return ap


def _parse_scale(s: str | None) -> dict:
    out = {}
    for part in (s or "").split(","):
        if part:
            name, val = part.split("=")
            out[name] = float(val)
    return out


def run(args, prior, case: dict, case_path: str, device, log=print) -> str | None:
    cfg = prior.cfg
    seq_len, c = case["truth_norm"].shape[1:3]
    n_total = case["truth_norm"].shape[0]
    t_frames = int(cfg.n_frames)
    if list(cfg.target) != list(case["vars"]):
        raise SystemExit(f"the case holds {case['vars']}, the experts generate {cfg.target}")
    window_starts(seq_len, t_frames, args.stride)                  # fails early if impossible
    div = prior.sigma_divide if args.sigma_divide is None else float(args.sigma_divide)
    plan = plan_from_cfg(cfg, prior, nodes=(div,) if prior.two_experts else (),
                         device=device, num_steps=args.steps, s_churn=args.s_churn)
    k_node = plan.index(div) if prior.two_experts else 0
    names = args.terms.split(",") if args.terms else None
    std_scale = _parse_scale(args.std_scale)
    seqs = ([int(v) for v in args.sequences.split(",")] if args.sequences
            else list(range(n_total)))
    guided = args.guidance == "on"
    tag = "" if guided else "_free"
    out_name = args.out or f"samples_sda_video_{case['size']}{tag}.npz"
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, out_name)

    used = [t for t in case["terms"]
            if t is not None and (names is None or t["name"] in names)]
    stiff = 0.0
    if guided and used and args.sampler == "two_stage":
        # the worst term: every term has its own gamma and error std
        stiff = max(guidance_stiffness(plan, k_node, float(t["gamma"]) * args.gamma_scale,
                                       float(t["std_norm"]) * std_scale.get(t["name"], 1.0))
                    for t in used)
        log(f"[sda-video] step fraction x guidance gain reaches {stiff:.2f} on this grid "
            f"(step fractions up to {max(step_fractions(plan, k_node)[:-8]):.2f} before the "
            f"last steps); it must stay below 2")
        if stiff > STIFF_MAX and not args.force:
            raise SystemExit(
                f"[sda-video] step fraction x guidance gain = {stiff:.2f} > {STIFF_MAX}: the "
                "misfit of a well-observed mode would grow at every step. Raise "
                "--gamma-scale, or use more steps (--steps) or less churn (--s-churn). "
                "--force runs anyway.")
    nfe = (args.vp_steps * (1 + args.corrections) if args.sampler == "vp"
           else (2 * plan.n - 1 if args.order == 2 else plan.n))
    meta = {
        "n": len(seqs), "k": args.k, "split": case["split"], "seed": args.seed,
        "size": case["size"], "positions": "case", "prior": prior.meta(),
        "sampler": {"sampler": f"sda_{args.sampler}", "nfe": int(nfe), "order": args.order,
                    "steps": int(plan.n), "s_churn": float(plan.s_churn),
                    "sigma_divide": div, "doy_clamp": args.doy_clamp,
                    "guard": not args.no_guard,
                    "sigmas": [float(v) for v in plan.sigmas.tolist()]},
        "sda": {"guidance": args.guidance, "gamma_scale": args.gamma_scale,
                "gamma_rows": float(args.gamma_rows), "terms": names,
                "std_scale": std_scale, "stride": args.stride, "blend": args.blend,
                "seq_len": int(seq_len), "n_frames": t_frames,
                "windows": len(window_starts(seq_len, t_frames, args.stride)),
                "stiffness": float(stiff), "detach": bool(args.detach),
                "grad_ckpt": bool(args.grad_ckpt), "precision": args.precision,
                "obs_name": case["meta"].get("obs_name"), "case": os.path.abspath(case_path),
                "case_meta": case["meta"]},
    }
    d = shard_dir(out_path, run_key(args, prior, case_path, k_node, plan))
    if args.merge_only:
        merge(out_path, d, case, seqs, args.k, meta, prior.cfg_small.as_dict(),
              prior.cfg_large.as_dict() if prior.cfg_large is not None else None,
              args.gen_dtype, args.keep_shards)
        return out_path
    mine = seqs
    if args.shard:
        a, n = (int(v) for v in args.shard.split("/"))
        mine = [s for j, s in enumerate(seqs) if j % n == a]
    log(f"[sda-video] {len(mine)} of {len(seqs)} sequences x {args.k} members, {seq_len} "
        f"frames, {meta['sda']['windows']} windows (stride {args.stride}, {args.blend}), "
        f"guidance {args.guidance}, {args.sampler} ({nfe} calls), gamma x{args.gamma_scale:g}")
    t_all = time.time()
    for i in mine:
        terms = (case_terms(case, i, device, gamma_scale=args.gamma_scale, names=names,
                            std_scale=std_scale) if guided else [])
        if guided:
            log(f"[sda-video] sequence {i} (start step {int(case['starts'][i])}): "
                f"{sum(t.n for t in terms)} observations\n"
                + OV.describe(terms, case["truth_norm"].shape[-2:]))
        todo = [m for m in range(args.k) if not os.path.exists(member_path(d, i, m))]
        mb = args.member_batch or args.k
        max_batch = args.max_batch
        while todo:
            members = todo[:mb]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            try:
                x, info = sample_members(prior, case, i, members, args, device, plan,
                                         k_node, terms, max_batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if max_batch is None:
                    max_batch = len(members) * meta["sda"]["windows"]
                if max_batch > len(members):
                    max_batch = max(len(members), max_batch // 2)
                elif mb > 1:
                    mb = max(1, mb // 2)
                    max_batch = mb
                else:
                    raise
                log(f"[sda-video] out of memory: retrying with {mb} members per batch, "
                    f"{max_batch} member-windows per network call")
                continue
            info["seconds"] = (time.time() - t0) / len(members)
            info["peak_gb"] = (torch.cuda.max_memory_allocated(device) / 2 ** 30
                               if device.type == "cuda" else 0.0)
            info["member_batch"], info["max_batch"] = len(members), max_batch
            xn = x.float().cpu().numpy()
            for j, m in enumerate(members):
                one = dict(info) if j == 0 else {kk: v for kk, v in info.items() if kk != "trace"}
                _save_member(member_path(d, i, m), xn[j], one)
            msg = (f"  [sda-video] sequence {i}: members {members[0]}..{members[-1]} done, "
                   f"{info['seconds']:.0f} s per member, peak {info['peak_gb']:.1f} GB")
            if "chi2_last" in info:
                msg += (f", misfit^2/variance per observation {info['chi2_first']:.2f} -> "
                        f"{info['chi2_last']:.2f} (largest {info['chi2_max']:.2f})")
            log(msg)
            todo = todo[len(members):]
    log(f"[sda-video] sampling done in {(time.time() - t_all) / 60:.1f} min")
    if args.shard:
        return None
    ok = merge(out_path, d, case, seqs, args.k, meta, prior.cfg_small.as_dict(),
               prior.cfg_large.as_dict() if prior.cfg_large is not None else None,
               args.gen_dtype, args.keep_shards)
    return out_path if ok else None


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.selftest:
        raise SystemExit(_selftest())
    if not (args.small and args.case and args.out_dir):
        raise SystemExit("--small, --case and --out-dir are required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("[sda-video] CUDA_VISIBLE_DEVICES is set but CUDA is unusable; "
                         "refusing to fall back to the CPU (hours per step)")
    from diffusion.video_prior import VideoPrior
    prior = VideoPrior.load(args.small, args.large, device, weights=args.weights,
                            cache_dir=args.cache_dir, sigma_divide=args.sigma_divide,
                            precision=args.precision)
    if args.grad_ckpt:
        n = wrap_checkpoint(prior.small) + (wrap_checkpoint(prior.large) if prior.large is not None else 0)
        print(f"[sda-video] block checkpointing on {n} UNet blocks")
    case = load_case_video(args.case)
    if args.check_precision:
        terms = case_terms(case, 0, device, gamma_scale=args.gamma_scale,
                           names=args.terms.split(",") if args.terms else None,
                           std_scale=_parse_scale(args.std_scale))
        rows = check_precision(prior, case, args, device, terms)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, f"precision_{case['size']}.json"), "w") as f:
            json.dump(rows, f, indent=1)
        bad = [r for r in rows if r["cos_correction"] < 0.99
               or not (0.95 < r["norm_correction"] < 1.05)]
        raise SystemExit(2 if bad else 0)
    run(args, prior, case, args.case, device)


# ---------------------------------------------------------------------------
# selftest: a Gaussian prior whose window denoisers are exact
# ---------------------------------------------------------------------------
class _GaussPrior:
    """Quacks like ``VideoPrior``: unit AR(1) in time per pixel and channel,
    white in space, the same in both "experts"."""
    two_experts = True
    large_hi, small_hi, large_lo, small_lo = 200.0, 1.0, 0.1, 0.001
    step_small = step_large = 0
    large = small = None

    def __init__(self, cfg, rho: float):
        self.cfg, self.rho, self.sigma_divide = cfg, float(rho), float(cfg.sigma_divide)
        self.cfg_small = self.cfg_large = cfg
        t = int(cfg.n_frames)
        i = np.arange(t)
        self._sig = torch.tensor(rho ** np.abs(i[:, None] - i[None, :]), dtype=torch.float64)
        self.calls = 0

    def denoiser(self, ctx, expert="auto", **_):
        eye = torch.eye(self._sig.shape[0], dtype=torch.float64)

        def d_fn(x, sigma):
            self.calls += 1
            m = (self._sig @ torch.linalg.inv(self._sig + float(sigma) ** 2 * eye)).to(x)
            return torch.einsum("ts,bschw->btchw", m, x)
        return d_fn

    def meta(self):
        return {"two_experts": True, "sigma_divide": self.sigma_divide, "weights": "ema",
                "precision": "fp32", "step_small": 0, "step_large": 0,
                "small_range": [0.001, 1.0], "large_range": [0.1, 200.0]}


def _selftest() -> int:
    import tempfile
    from sda.case_video import _atomic_savez, _fake_case, _fake_world
    torch.manual_seed(0)
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    print("[sda.assimilate_video] selftest")
    rho = 0.9
    world = _fake_world(0, rho)
    prior = _GaussPrior(world["cfg"], rho)
    dev = torch.device("cpu")
    ap = build_parser()

    with tempfile.TemporaryDirectory() as tmp:
        # --- a 6-frame case: the plain prior, closed-form posterior -------------
        case6 = _fake_case(1, 6, rho=rho, terms=["sst_sat", "sss_known"])
        p6 = os.path.join(tmp, "case6.npz")
        np.savez(p6, **{k: (json.dumps(v) if k in ("vars", "config", "obs_spec", "terms",
                                                    "term_label", "meta") else v)
                        for k, v in case6.items()})
        base = ["--case", p6, "--out-dir", os.path.join(tmp, "a"), "--k", "48",
                "--precision", "fp32"]

        # 1. the stability check: the config grid refuses gamma 0.1
        try:
            run(ap.parse_args(base + ["--gamma-scale", "1"]), prior, case6, p6, dev,
                log=lambda *_: None)
            check(False, "gamma 0.1 on the 64-step grid with churn is refused")
        except SystemExit as e:
            check("step fraction x guidance gain" in str(e),
                  "gamma 0.1 on the 64-step grid with churn is refused before sampling")
        try:
            run(ap.parse_args(base + ["--gamma-scale", "1", "--force", "--k", "4",
                                      "--out-dir", os.path.join(tmp, "f")]),
                prior, case6, p6, dev, log=lambda *_: None)
            check(False, "forced, it diverges and the run stops with an error")
        except FloatingPointError:
            check(True, "forced, it diverges and the run stops instead of writing a file")

        # 2. control = the prior
        free = run(ap.parse_args(base + ["--guidance", "off"]), prior, case6, p6, dev,
                   log=lambda *_: None)
        zf = np.load(free)
        gf = zf["gen_norm"][0]                                       # (K, 6, C, H, W)
        ocean = case6["mask"][0] > 0.5
        check(gf.shape == (48, 6, 3, 32, 32) and abs(float(gf[..., ocean].std()) - 1.0) < 0.03
              and os.path.basename(free) == "samples_sda_video_32_free.npz",
              f"control ensemble has the prior's unit std ({float(gf[..., ocean].std()):.3f})")
        lag = np.mean(gf[:, 1:, ..., ocean] * gf[:, :-1, ..., ocean])
        check(abs(float(lag) - rho) < 0.03, f"and its hour-to-hour correlation ({lag:.3f} vs {rho})")

        # 3. guided at gamma 0.2: the known channel is fitted, the half-observed one
        #    matches the closed-form posterior (clear pixels, hours 1, 3, 5 of sst)
        out = run(ap.parse_args(base), prior, case6, p6, dev, log=lambda *_: None)
        z = np.load(out)
        g = z["gen_norm"][0]
        truth = case6["truth_norm"][0]
        meta = json.loads(str(z["meta"]))
        e_known = float(np.sqrt(np.mean((g.mean(0)[:, 2] - truth[:, 2])[:, ocean] ** 2)))
        check(e_known < 0.02 and float(g[:, :, 2][..., ocean].std(0).mean()) < 0.02,
              f"channel observed everywhere with std 0.01: ensemble-mean error {e_known:.4f}")
        terms = case_terms(case6, 0, "cpu", names=["sst_sat"])
        frames = sorted(t.frame for t in terms)
        clear = terms[0].term.mask.numpy()
        sig = prior._sig.numpy()
        am = np.eye(6)[frames]
        r = (0.05 / 0.73) ** 2 * np.eye(len(frames))
        gain = sig @ am.T @ np.linalg.inv(am @ sig @ am.T + r)
        post_sd = np.sqrt(np.diag(sig - gain @ am @ sig))
        sd_ens = g[:, :, 1][..., clear].std(0).mean(-1)              # per frame
        rmse = np.sqrt(np.mean((g.mean(0)[:, 1] - truth[:, 1])[:, clear] ** 2, axis=-1))
        gap = [f for f in range(6) if f not in frames]
        check(np.all(np.abs(sd_ens[gap] / post_sd[gap] - 1.0) < 0.25)
              and np.all(rmse[gap] < 1.5 * post_sd[gap]) and np.all(rmse[frames] < 0.12),
              "hours between observed ones: spread "
              + " ".join(f"{v:.2f}" for v in sd_ens[gap]) + " vs exact posterior std "
              + " ".join(f"{v:.2f}" for v in post_sd[gap]) + ", error "
              + " ".join(f"{v:.2f}" for v in rmse[gap]))
        cloudy = ocean & ~clear
        check(abs(float(g[:, :, 1][..., cloudy].std()) - 1.0) < 0.05,
              "pixels never observed keep the prior's spread (white-in-space prior)")
        check(meta["sda"]["chi2_last_mean"] is not None and 0.3 < meta["sda"]["chi2_last_mean"] < 2.0
              and meta["sampler"]["nfe"] == 127 and meta["prior"]["sigma_divide"] == 0.5,
              f"misfit^2 / variance per observation ends near 1 "
              f"({meta['sda']['chi2_last_mean']:.2f}); 127 calls")
        for kk in ("truth_norm", "labels", "sod", "doy", "lon", "time_unix", "pos", "mask",
                   "lat", "std", "clim_ref", "dx_m", "vars", "size", "split", "y_grid",
                   "obs_mask", "term_w", "terms"):
            ok &= kk in z.files
        check(ok, "output carries the eval.gen_video keys and the observation arrays")

        # 4. batching, resume and shards change nothing
        a1 = run(ap.parse_args(base + ["--k", "4", "--out-dir", os.path.join(tmp, "b1")]),
                 prior, case6, p6, dev, log=lambda *_: None)
        a2 = run(ap.parse_args(base + ["--k", "4", "--member-batch", "1", "--max-batch", "1",
                                       "--out-dir", os.path.join(tmp, "b2")]),
                 prior, case6, p6, dev, log=lambda *_: None)
        check(np.allclose(np.load(a1)["gen_norm"], np.load(a2)["gen_norm"], atol=2e-4)
              and np.allclose(np.load(a1)["gen_norm"], g[:4], atol=2e-4),
              "a member is the same whatever the batch it was sampled in")
        case24 = _fake_case(2, 24, rho=rho, terms=["sst_sat", "ssh_swot", "sst_l4"])
        p24 = os.path.join(tmp, "case24.npz")
        np.savez(p24, **{k: (json.dumps(v) if k in ("vars", "config", "obs_spec", "terms",
                                                     "term_label", "meta") else v)
                         for k, v in case24.items()})
        b24 = ["--case", p24, "--k", "6", "--precision", "fp32", "--max-batch", "12"]
        s_dir = os.path.join(tmp, "s")
        for sh in ("0/2", "1/2"):
            r_ = run(ap.parse_args(b24 + ["--out-dir", s_dir, "--shard", sh]), prior, case24,
                     p24, dev, log=lambda *_: None)
            check(r_ is None, f"shard {sh} writes member files only")
        n_before = prior.calls
        whole = run(ap.parse_args(b24 + ["--out-dir", s_dir]), prior, case24, p24, dev,
                    log=lambda *_: None)
        check(prior.calls == n_before and np.load(whole)["gen_norm"].shape == (2, 6, 24, 3, 32, 32)
              and not os.path.exists(whole[:-4] + ".shards"),
              "an unsharded call finds every member done, merges without sampling, cleans up")

        # 5. 24 frames, blended: observations of one hour reach the neighbours
        z24 = np.load(whole)
        g24, t24 = z24["gen_norm"], case24["truth_norm"]
        f24 = np.load(run(ap.parse_args(b24 + ["--out-dir", s_dir, "--guidance", "off"]),
                          prior, case24, p24, dev, log=lambda *_: None))["gen_norm"]
        err = lambda gg: np.sqrt(np.mean((gg.mean(1) - t24) ** 2, axis=(0, 3, 4)))  # (L, C)
        eg, ef = err(g24), err(f24)
        check(eg[:, 1].mean() < 0.55 * ef[:, 1].mean(),
              f"sst (hourly clear-sky pixels + exact daily mean): error {eg[:, 1].mean():.2f} "
              f"guided vs {ef[:, 1].mean():.2f} control")
        check(abs(eg[:, 2].mean() - ef[:, 2].mean()) < 0.05,
              "the unobserved channel is left alone (channels are independent in this prior)")
        sw = [t for t in case_terms(case24, 0, "cpu", names=["ssh_swot"])]
        f_pass = sw[0].frame
        m_pass = sw[0].term.mask.numpy()
        on = lambda gg, f: float(np.sqrt(np.mean((gg[0].mean(0)[f, 0] - t24[0, f, 0])[m_pass] ** 2)))
        near, far = on(g24, f_pass + 1), on(g24, (f_pass + 12) % 24)
        check(on(g24, f_pass) < 0.5 and near < 0.75 * on(f24, f_pass + 1)
              and far > near,
              f"a pass at hour {f_pass}: error on its pixels {on(g24, f_pass):.2f} at the pass, "
              f"{near:.2f} one hour later, {far:.2f} twelve hours away "
              f"(control {on(f24, f_pass):.2f})")
        tile = np.load(run(ap.parse_args(b24 + ["--out-dir", os.path.join(tmp, "t"),
                                                "--stride", "6"]), prior, case24, p24, dev,
                           log=lambda *_: None))
        check(json.loads(str(tile["meta"]))["sda"]["windows"] == 4,
              "--stride 6: four windows side by side (the no-overlap comparison)")

        # 6. Euler and the VP sampler run through the same code
        for extra, calls in ((["--order", "1", "--steps", "128", "--gamma-scale", "1.5"], 128),
                             (["--sampler", "vp", "--vp-steps", "64", "--gamma-scale", "1"], 64)):
            zz = np.load(run(ap.parse_args(base + ["--k", "8", "--out-dir",
                                                   os.path.join(tmp, "x" + str(calls))] + extra),
                             prior, case6, p6, dev, log=lambda *_: None))
            mm = json.loads(str(zz["meta"]))
            e2 = float(np.sqrt(np.mean((zz["gen_norm"][0].mean(0)[:, 2] - truth[:, 2])[:, ocean] ** 2)))
            check(mm["sampler"]["nfe"] == calls and e2 < 0.05,
                  f"{' '.join(extra[:2])}: {calls} calls, known channel error {e2:.3f}")
    print(f"[sda.assimilate_video] {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    main()
