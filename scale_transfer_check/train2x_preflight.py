"""Checks the RCC driver of the 2x fine-tune runs before and after training.

    python scale_transfer_check/train2x_preflight.py data  --config <yaml> --init <checkpoint>
    python scale_transfer_check/train2x_preflight.py ckpt  <ckpt.pt> [--step N]
    python scale_transfer_check/train2x_preflight.py steps <log> --budget-h 45 [--round 500]

``data``: the store opens on the 2x grid, the climatology file holds every key the loader
will ask for (a missing key would make every rank refit and rewrite the file), the seed
checkpoint is weight-compatible with the config. ``ckpt``: a written checkpoint reloads, has
finite weights and (with ``--step``) the expected step. ``steps``: number of optimiser steps
that fit the budget, from the last ``s/step`` a timing run printed.
"""
import argparse
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def data(a):
    import torch
    from diffusion.config import load_config
    from diffusion.data import _clim_key, _load_clim_cache
    from diffusion.dataset_spec import resolve_spec
    from diffusion.train_video import check_init_compat
    cfg = load_config(a.config)
    spec = resolve_spec(cfg)
    n = spec.n_steps(); n_train = len(spec.splits()["train"]); om = spec.ocean_mask()
    print(f"[preflight] dataset {spec.name}: {n} steps, {n_train} train, grid {om.shape}, dx {spec.dx_m():.1f} m, "
          f"{int((om <= 0.5).sum())} masked cells; store {spec.stores[0]}")
    assert om.shape == (288, 468) and abs(spec.dx_m() - 3636.66) < 1.0, "not the 2x grid"
    cache = _load_clim_cache(cfg.clim_cache)
    for v in cfg.target:
        key = _clim_key(spec.cache_key(v), v in set(cfg.clim_vars), n, n_train, mode=cfg.clim_mode,
                        n_clim=n if cfg.clim_full_record else n_train)
        assert key in cache, f"climatology file {cfg.clim_cache} has no key {key!r}"
        assert cache[key][0].shape[1:] == om.shape
    md5 = hashlib.md5(open(cfg.clim_cache, "rb").read()).hexdigest()
    print(f"[preflight] climatology file {cfg.clim_cache}: all {len(cfg.target)} keys present, md5 {md5}")
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)
        problems = check_init_compat(cfg, sd["config"])
        assert not problems, problems
        print(f"[preflight] seed checkpoint {a.init}: step {sd['step'] + 1}, expert {sd['config'].get('expert')}, "
              f"compatible with {a.config} (expert {cfg.expert})")
        assert sd["config"].get("expert") == cfg.expert, "seed checkpoint is the other expert"


def ckpt(a):
    import torch
    sd = torch.load(a.path, map_location="cpu", weights_only=False)
    ok = all(torch.isfinite(v).all() for k in ("model", "ema") for v in sd[k].values() if torch.is_floating_point(v))
    print(f"[preflight] {a.path}: step {sd['step']}, dataset {sd['config'].get('dataset')}, weights finite: {ok}")
    assert ok
    if a.step is not None:
        assert sd["step"] == a.step, f"expected step {a.step}"


def steps(a):
    rates = [float(x) for x in re.findall(r"([0-9.]+) s/step", open(a.path).read())]
    assert rates, f"no 's/step' line in {a.path}"
    n = int(a.budget_h * 3600 / rates[-1] // a.round * a.round)
    print(max(n, a.round))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data"); p.add_argument("--config", required=True); p.add_argument("--init", default=None)
    p = sub.add_parser("ckpt"); p.add_argument("path"); p.add_argument("--step", type=int, default=None)
    p = sub.add_parser("steps"); p.add_argument("path"); p.add_argument("--budget-h", type=float, default=45.0)
    p.add_argument("--round", type=int, default=500)
    a = ap.parse_args()
    {"data": data, "ckpt": ckpt, "steps": steps}[a.cmd](a)


if __name__ == "__main__":
    main()
