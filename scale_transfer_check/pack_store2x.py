"""Pack the Gulf Stream training record on the 2x block-mean grid, for the fine-tune.

    python scale_transfer_check/pack_store2x.py pack  --out <dir> [--workers 28]
    python scale_transfer_check/pack_store2x.py clim  --out <dir> --clim-out <cache dir>/_clim_cache_gs2x.npz
    python scale_transfer_check/pack_store2x.py check --out <dir> [--config diffusion/configs/video_gs2x_tide_nt_small.yaml]

``pack`` writes ``<dir>/gulfstream2x.zarr`` in the layout of the native stores (one store for
the whole record, ``splits.json`` beside the arrays), so ``diffusion.data_video`` reads it with
the descriptor ``diffusion/datasets/gulfstream2x.yaml`` and no code change:

* every hourly field of ``--vars`` as the mean of each 2x2 block of native pixels, 288 x 468
  cells of 3.64 km;
* THE DOMAIN IS ALL WATER. The native grid has a small island (17 pixels with no data in any
  field, 40 more with no ageostrophic velocity). A cell takes the mean of the native pixels
  that have data; a cell with none takes the mean of its filled neighbours. ``static/ocean_mask``
  is 1 everywhere, so the network is trained on, and generates, a field without a hole.
  ``static/land_frac`` keeps the share of each cell that is land on the native grid (non-zero
  in 10 cells), to mask the island in a product afterwards;
* ``coords/lon``, ``lat`` (block means), ``x``, ``y`` (pair means), ``time`` (the seven
  monthly stores joined), ``static/bathymetry`` (filled the same way).

``clim`` writes the climatology file the loader looks up, so it never refits: coefficients
from ``diffusion.data.fit_climatology`` on the packed record (same basis and window as the
native run), and the NATIVE per-channel std, so the noise levels, the expert switch and the
observation errors keep their meaning. ``check`` compares the packed store, and what the
training loader makes of it, with the native record.
"""
import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import zarr
from numcodecs import Blosc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MANIFEST = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/gulfstream_manifest.json"
NATIVE_CACHE = "aws_runs/runs/cache/_clim_cache.npz"
VARS = ["ssh_nt", "sst", "sss", "uag", "vag", "tau_x", "tau_y"]
SEASONAL = {"sst", "sss"}                 # clim_vars of the video configs, clim_mode monthly
NAME = "gulfstream2x"
TCHUNK = 24


def native_stores(manifest):
    m = json.load(open(manifest))
    root = os.path.dirname(os.path.abspath(manifest))
    ent = [m["stores"][k] for k in sorted(m["stores"])]
    return m, [zarr.open(os.path.join(root, e["path"]), mode="r") for e in ent], [int(e["n_hours"]) for e in ent]


def read_native(stores, bounds, var, lo, hi):
    out = []
    for s, s0, s1 in zip(stores, bounds[:-1], bounds[1:]):
        a, z = max(lo, s0), min(hi, s1)
        if a < z:
            out.append(np.asarray(s["dynamic"][var][a - s0:z - s0], dtype=np.float32))
    return np.concatenate(out, 0)


def block(a):
    """Mean of the native pixels with data in each 2x2 block of ``a (..., 2h, 2w)``; NaN if none."""
    h, w = a.shape[-2] // 2, a.shape[-1] // 2
    b = a.reshape(*a.shape[:-2], h, 2, w, 2).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(b, axis=(-3, -1))


def fill(a):
    """Cells without a value take the mean of their neighbours that have one, repeated."""
    a = np.array(a, dtype=np.float64)
    for _ in range(64):
        bad = ~np.isfinite(a)
        if not bad.any():
            return a
        p = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 1), (1, 1)], constant_values=np.nan)
        h, w = a.shape[-2:]
        nb = np.stack([p[..., 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                       for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a[bad] = np.nanmean(nb, 0)[bad]
    raise RuntimeError("fill did not close the holes")


def coarsen(a):
    return fill(block(a)).astype(np.float32)


def _job(args):
    manifest, out, var, lo, hi = args
    _, stores, nh = native_stores(manifest)
    bounds = np.concatenate([[0], np.cumsum(nh)])
    dst = zarr.open(os.path.join(out, NAME + ".zarr"), mode="r+")["dynamic"][var]
    dst[lo:hi] = coarsen(read_native(stores, bounds, var, lo, hi))
    return var, lo, hi


def pack(a):
    m, stores, nh = native_stores(a.manifest)
    n = int(sum(nh)); s0 = stores[0]
    ny, nx = s0["coords/lon"].shape
    assert ny % 2 == 0 and nx % 2 == 0
    path = os.path.join(a.out, NAME + ".zarr")
    if os.path.exists(path):
        sys.exit(f"{path} exists; remove it first")
    os.makedirs(a.out, exist_ok=True)
    g = zarr.open(path, mode="w")
    comp = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    tm = np.concatenate([np.asarray(s["coords/time"][:], dtype=np.float64) for s in stores])
    assert tm.size == n and np.all(np.diff(tm) > 0)
    pair = lambda v: np.asarray(v, dtype=np.float64).reshape(-1, 2).mean(1)
    land = ~np.isfinite(np.asarray(s0["static/bathymetry"][:])) | (np.asarray(s0["static/ocean_mask"][:]) <= 0.5)
    for name, val in (("coords/time", tm), ("coords/x", pair(s0["coords/x"][:])), ("coords/y", pair(s0["coords/y"][:])),
                      ("coords/lon", block(np.asarray(s0["coords/lon"][:])).astype(np.float32)),
                      ("coords/lat", block(np.asarray(s0["coords/lat"][:])).astype(np.float32)),
                      ("static/ocean_mask", np.ones((ny // 2, nx // 2), np.float32)),
                      ("static/land_frac", block(land.astype(np.float32)).astype(np.float32)),
                      ("static/bathymetry", coarsen(np.asarray(s0["static/bathymetry"][:])))):
        g.create_dataset(name, data=val, chunks=val.shape, compressor=comp)
    for v in a.vars:
        d = g.create_dataset(f"dynamic/{v}", shape=(n, ny // 2, nx // 2), chunks=(TCHUNK, ny // 2, nx // 2),
                             dtype="f4", compressor=comp, fill_value=np.nan)
        d.attrs.update({**dict(s0["dynamic"][v].attrs), "comment": "mean of 2x2 native pixels; island filled"})
    b = int(m["splits"]["hourly_boundary"])
    json.dump({"train": list(range(b)), "val": list(range(b, n))}, open(os.path.join(path, "splits.json"), "w"))
    json.dump({"name": NAME, "source_manifest": os.path.abspath(a.manifest), "factor": 2, "vars": a.vars,
               "grid": {"NY": ny // 2, "NX": nx // 2, "dx_m": 2 * float(m["grid"]["dx_m"])},
               "n_hours": n, "hourly_boundary": b, "land_cells": int((block(land.astype(np.float32)) > 0).sum()),
               "fill": "cell = mean of native pixels with data; cell with none = mean of filled neighbours"},
              open(os.path.join(path, "pack2x.json"), "w"), indent=1)
    step = TCHUNK * 10
    jobs = [(a.manifest, a.out, v, lo, min(lo + step, n)) for v in a.vars for lo in range(0, n, step)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (v, lo, hi) in enumerate(pool.imap_unordered(_job, jobs)):
            if (i + 1) % 20 == 0 or i + 1 == len(jobs):
                print(f"[pack] {i + 1}/{len(jobs)} blocks, {time.time() - t0:.0f} s", flush=True)
    zarr.consolidate_metadata(path)
    print("[pack] wrote", path)


def clim_key(var, n, n_train):
    from diffusion.data import _clim_key
    return _clim_key(f"{NAME}::{var}", var in SEASONAL, n, n_train, mode="monthly", n_clim=n)


def clim(a):
    from diffusion.data import _clim_key, _doy_angle, _load_clim_cache, _save_clim_cache, fit_climatology
    g = zarr.open(os.path.join(a.out, NAME + ".zarr"), mode="r")
    tm = np.asarray(g["coords/time"][:]); n = tm.size
    n_train = len(json.load(open(os.path.join(a.out, NAME + ".zarr", "splits.json")))["train"])
    ang = _doy_angle(tm); ocean = np.ones(g["static/ocean_mask"].shape, np.float32)
    nat = _load_clim_cache(a.clim_in); out = {}
    for v in a.vars:
        t0 = time.time()
        kn = _clim_key(f"gulfstream::{v}", v in SEASONAL, n, n_train, mode="monthly", n_clim=n)
        cn, sn = nat[kn]
        arr = np.asarray(g["dynamic"][v][:], dtype=np.float32)
        coef = fit_climatology(arr, ang, ocean, v in SEASONAL, days=None, mode="monthly")
        # native pixels without data have coefficient 0; compare where all 4 pixels of a cell have data
        full = (cn[0] != 0).reshape(cn.shape[1] // 2, 2, cn.shape[2] // 2, 2).all((1, 3))
        d = float(np.abs(coef - block(cn))[:, full].max())
        resid = arr[:n_train] - np.tensordot(_design_rows(ang[:n_train], coef.shape[0]), coef, axes=(1, 0)) if a.std_check else None
        msg = f"[clim] {v}: {coef.shape}, |coef - block mean of native coef| <= {d:.2e} on cells with 4 native values, native std {sn:.6g}"
        if resid is not None:
            msg += f", std of the packed anomaly on the train split {float(resid.std()):.6g} ({float(resid.std()) / sn:.4f} of native)"
        print(msg + f"  [{time.time() - t0:.0f} s]", flush=True)
        out[clim_key(v, n, n_train)] = (coef, float(sn))
        del arr
    if os.path.exists(a.clim_out):
        sys.exit(f"{a.clim_out} exists; remove it first")
    _save_clim_cache(a.clim_out, out)
    print("[clim] wrote", a.clim_out, "keys:", list(out))


def _design_rows(ang, p):
    from diffusion.data import _design
    return _design(ang, p).astype(np.float32)


def check(a):
    from diffusion.config import load_config
    from diffusion.data import _clim_key, _doy_angle, _load_clim_cache, evaluate_climatology
    from diffusion.data_video import ZarrVideoDataset
    m, stores, nh = native_stores(a.manifest)
    bounds = np.concatenate([[0], np.cumsum(nh)]); n = int(bounds[-1])
    path = os.path.join(a.out, NAME + ".zarr"); g = zarr.open(path, mode="r")
    rng = np.random.default_rng(0)
    lf = np.asarray(g["static/land_frac"][:])
    print(f"[check] grid {g['coords/lon'].shape}, {int((lf > 0).sum())} cells touch the island, ocean_mask all ones: "
          f"{bool((np.asarray(g['static/ocean_mask'][:]) == 1).all())}")
    worst = 0.0
    for v in a.vars:
        for t in rng.choice(n, 30, replace=False):
            nat = read_native(stores, bounds, v, int(t), int(t) + 1)[0]
            got = np.asarray(g["dynamic"][v][int(t)])
            assert np.isfinite(got).all(), (v, t)
            full = np.isfinite(nat).reshape(nat.shape[0] // 2, 2, nat.shape[1] // 2, 2).all((1, 3))
            ref = nat.reshape(nat.shape[0] // 2, 2, nat.shape[1] // 2, 2).astype(np.float64).mean((1, 3))
            worst = max(worst, float(np.abs(got - ref)[full].max() / (np.abs(ref[full]).max() + 1e-12)))
            assert np.array_equal(got, coarsen(nat)), (v, t)
    print(f"[check] 30 random hours x {len(a.vars)} channels: no missing value; equal to the plain 2x2 mean wherever the "
          f"4 native pixels have data (largest relative difference {worst:.1e}); equal to a fresh coarsening everywhere")
    os.environ["GULFSTREAM2X_STORE"] = os.path.abspath(path)
    cfg = load_config(a.config)
    md5 = lambda p: __import__("hashlib").md5(open(p, "rb").read()).hexdigest()
    before = md5(cfg.clim_cache)
    ds = ZarrVideoDataset(cfg, split="train")
    assert md5(cfg.clim_cache) == before, "the loader rewrote the climatology file (cache miss)"
    print(f"[check] loader: {ds.NY}x{ds.NX}, {ds.valid_days.size} training windows, {int((ds.ocean <= 0.5).sum())} masked cells, "
          f"climatology file untouched (all {len(cfg.target)} keys found)")
    natc = _load_clim_cache(a.clim_in); tm = np.asarray(g["coords/time"][:]); ang = _doy_angle(tm)
    n_train = len(ds.spec.splits()["train"])
    for v in cfg.target:
        cn, sn = natc[_clim_key(f"gulfstream::{v}", v in SEASONAL, n, n_train, mode="monthly", n_clim=n)]
        dmax = 0.0; sd = []
        for t in rng.choice(n, 12, replace=False):
            nat = read_native(stores, bounds, v, int(t), int(t) + 1)[0]
            z = (nat - evaluate_climatology(cn, float(ang[int(t)]))) / sn
            # away from the island: there the native loader's climatology is zeroed (land), also
            # for the wind stress, which has values over it
            full = np.isfinite(nat).reshape(ds.NY, 2, ds.NX, 2).all((1, 3)) & (lf == 0)
            ref = z.reshape(ds.NY, 2, ds.NX, 2).astype(np.float64).mean((1, 3))
            dmax = max(dmax, float(np.abs(ds.data[v][int(t)] - ref)[full].max())); sd.append(float(ds.data[v][int(t)].std()))
        print(f"[check] {v}: loader field vs 2x2 mean of the native normalised field, 12 hours: largest difference {dmax:.1e}; "
              f"std of the loaded field {np.mean(sd):.3f}")
        assert dmax < 2e-3, (v, dmax)
    it = ds.window(int(ds.valid_days[100]), slice(10, 266), slice(100, 356))
    print("[check] one window:", {k: tuple(x.shape) for k, x in it.items()}, "lon", float(it["lon"].min()), float(it["lon"].max()))
    ny, nx = ds.NY, ds.NX; p = cfg.patch
    print(f"[check] crop corners: {(ny - p + 1)} x {(nx - p + 1)} = {(ny - p + 1) * (nx - p + 1)}")
    print("[check] OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "clim", "check"])
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--out", required=True, help="directory that holds gulfstream2x.zarr")
    ap.add_argument("--vars", nargs="+", default=VARS)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--clim-in", default=NATIVE_CACHE)
    ap.add_argument("--clim-out", default=None)
    ap.add_argument("--std-check", action="store_true", help="clim: also print the std of the packed anomaly")
    ap.add_argument("--config", default="diffusion/configs/video_gs2x_tide_nt_small.yaml")
    a = ap.parse_args()
    {"pack": pack, "clim": clim, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
