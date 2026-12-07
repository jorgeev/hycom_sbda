"""A 24 h SBDA case on the 2x-coarsened grid, for the chained-window run of `chain2x.slurm`.

    python scale_transfer_check/chain2x_case.py --from-case <native case_video_256.npz> \
        --out-dir <dir> [--config <experts' YAML>] [--obs <observing-system YAML>] [--check]

The case has the layout of ``sda.case_video`` (same keys, 256x256 pixels, 24 frames), so
``sda.assimilate_video`` / ``sda.assimilate_chain`` run on it unchanged. What differs:

* every field is the 2x2 block mean of the native one: truth, climatology, longitude, latitude,
  and every observation product. A pixel is 3.64 km and a tile 931 km;
* the grid spacing stored in the case is doubled, so the operators that are defined in km
  (blur width of the mapped products, their thinning lattice and excluded rim) keep their
  physical size;
* a coarse pixel is ocean when its four native pixels are; a swath or cloud-masked product has
  a coarse value where all four native pixels have one, a mapped product where any has;
* normalisation is the native one (the experts' climatology and std), as in the rest of
  ``scale_transfer_check``: "subsample and reuse the prior" is the idea under test.

Days and places: the sequences of the native case (``--from-case``), each on the 512x512 native
box that contains its native patch. The corner of that patch inside the coarse tile is kept in
``meta["native_in_tile"]`` so the two runs can be compared on the same water.

Nothing of ``sda`` is modified: ``sda.case_video.build_case_video`` is called with a dataset
and a store that answer on the coarse grid.
"""
import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import sda.case_video as CV                                    # noqa: E402
from sda import obs as O                                       # noqa: E402

F = 2            # coarsening factor
BOX = 512        # native pixels of a tile


def mean2(a):
    """2x2 block mean over the last two axes."""
    a = np.asarray(a)
    h, w = a.shape[-2:]
    return a.reshape(*a.shape[:-2], h // F, F, w // F, F).mean((-3, -1))


def nanmean2(a, need):
    """2x2 block mean of the finite values; NaN where fewer than ``need`` are finite."""
    a = np.asarray(a, np.float32)
    h, w = a.shape
    b = a.reshape(h // F, F, w // F, F).transpose(0, 2, 1, 3).reshape(h // F, w // F, F * F)
    fin = np.isfinite(b)
    n = fin.sum(-1)
    s = np.where(fin, b, 0.0).sum(-1)
    return np.where(n >= need, s / np.maximum(n, 1), np.nan).astype(np.float32)


class CoarseFamily:
    def __init__(self, fam, need):
        self.fam, self.need = fam, need

    def times(self, cad):
        return self.fam.times(cad)

    def take(self, cad, var, idx):
        fr = np.asarray(self.fam.take(cad, var, idx), np.float32)
        return np.stack([nanmean2(f, self.need.get(var, 1)) for f in fr])

    def coord(self, path):
        a = np.asarray(self.fam.coord(path), np.float32)
        return a.reshape(-1, F).mean(1) if a.ndim == 1 else mean2(a)


class CoarseSpec:
    """The observation store, answering on the coarse grid."""

    def __init__(self, spec, need):
        self.spec, self.family = spec, CoarseFamily(spec.family, need)
        self.name = getattr(spec, "name", None)

    def cadence_of(self, var):
        return self.spec.cadence_of(var)

    def dx_m(self):
        return F * float(self.spec.dx_m())


class CoarseDS:
    """The part of the video dataset ``build_case_video`` uses, on the coarse grid."""

    def __init__(self, ds):
        self.ds, self.T, self.split = ds, int(ds.T), ds.split
        self.NY, self.NX = ds.NY // F, ds.NX // F
        self.ocean = (mean2(np.asarray(ds.ocean, np.float32)) > 0.999).astype(np.float32)
        self.stats, self.t_unix, self.doy_ang = ds.stats, ds.t_unix, ds.doy_ang
        self.valid_days = ds.valid_days

    def window(self, start, ysl, xsl):
        ny, nx = (slice(F * s.start, F * s.stop) for s in (ysl, xsl))
        it = self.ds.window(start, ny, nx)
        m = self.ocean[ysl, xsl]
        tgt = np.nan_to_num(mean2(it["target"].numpy())) * m
        return {"target": torch.from_numpy(tgt.astype(np.float32)), "labels": it["labels"],
                "sod": it["sod"], "doy": it["doy"],
                "lon": torch.from_numpy(mean2(it["lon"].numpy()).astype(np.float32)),
                "mask": torch.from_numpy(m[None].astype(np.float32))}


def boxes_for(pos, size, ny, nx):
    """Native corner of the 512 box around each native patch (even, inside the domain)."""
    out = []
    for y0, x0 in np.asarray(pos, np.int64):
        yb = int(np.clip(y0 - (BOX - size) // 2, 0, ny - BOX)) // F * F
        xb = int(np.clip(x0 - (BOX - size) // 2, 0, nx - BOX)) // F * F
        assert yb <= y0 and xb <= x0 and yb + BOX >= y0 + size and xb + BOX >= x0 + size
        out.append((yb, xb))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-case", required=True, help="native case: its days and places")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default="diffusion/configs/video_gulfstream_tide_nt_large.yaml")
    ap.add_argument("--obs", default="sda/configs/gs_video_obs.yaml")
    ap.add_argument("--obs-dataset", default="diffusion/datasets/gulfstream_sssv2.yaml")
    ap.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR", "aws_runs/runs/cache"))
    ap.add_argument("--sequences", default=None, help="entries of the native case, e.g. 0,3")
    ap.add_argument("--check", action="store_true",
                    help="compare the coarse truth with the block mean of the native case")
    ap.add_argument("--store2x", action="store_true",
                    help="truth, climatology and ocean mask from the packed 2x store of --config (a "
                         "video_gs2x_* config): the island is filled and ocean, as the 2x fine-tuned "
                         "experts were trained; observations are still block means of the native stores")
    args = ap.parse_args(argv)

    from diffusion.data_video_lazy import LazyVideoDataset
    from diffusion.dataset_spec import resolve_spec
    nat = CV.load_case_video(args.from_case)
    size = int(nat["size"])
    sel = ([int(v) for v in args.sequences.split(",")] if args.sequences
           else list(range(len(nat["starts"]))))
    cfg = CV.load_video_cfg(args.config, None, args.cache_dir, None)
    spec = resolve_spec(cfg)
    spec_obs = resolve_spec(dataclasses.replace(cfg, dataset=args.obs_dataset))
    ds = LazyVideoDataset(cfg, split=nat["split"], spec=spec)
    obs_spec = O.load_obs_spec(args.obs)
    # products that are observed in places: a coarse value needs all four native ones
    need = {}
    for t in obs_spec["terms"] + obs_spec.get("optional_terms", []):
        src = str(t.get("y_source", ""))
        if src.startswith("store:") and t.get("mask", {}).get("source") == "store_finite":
            need[src.split(":", 1)[1]] = F * F
    print(f"[case2x] products needing a whole coarse pixel: {sorted(need)}")

    starts = np.asarray(nat["starts"], np.int64)[sel]
    pos_nat = np.asarray(nat["pos"], np.int64)[sel]
    gf = F if args.store2x else 1                              # the 2x store is already coarse
    boxes = boxes_for(pos_nat, size, gf * ds.NY, gf * ds.NX)
    positions = [(yb // F, xb // F) for yb, xb in boxes]

    orig_clim = CV.evaluate_climatology
    if args.store2x:
        print(f"[case2x] truth from the 2x store of {args.config}: grid {ds.NY} x {ds.NX}, "
              f"ocean fraction {float(np.mean(ds.ocean)):.4f}")
        cds = ds
    else:
        CV.evaluate_climatology = lambda coef, ang: mean2(np.asarray(orig_clim(coef, ang)))
        cds = CoarseDS(ds)
    cspec = CoarseSpec(spec_obs, need)
    try:
        case = CV.build_case_video(cfg, cds, cspec, obs_spec, starts, positions, size,
                                   seq_len=int(nat["truth_norm"].shape[1]),
                                   seed=int(nat["meta"].get("seed", 0)))
    finally:
        CV.evaluate_climatology = orig_clim
    meta = json.loads(case["meta"])
    inner = [[int(y0 - yb) // F, int(x0 - xb) // F] for (y0, x0), (yb, xb) in zip(pos_nat, boxes)]
    meta.update(coarsen=F, from_case=os.path.abspath(args.from_case), store2x=bool(args.store2x),
                native_sequences=[int(v) for v in sel],
                native_pos=pos_nat.tolist(), box_native=[list(map(int, b)) for b in boxes],
                native_in_tile=inner, native_size_in_tile=size // F,
                coarse_rule={"ocean": "all four native pixels are ocean",
                             "whole_pixel_products": sorted(need),
                             "other_products": "mean of the finite native pixels"})
    case["meta"] = json.dumps(meta)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"case_video_{size}.npz")
    CV._atomic_savez(path, **case)
    print("[case2x] the truth's own misfit per term (ratio ~ 1 is a consistent error std):\n"
          + CV.misfit_table(meta))
    print(f"[case2x] ocean fraction of the tiles: "
          + ", ".join(f"{v:.3f}" for v in case["mask"].reshape(len(sel), -1).mean(1)))
    print(f"[case2x] wrote {path}: {len(sel)} sequences, dx {float(case['dx_m']):.1f} m, "
          f"{case['y_grid'].shape[1]} term slots; native patch inside the tile at {inner}")

    if args.check:
        # the native patch, block-averaged, must equal its place in the coarse tile (on coarse
        # ocean pixels: one that touches land is masked and set to zero here)
        worst, n_land = 0.0, 0
        h = size // F
        for a, (i, (iy, ix)) in enumerate(zip(sel, inner)):
            ref = mean2(nat["truth_norm"][i])
            got = case["truth_norm"][a][..., iy:iy + h, ix:ix + h]
            oc = case["mask"][a][iy:iy + h, ix:ix + h] > 0.5
            if args.store2x:
                # filled island: compare native ocean only, and leave out cells where a native pixel of
                # some channel is a zero fill (the uag/vag gaps next to the island, filled in the 2x store)
                oc &= mean2(np.asarray(nat["mask"][i], np.float32).reshape(size, size)) > 0.999
                zf = (np.asarray(nat["truth_norm"][i]) == 0).all(0).any(0).astype(np.float32)
                oc &= mean2(zf) == 0
            n_land += int((~oc).sum())
            worst = max(worst, float(np.abs(ref - got)[..., oc].max()))
        print(f"[case2x] check: coarse truth against the block mean of the native case, "
              f"largest difference {worst:.2e} (normalised units; {n_land} coarse pixels of the "
              "native patches touch land and are left out)")
        if worst > (2e-4 if args.store2x else 1e-4):           # store2x: refitted climatology, float32
            raise SystemExit("[case2x] the coarse truth does not match the native case")


if __name__ == "__main__":
    main()
