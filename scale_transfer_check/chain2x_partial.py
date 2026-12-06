"""Assemble a guided samples file from the member files of an unfinished chained run.

    python scale_transfer_check/chain2x_partial.py <run> <out run> [--arm all] [--max-chi2 5]

``chain2x.slurm`` keeps one file per member (``<arm>/samples_sda_video_256.shards/``) and, when
some sequences fail, merges only the complete ones on RCC. This does the same on-prem from the
member files copied back, and also leaves out a sequence when any member ended with a misfit
per observation above ``--max-chi2`` (a sample the chain did not refuse but that is not a
solution). The control file is cut to the same sequences. Output: the run layout under
``aws_runs/runs/<out run>/`` with ``meta["partial"]`` naming the sequences kept and dropped.
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("dst")
ap.add_argument("--arm", default="all")
ap.add_argument("--max-chi2", type=float, default=5.0)
ap.add_argument("--k", type=int, default=8)
args = ap.parse_args()
PAIR = "s0090000_l0090000"
for split in ("train", "val"):
    base = f"aws_runs/runs/{args.run}/{PAIR}/{split}/hat_s3"
    free = np.load(f"{base}/samples_sda_video_256_free.npz", allow_pickle=True)
    n = len(free["starts"]); d = f"{base}/{args.arm}/samples_sda_video_256.shards"
    keep, drop, gens, infos = [], {}, [], []
    for i in range(n):
        files = sorted(glob.glob(f"{d}/seq{i:03d}_m*.npy"))
        if len(files) < args.k:
            drop[i] = f"{len(files)} of {args.k} members"
            continue
        info = [json.load(open(p[:-4] + ".json")) for p in files[:args.k]]
        chi = max(x.get("chi2_last", 0.0) for x in info if "chi2_last" in x)
        if chi > args.max_chi2:
            drop[i] = f"misfit per observation ends at {chi:.1f}"
            continue
        keep.append(i); gens.append(np.stack([np.load(p) for p in files[:args.k]])); infos += info
    print(f"[{split}] kept sequences {keep}; left out {drop}")
    if not keep:
        continue
    sel = np.asarray(keep)
    FULL = ("std", "is_log", "clim_ref", "mask_full", "lat_full")
    cut = lambda z, k: z[k][sel] if (k not in FULL and np.ndim(z[k]) and z[k].shape[0] == n) else z[k]
    meta = json.loads(str(free["meta"]))
    part = {"from": os.path.abspath(base), "sequences": keep, "left_out": {str(k): v for k, v in drop.items()}}
    lab = json.loads(str(free["term_label"]))
    common = dict(term_label=json.dumps([lab[i] for i in keep]))
    out_free = {k: cut(free, k) for k in free.files}; out_free.update(common)
    mf = dict(meta, partial=part); mf["sda"] = dict(meta["sda"], sequences=keep); out_free["meta"] = json.dumps(mf)
    out_all = dict(out_free); out_all["gen_norm"] = np.stack(gens).astype(np.float32)
    ma = dict(mf); ma["sda"] = dict(mf["sda"], guidance="on", fp32_retries=int(sum(x.get("fp32_retries", 0) for x in infos)),
                                    chi2_last_mean=float(np.mean([x["chi2_last"] for x in infos if "chi2_last" in x])),
                                    key=json.load(open(f"{d}/key.json")))
    out_all["meta"] = json.dumps(ma)
    for rel, out in (("samples_sda_video_256_free.npz", out_free), (f"all/samples_sda_video_256.npz", out_all)):
        dst = f"aws_runs/runs/{args.dst}/{PAIR}/{split}/hat_s3/{rel}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez(dst + ".tmp.npz", **out); os.replace(dst + ".tmp.npz", dst)
        print(f"   wrote {dst}: gen_norm {out['gen_norm'].shape}")
