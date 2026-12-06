"""A copy of a run's samples files with only some sequences (to pair with a partial run).

    python scale_transfer_check/chain2x_subset.py <run> <out run> --train 0,2 --val 0,1,2,7
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("dst")
ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
args = ap.parse_args()
PAIR = "s0090000_l0090000"
FULL = ("std", "is_log", "clim_ref", "mask_full", "lat_full")
for split, want in (("train", args.train), ("val", args.val)):
    sel = np.array([int(v) for v in want.split(",")])
    for rel in ("hat_s3/samples_sda_video_256_free.npz", "hat_s3/all/samples_sda_video_256.npz"):
        z = np.load(f"aws_runs/runs/{args.run}/{PAIR}/{split}/{rel}", allow_pickle=True)
        n = len(z["starts"])
        out = {k: (z[k][sel] if (k not in FULL and np.ndim(z[k]) and z[k].shape[0] == n) else z[k]) for k in z.files}
        lab = json.loads(str(z["term_label"])); out["term_label"] = json.dumps([lab[i] for i in sel])
        meta = json.loads(str(z["meta"])); meta["subset"] = {"from": args.run, "sequences": sel.tolist()}; out["meta"] = json.dumps(meta)
        dst = f"aws_runs/runs/{args.dst}/{PAIR}/{split}/{rel}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez(dst + ".tmp.npz", **out); os.replace(dst + ".tmp.npz", dst)
        print(f"wrote {dst}: gen_norm {out['gen_norm'].shape}")
