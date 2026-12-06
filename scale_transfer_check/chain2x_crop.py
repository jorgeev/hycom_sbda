"""Cut the native patch out of the 2x tiles of a chained run, for a like-for-like comparison.

    python scale_transfer_check/chain2x_crop.py [<run>] [<out run>]

A tile of ``chain2x_case.py`` is 931 km wide and contains the 466 km patch of the native case
of the same day. This writes a copy of the run's two samples files per split (control and
guided) that holds only that patch: 128x128 pixels of 3.64 km, same water as the native run.
``pos`` becomes the patch corner in coarse pixels of the domain. The copy has the layout of the
run, under ``aws_runs/runs/<out run>/``; file names are kept (the ``256`` in them is then only a
name), so the scripts of ``internal_tide_check`` read it with ``ITC_COARSEN=2 ITC_N=128``.
"""
import json
import os
import sys

import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "tide_nt_sda_chain_2x"
DST = sys.argv[2] if len(sys.argv) > 2 else RUN + "_crop"
PAIR = "s0090000_l0090000"
FULL = ("clim_ref", "mask_full", "lat_full")        # whole-domain fields: kept as they are
for split in ("train", "val"):
    for rel in ("hat_s3/samples_sda_video_256_free.npz", "hat_s3/all/samples_sda_video_256.npz"):
        src = f"aws_runs/runs/{RUN}/{PAIR}/{split}/{rel}"
        z = np.load(src, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        cm = meta["sda"]["case_meta"]
        seqs = meta["sda"].get("sequences", list(range(len(z["starts"]))))
        inner = np.asarray(cm["native_in_tile"], np.int64)[seqs]
        h = int(cm["native_size_in_tile"]); n = len(inner); hw = z["truth_norm"].shape[-2:]
        out = {}
        for k in z.files:
            a = z[k]
            if k not in FULL and a.ndim >= 3 and a.shape[0] == n and a.shape[-2:] == hw:
                out[k] = np.stack([a[i][..., y:y + h, x:x + h] for i, (y, x) in enumerate(inner)])
            else:
                out[k] = a
        out["pos"] = z["pos"] + inner
        meta["crop"] = {"from": os.path.abspath(src), "corner_in_tile": inner.tolist(), "size": h}
        out["meta"] = json.dumps(meta)
        dst = f"aws_runs/runs/{DST}/{PAIR}/{split}/{rel}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez(dst + ".tmp.npz", **out)
        os.replace(dst + ".tmp.npz", dst)
        print(f"wrote {dst}: gen_norm {out['gen_norm'].shape}, pos {out['pos'].tolist()}")
