"""Pack the real side of any full-frame ``samples_video_full.npz`` (``eval.gen_video``, with or
without ``--real-only``) into the compact input file of the video checks.

    python scale_transfer_check/pack_video.py <samples_video_full.npz> <out.npz>

Same layout as ``inputs_video.npz`` of ``pack_inputs.py``; used for the validation-date windows
(``tide_nt_eval_traindates/real_val``).
"""
import json
import sys

import numpy as np

SRC, DST = sys.argv[1:3]
z = np.load(SRC, allow_pickle=True)
assert (z["pos"] == 0).all() and np.abs(z["lon"] - z["lon"][0]).max() == 0 and np.abs(z["mask"] - z["mask"][0]).max() == 0
x = z["truth_norm"]
print("video:", x.shape, "split", str(z["split"]), "starts", z["starts"].tolist(),
      "year fraction", float(z["doy"].min()), "-", float(z["doy"].max()), "std", np.round(z["std"], 4).tolist())
np.savez(DST, x=np.nan_to_num(x), mask=z["mask"][0] > 0.5, hours=z["starts"],
         split=np.array([str(z["split"])] * x.shape[0]), time_unix=z["time_unix"], vars=str(z["vars"]), std=z["std"],
         labels=z["labels"], sod=z["sod"], doy=z["doy"], lon=z["lon"][0], lat=z["lat"][0], source=json.dumps({"file": SRC}))
print("wrote", DST)
