"""Pack the real fields the scale-transfer check needs into two compact files, so the GPU
machine never opens the data stores.

    python scale_transfer_check/pack_inputs.py <out dir>

* ``inputs_single.npz``: 16 full frames (8 training hours, 8 validation hours) in the
  normalised anomaly space of ``prior_gulfstream_256_anneal_ft_hisig`` (its own climatology
  cache and std; channel 0 is ``ssh``, tide included).
* ``inputs_video.npz``: the 16 training-date full-frame windows already saved by
  ``eval.gen_video`` for the two-expert video prior (channel 0 is ``ssh_nt``), with the
  calendar inputs the experts need.

Both hold ``x (n, T, C, H, W)`` float32 with invalid pixels set to 0 and ``mask (H, W)``.
"""
import json
import os
import sys

import numpy as np
import zarr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.data import evaluate_climatology, _doy_angle  # noqa: E402

OUT = sys.argv[1]
MAIN = "/unity/g2/jvelasco/gitraw/hycom_sbda"
AWS = "/unity/f1/ozavala/DATA/JorgeVelasco/aws"
CLIM = f"{MAIN}/diffusion/_clim_cache.npz"
EV = f"{AWS}/runs/prior_gulfstream_256_anneal_ft_hisig/checkpoints/eval_step1260000/samples_256.npz"
VID = f"{AWS}/runs/tide_nt_eval_traindates/s0090000_l0090000/ts_d0.5/samples_video_full.npz"
STORES = "/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
VARS = ["ssh", "sst", "sss", "uag", "vag", "tau_x", "tau_y"]
os.makedirs(OUT, exist_ok=True)

# ---- single-frame prior ---------------------------------------------------------------
man = json.load(open(STORES + "gulfstream_manifest.json"))
stores = [(s["global_hour_offset"], s["n_hours"], zarr.open(STORES + s["path"], mode="r"))
          for s in man["stores"].values()]
times = np.concatenate([np.asarray(z["coords/time"][:]) for _, _, z in stores]).astype(np.float64)
ang = _doy_angle(times)
c = np.load(CLIM, allow_pickle=True)
keys = list(c["__keys__"])
CS = []
for v in VARS:
    i = [j for j, k in enumerate(keys) if k.startswith(f"gulfstream::{v}|")][0]
    CS.append((c[f"coef::{i}"], float(c[f"std::{i}"])))


def frame(h):
    for off, n, z in stores:
        if off <= h < off + n:
            return np.stack([(np.asarray(z[f"dynamic/{v}"][h - off]) - evaluate_climatology(co, float(ang[h]))) / s
                             for v, (co, s) in zip(VARS, CS)]).astype(np.float32)


d = np.load(EV, allow_pickle=True)
worst = 0.0
for i in range(0, 512, 128):
    h = int(d["real_days"][i]); y, x = map(int, d["real_pos"][i])
    worst = max(worst, float(np.nanmax(np.abs(frame(h)[:, y:y + 256, x:x + 256] - d["real_norm"][i]))))
print("frame builder against saved eval patches: max abs difference", worst)
assert worst < 1e-4, "the frame builder does not reproduce the eval's real patches"

hours = np.concatenate([np.linspace(60, 3440, 8), np.linspace(3530, 4330, 8)]).round().astype(int)
split = np.array(["train"] * 8 + ["val"] * 8)
x = np.stack([frame(int(h)) for h in hours])
mask = np.isfinite(x).all((0, 1))
print("single:", x.shape, "hours", hours.tolist(), "invalid pixels", int((~mask).sum()))
np.savez(os.path.join(OUT, "inputs_single.npz"), x=np.nan_to_num(x)[:, None], mask=mask, hours=hours,
         split=split, time_unix=times[hours], vars=json.dumps(VARS), std=np.array([s for _, s in CS]),
         source=json.dumps({"clim_cache": CLIM, "stores": STORES}))

# ---- video prior ----------------------------------------------------------------------
z = np.load(VID, allow_pickle=True)
assert (z["pos"] == 0).all() and np.abs(z["lon"] - z["lon"][0]).max() == 0 and np.abs(z["mask"] - z["mask"][0]).max() == 0
x = z["truth_norm"]
print("video:", x.shape, "starts", z["starts"].tolist(), "year fraction", float(z["doy"].min()), "-", float(z["doy"].max()))
np.savez(os.path.join(OUT, "inputs_video.npz"), x=np.nan_to_num(x), mask=z["mask"][0] > 0.5, hours=z["starts"],
         split=np.array([str(z["split"])] * x.shape[0]), time_unix=z["time_unix"], vars=str(z["vars"]), std=z["std"],
         labels=z["labels"], sod=z["sod"], doy=z["doy"], lon=z["lon"][0], source=json.dumps({"file": VID}))
np.save(os.path.join(OUT, "lat_video.npy"), z["lat"][0])       # latitude of the frame, for tide_uv_compute.py
print("wrote", OUT)
