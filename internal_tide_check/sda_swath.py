"""Is the guided semidiurnal excess tied to the SWOT footprints (observed at one hour each)?"""
import sys, json, zipfile, io, numpy as np
OUT = sys.argv[1]; RUN = sys.argv[2] if len(sys.argv) > 2 else "tide_nt_sda_nocap"
ROOT = f"aws_runs/runs/{RUN}/s0090000_l0090000"
d = np.load(f"{OUT}/sda_amplitudes.npz")
from grid import N
yy, xx = np.mgrid[0:N, 0:N]; A = np.stack([np.ones(N * N), xx.ravel(), yy.ravel()], 1); PA = np.linalg.pinv(A)
def detr(C):
    sh = C.shape; c = C.reshape(-1, N * N); return (c - (c @ PA.T) @ A.T).reshape(sh)
for split in ("train", "val"):
    g = np.load(f"{ROOT}/{split}/hat_s3/all/samples_sda_video_256.npz", allow_pickle=True)
    lab = json.loads(str(g["term_label"])); om = g["obs_mask"]; tf = g["term_frame"]
    for T in (12, 24):
        rows = {k: [[], []] for k in ("truth", "free", "all", "allmean")}
        used = []
        for i in range(len(lab)):
            idx = [j for j, t in enumerate(lab[i]) if t.startswith("ssh_swot") and int(t.split("@")[1]) < T]
            if not idx: continue
            sw = np.any(om[i, idx], 0); used.append((i, [int(lab[i][j].split("@")[1]) for j in idx], round(float(sw.mean()), 2)))
            for k, C in (("truth", d[f"{split}_{T}_truth"][i][None]), ("free", d[f"{split}_{T}_free"][i]), ("all", d[f"{split}_{T}_all"][i]), ("allmean", d[f"{split}_{T}_all"][i].mean(0)[None])):
                a2 = np.abs(detr(C)) ** 2
                rows[k][0].append(a2[:, sw].mean()); rows[k][1].append(a2[:, ~sw].mean())
        print(f"[{split}] first {T} h, sequences with a pass inside the window (seq, pass hours, swath fraction): {used}")
        for k, (a, b) in rows.items():
            print("    %-8s rms |C| mm (all scales, plane removed): on swath %.1f | off swath %.1f | ratio %.2f" % (k, 1e3 * np.sqrt(np.mean(a)), 1e3 * np.sqrt(np.mean(b)), np.sqrt(np.mean(a) / np.mean(b))))
