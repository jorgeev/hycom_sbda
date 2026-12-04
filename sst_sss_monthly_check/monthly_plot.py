"""Per-month cross-channel correlation figure. Reads monthly_corr.npz (from
monthly_compute.py) and the eval samples file for the exact eval-figure masks."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, ".")
from eval import kernels as K
from eval.diagnostics import Samples
here = sys.argv[1]
d = np.load(f"{here}/monthly_corr.npz", allow_pickle=True)
V = [str(v) for v in d["vars"]]
S = Samples("aws_runs/runs/prior_gulfstream_256_anneal_ft_hisig/checkpoints/eval_step1260000/samples_256.npz")
c_eval = K.corr_matrix(S.real_a, S.real_mask, seed=2)
c_gen = K.corr_matrix(S.gen_a, S.stat_mask, seed=2)
print("eval-figure reproduction: real sst-sss %.2f, gen %.2f" % (c_eval[1, 2], c_gen[1, 2]))
MON = ["2017-01", "2017-02", "2017-03", "2017-04", "2017-05", "2017-06"]
LAB = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig = plt.figure(figsize=(17, 13.2))
gs = fig.add_gridspec(3, 8, height_ratios=[1, 1, 0.95], hspace=0.42, wspace=1.1,
                      left=0.045, right=0.93, top=0.90, bottom=0.06)
panels = [(d[f"corr_{m}"], f"real, {l} 2017 (train)" if l not in ("May", "Jun") else
           (f"real, May 2017 (train to 26 May)" if l == "May" else "real, Jun 2017 (validation)"))
          for m, l in zip(MON, LAB)]
panels += [(c_eval, "real, as in the eval figure\n(validation patches, 26 May - 1 Jul)"),
           (c_gen, "generated\n(hisig, step 1,260,000)")]
for k, (mat, ttl) in enumerate(panels):
    ax = fig.add_subplot(gs[k // 4, 2 * (k % 4):2 * (k % 4) + 2])
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(7)); ax.set_xticklabels(V, rotation=45, fontsize=7.5)
    ax.set_yticks(range(7)); ax.set_yticklabels(V, fontsize=7.5)
    ax.tick_params(length=0)
    ax.set_title(ttl, fontsize=10, color=INK, fontweight="bold" if k >= 6 else "normal")
    for a in range(7):
        for b in range(7):
            hot = (a, b) in ((1, 2), (2, 1))
            ax.text(b, a, f"{mat[a, b]:.2f}", ha="center", va="center",
                    fontsize=8.5 if hot else 6.5, fontweight="bold" if hot else "normal",
                    color="white" if abs(mat[a, b]) > 0.55 else INK)
    for (a, b) in ((1, 2), (2, 1)):
        ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec=INK, lw=1.8))
cax = fig.add_axes([0.945, 0.43, 0.009, 0.44])
cb = fig.colorbar(im, cax=cax); cb.set_label("correlation", color=INK2); cb.outline.set_visible(False)

# --- bottom left: per-patch sst-sss correlation by month
ax = fig.add_subplot(gs[2, 0:4])
data = [d[f"patch_{m}"] for m in MON] + [d["patch_gen"]]
pos = list(range(6)) + [7]
cols = [BLUE] * 6 + [ORANGE]
bp = ax.boxplot(data, positions=pos, widths=0.5, whis=(10, 90), showfliers=False, patch_artist=True,
                medianprops=dict(color="white", lw=2), whiskerprops=dict(color=INK2, lw=1),
                capprops=dict(color=INK2, lw=1))
for b, col in zip(bp["boxes"], cols):
    b.set(facecolor=col, edgecolor="none")
for p, x in zip(pos, data):
    ax.text(p + 0.33, np.median(x), f"{np.median(x):.2f}", va="center", fontsize=9, color=INK)
ax.axhline(0, color="#b5b5b5", lw=1)
ax.axvline(6, color=GRID, lw=1)
ax.set_xticks(pos); ax.set_xticklabels(LAB + ["generated"])
ax.set_xlim(-0.6, 7.9); ax.set_ylim(-0.75, 1.0)
ax.set_ylabel("sst-sss correlation inside one 256x256 patch")
ax.set_title("Per-patch sst-sss correlation: real by month (blue) vs generated (orange)", fontsize=10, loc="left")
ax.text(-0.5, -0.68, "box = quartiles, white line = median (labelled), whiskers = 10th-90th percentile", fontsize=8, color=INK2)
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)

# --- bottom right: pooled correlation by month, three pairs
ax = fig.add_subplot(gs[2, 4:8])
pairs = [((1, 2), "sst-sss", BLUE), ((5, 6), "tau_x-tau_y", ORANGE), ((0, 1), "ssh-sst", AQUA)]
for (a, b), name, col in pairs:
    y = [d[f"corr_{m}"][a, b] for m in MON]
    ax.plot(range(6), y, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5)
    ax.plot([6.75, 7.25], [c_gen[a, b]] * 2, color=col, lw=3, solid_capstyle="round")
    dy = {"ssh-sst": 0.035, "tau_x-tau_y": -0.035}.get(name, 0.0)   # these two sit 0.02 apart
    ax.text(7.33, c_gen[a, b] + dy, f"{c_gen[a, b]:.2f}", va="center", fontsize=9, color=INK)
    ax.text(6.68, c_gen[a, b] + dy, name, va="center", ha="right", fontsize=8, color=INK2)
    ax.text(5.12, y[-1], f"{y[-1]:.2f}", va="center", fontsize=9, color=INK)
    ax.text(-0.12, y[0], f"{y[0]:.2f}", va="center", ha="right", fontsize=9, color=INK)
ax.axhline(0, color="#b5b5b5", lw=1); ax.axvline(5.95, color=GRID, lw=1)
ax.set_xticks(list(range(6)) + [7]); ax.set_xticklabels(LAB + ["generated"])
ax.set_xlim(-0.7, 7.9); ax.set_ylim(-0.1, 1.0)
ax.set_ylabel("pooled pixel correlation (real, by month)")
ax.set_title("Pooled correlation by month for three channel pairs; bars at right = generated", fontsize=10, loc="left")
ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)

fig.suptitle("Cross-channel correlation by month -- gulfstream 2017, anomaly space of prior_gulfstream_256_anneal_ft_hisig\n"
             "The real sst-sss coupling weakens from winter to June; the generated value matches the training months, not the June validation window",
             fontsize=12, color=INK, y=0.975)
fig.text(0.045, 0.012, "Real monthly matrices: every 8th hour, full frame, pixels weighted by the eval's stride-64 256-tile coverage. "
         "Train split = 1 Jan - 26 May 14:00, validation = 26 May - 1 Jul. Outlined cells = sst-sss.", fontsize=8, color=INK2)
fig.savefig(f"{here}/fig_monthly_crosschannel.png", dpi=140, facecolor="white")
