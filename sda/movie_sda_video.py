"""Hour-by-hour animations of an assimilated sequence.

    python -m sda.movie_sda_video --samples <guided.npz> --out <dir> \
        [--kind fields|vel|tide|all] [--sequences 0,1] [--fps 4]

Three kinds of movie, one file per sequence:

``fields``  ``movie_seq<i>.mp4``. Columns: the channels of ``--vars`` as
            normalised anomalies. Rows: truth, ensemble mean, member 0, spread.
``vel``     ``movie_vel_seq<i>.mp4``. Columns: uag, vag (anomaly, m/s) and the
            speed of the full ageostrophic velocity (anomaly + climatology,
            m/s; the mean row shows the speed of the ensemble-mean vector, the
            spread row the std of the members' speeds). Same rows.
``tide``    ``movie_ssh_tide_seq<i>.mp4``. Columns: ssh_nt (anomaly, m), the
            tide (m), and their sum. Rows: truth, ensemble mean, member 0. The
            tide is ``ssh - ssh_nt`` of the store at the frames' hours on the
            sequence's crop; it is deterministic, so it is the same field in
            every row and the spread is that of ssh_nt. It is cached in
            ``<out>/tide_seq<i>.npz`` together with the check that the store's
            ssh_nt reproduces the case truth.

Every panel has a colourbar; the diverging scales are symmetric and fixed over
the sequence. The title gives the hour and marks the hours of the SWOT passes.
Reading the store needs the climatology cache the case was built with
(``--cache-dir`` or ``$CACHE_DIR``) only through the config; the fields
themselves come from the samples file. Writes ``.mp4`` (ffmpeg) or ``.gif``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

KINDS = ("fields", "vel", "tide")
STEM = {"fields": "movie_seq", "vel": "movie_vel_seq", "tide": "movie_ssh_tide_seq"}


@dataclasses.dataclass
class Panel:
    data: np.ndarray            # (L, H, W)
    cmap: str
    vmin: float
    vmax: float


def _json(z, key):
    v = z[key]
    return json.loads(str(v)) if v.ndim == 0 else [str(s) for s in v]


def _p99(a: np.ndarray, mask: np.ndarray) -> float:
    v = float(np.nanpercentile(np.abs(a[..., mask]), 99))
    return v if v > 0 else 1.0


def _div(a, v):
    return Panel(a, "RdBu_r", -v, v)


def frame_clim(first: np.ndarray, last: np.ndarray, n: int) -> np.ndarray:
    """Climatology per frame, linear between the first and the last frame
    (what ``sda.obs_video.frame_clim`` does): ``(n,) + first.shape``."""
    w = (np.arange(n, dtype=np.float32) / max(n - 1, 1)).reshape((n,) + (1,) * first.ndim)
    return (1.0 - w) * first[None] + w * last[None]


# ---------------------------------------------------------------------------
# the tide, from the store
# ---------------------------------------------------------------------------
class TideSource:
    """``ssh - ssh_nt`` of the store on a sequence's crop, cached per sequence."""

    def __init__(self, z, out_dir: str, obs_dataset: str, cache_dir: str | None):
        self.z, self.out, self.obs_dataset, self.cache_dir = z, out_dir, obs_dataset, cache_dir
        self._reader = None

    def reader(self):
        if self._reader is None:
            from diffusion.dataset_spec import resolve_spec
            from diffusion.sample import config_from_ckpt
            from sda.case_video import StoreReader
            cfg = config_from_ckpt(json.loads(str(self.z["config_large"])))
            if self.cache_dir:
                for k in ("clim_cache", "norm_cache"):
                    setattr(cfg, k, os.path.join(self.cache_dir,
                                                 os.path.basename(getattr(cfg, k))))
            spec = resolve_spec(dataclasses.replace(cfg, dataset=self.obs_dataset))
            self._reader = StoreReader(spec, keep=8)
        return self._reader

    def get(self, i: int) -> np.ndarray:
        """``(L, H, W)`` tide in metres for sequence ``i``."""
        z = self.z
        start, (y0, x0) = int(z["starts"][i]), (int(v) for v in z["pos"][i])
        t_unix = np.asarray(z["time_unix"][i], dtype=np.float64)
        path = os.path.join(self.out, f"tide_seq{i}.npz")
        if os.path.exists(path):
            c = np.load(path)
            if (int(c["start"]) == start and c["pos"].tolist() == [y0, x0]
                    and np.array_equal(c["time_unix"], t_unix)):
                return c["tide"]
        h, w = z["mask"][i].shape
        ysl, xsl = slice(y0, y0 + h), slice(x0, x0 + w)
        r = self.reader()
        ssh, nt = [], []
        for t in t_unix:
            a, b = r.at("ssh", float(t)), r.at("ssh_nt", float(t))
            if a is None or b is None:
                raise SystemExit(f"sequence {i}: the store has no ssh / ssh_nt at "
                                 f"{np.datetime64(int(t), 's')}")
            ssh.append(a[ysl, xsl].copy()); nt.append(b[ysl, xsl].copy())
        ssh, nt = np.stack(ssh), np.stack(nt)
        tide = (ssh - nt).astype(np.float32)
        # the store's ssh_nt, normalised as the case does, must be the case truth
        names = _json(z, "vars")
        ch = names.index("ssh_nt")
        mask = z["mask"][i] > 0.5
        clim = frame_clim(z["clim_first"][i][ch], z["clim_last"][i][ch], len(t_unix))
        d = ((nt - clim) / float(z["std"][ch]) - z["truth_norm"][i][:, ch])[:, mask]
        err = float(np.abs(d).max())
        pm = tide[:, mask].mean(axis=1)
        print(f"[movie] tide of sequence {i}: store ssh_nt vs case truth, max |diff| "
              f"{err:.2e} sigma (rms {float(np.sqrt((d ** 2).mean())):.2e}); patch-mean "
              f"tide {pm.min():+.3f}..{pm.max():+.3f} m, largest spatial std in a frame "
              f"{float(tide[:, mask].std(axis=1).max()):.3f} m")
        if not err < 1e-3:
            raise SystemExit(f"sequence {i}: the store crop does not reproduce the case "
                             f"truth (max |diff| {err:.3g} sigma); the tide is not trusted")
        tmp = path + ".tmp.npz"
        np.savez(tmp, tide=tide, start=start, pos=np.array([y0, x0]), time_unix=t_unix,
                 check_max_abs_sigma=err, patch_mean=pm)
        os.replace(tmp, path)
        return tide


# ---------------------------------------------------------------------------
# the panels of each kind
# ---------------------------------------------------------------------------
def panels_fields(z, i, chans, names):
    g, t = z["gen_norm"][i].astype(np.float32), z["truth_norm"][i].astype(np.float32)
    mask = z["mask"][i] > 0.5
    cols, grid = [], [[], [], [], []]
    for ch in chans:
        v = _p99(t[:, ch], mask)
        gc = g[:, :, ch]
        cols.append(f"{names[ch]} (sigma)")
        grid[0].append(_div(t[:, ch], v))
        grid[1].append(_div(gc.mean(0), v))
        grid[2].append(_div(gc[0], v))
        grid[3].append(Panel(gc.std(0, ddof=1), "viridis", 0.0, v / 2))
    return ["truth", "ensemble mean", "member 0", "spread"], cols, grid, None


def panels_vel(z, i, names):
    mask = z["mask"][i] > 0.5
    L = z["truth_norm"].shape[1]
    cu, cv = names.index("uag"), names.index("vag")
    anom, full = {}, {}
    for key, ch in (("u", cu), ("v", cv)):
        s = float(z["std"][ch])
        clim = frame_clim(z["clim_first"][i][ch], z["clim_last"][i][ch], L)
        at, ag = z["truth_norm"][i][:, ch] * s, z["gen_norm"][i][:, :, ch] * s
        anom[key] = (at.astype(np.float32), ag.astype(np.float32))
        full[key] = ((at + clim).astype(np.float32), (ag + clim[None]).astype(np.float32))
    cols = ["uag anomaly (m/s)", "vag anomaly (m/s)", "speed |(uag, vag)| (m/s)"]
    grid = [[], [], [], []]
    for key in ("u", "v"):
        t, g = anom[key]
        v = _p99(t, mask)
        grid[0].append(_div(t, v)); grid[1].append(_div(g.mean(0), v))
        grid[2].append(_div(g[0], v))
        grid[3].append(Panel(g.std(0, ddof=1), "viridis", 0.0, v / 2))
    st = np.hypot(full["u"][0], full["v"][0])
    sg = np.hypot(full["u"][1], full["v"][1])                       # (K, L, H, W)
    sm = np.hypot(full["u"][1].mean(0), full["v"][1].mean(0))
    v = _p99(st, mask)
    grid[0].append(Panel(st, "magma", 0.0, v)); grid[1].append(Panel(sm, "magma", 0.0, v))
    grid[2].append(Panel(sg[0], "magma", 0.0, v))
    grid[3].append(Panel(sg.std(0, ddof=1), "viridis", 0.0, v / 2))
    return ["truth", "ensemble mean", "member 0", "spread"], cols, grid, None


def panels_tide(z, i, names, tide):
    mask = z["mask"][i] > 0.5
    ch = names.index("ssh_nt")
    s = float(z["std"][ch])
    t = (z["truth_norm"][i][:, ch] * s).astype(np.float32)
    g = z["gen_norm"][i][:, :, ch]
    rows = [("truth", t), ("ensemble mean", (g.mean(0) * s).astype(np.float32)),
            ("member 0", (g[0] * s).astype(np.float32))]
    v_nt = _p99(t, mask)
    v_td = float(np.abs(tide[:, mask]).max()) or 1.0
    v_ssh = _p99(t + tide, mask)
    grid = [[_div(a, v_nt), _div(tide, v_td), _div(a + tide, v_ssh)] for _, a in rows]
    pm = tide[:, mask].mean(axis=1) * 100.0
    extra = lambda h: f"; patch-mean tide {pm[h]:+.1f} cm"
    cols = ["ssh_nt anomaly (m)", "tide = ssh - ssh_nt (m)", "ssh_nt anomaly + tide (m)"]
    return [r[0] for r in rows], cols, grid, extra


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def render(path, rows, cols, grid, mask, head, passes, extra=None, fps=4, dpi=110):
    nr, nc = len(rows), len(cols)
    fig, axes = plt.subplots(nr, nc, figsize=(3.7 * nc, 3.05 * nr + 0.5), squeeze=False)
    ims = []
    show = lambda p, h: np.where(mask, p.data[h], np.nan)
    for r in range(nr):
        for q in range(nc):
            ax, p = axes[r, q], grid[r][q]
            ax.set_facecolor("0.8")
            im = ax.imshow(show(p, 0), origin="lower", cmap=p.cmap, vmin=p.vmin, vmax=p.vmax)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.set_xticks([]); ax.set_yticks([])
            if q == 0:
                ax.set_ylabel(rows[r])
            if r == 0:
                ax.set_title(cols[q], fontsize=10)
            ims.append((im, p))
    title = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    def draw(h):
        for im, p in ims:
            im.set_data(show(p, h))
        tag = "  (SWOT pass)" if h in passes else ""
        title.set_text(f"{head}, hour {h:02d} UTC{tag}; passes at {passes}"
                       + (extra(h) if extra else ""))
        return [m[0] for m in ims] + [title]

    n = grid[0][0].data.shape[0]
    an = animation.FuncAnimation(fig, draw, frames=n, blit=False)
    an.save(path, writer="ffmpeg" if path.endswith(".mp4") else "pillow", fps=fps, dpi=dpi)
    plt.close(fig)
    print(f"[movie] wrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", required=True, help="guided samples npz")
    ap.add_argument("--control", default=None, help="unused (the control row was removed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", default="fields",
                    help="comma separated among fields, vel, tide; or all")
    ap.add_argument("--sequences", default="0")
    ap.add_argument("--vars", default="ssh_nt,sst,sss", help="channels of the fields movie")
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--obs-dataset", default="diffusion/datasets/gulfstream_sssv2.yaml",
                    help="dataset descriptor through which ssh and ssh_nt are read (tide)")
    ap.add_argument("--cache-dir", default=os.environ.get("CACHE_DIR"))
    args = ap.parse_args()
    kinds = list(KINDS) if args.kind == "all" else args.kind.split(",")
    if set(kinds) - set(KINDS):
        ap.error(f"--kind takes {', '.join(KINDS)} or all")
    z = np.load(args.samples, allow_pickle=True)
    names = [str(v) for v in _json(z, "vars")]
    terms = json.loads(str(z["terms"]))
    os.makedirs(args.out, exist_ok=True)
    ext = "mp4" if shutil.which("ffmpeg") else "gif"
    tides = TideSource(z, args.out, args.obs_dataset, args.cache_dir)
    for i in (int(v) for v in args.sequences.split(",")):
        mask = z["mask"][i] > 0.5
        passes = sorted({int(f) for f, k in zip(z["term_frame"][i], z["term_of"][i])
                         if k >= 0 and terms[int(k)]["name"] == "ssh_swot"})
        day = str(np.datetime64(int(z["time_unix"][i][0]), "s"))[:10]
        for kind in kinds:
            if kind == "fields":
                spec = panels_fields(z, i, [names.index(v) for v in args.vars.split(",")], names)
            elif kind == "vel":
                spec = panels_vel(z, i, names)
            else:
                spec = panels_tide(z, i, names, tides.get(i))
            rows, cols, grid, extra = spec
            render(os.path.join(args.out, f"{STEM[kind]}{i}.{ext}"), rows, cols, grid, mask,
                   f"sequence {i} ({day})", passes, extra, fps=args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
