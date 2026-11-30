"""Observation terms over a sequence of frames.

A state is ``x (B, L, C, H, W)``: ``L`` hourly frames. Every observation term of
:mod:`sda.obs` acts on ONE frame, and its ``apply`` is affine in the state. So
a term that sees a time mean of frames is the same term applied to the
weighted mean of the frames, with the weighted mean of their climatologies:

    SeqTerm.apply(x) = ObsTerm.apply(sum_l w_l x[:, l]),   sum_l w_l = 1

One class therefore covers the products of the store. The YAML of
:mod:`sda.obs` gains one key per term:

    time: each        # default. One term per frame: the product is a snapshot
                      # on the base cadence (sst_sat, ssha_swot, truth-sourced)
    time: day_mean    # one term per UTC day of the sequence: the product is the
                      # mean of that day's 24 frames (ssha_aviso, sst_radiometer,
                      # sss_cmems; stamped 12:00). Used when at least
                      # `min_day_frames` (default 12) of the day are present
    time: span_mean   # one term over all frames: a product whose averaging
                      # period is longer than the sequence (weekly sss_sat)
    detide: true      # `each` only: subtract the tide (full - tide-free SSH of
                      # the same hour, defaults.tide_vars) from the store frame
    thin: auto        # blur terms: keep one pixel per blur sigma (or `thin: <px>`),
                      # because a blurred field has about one independent value
                      # per sigma^2 and the likelihood counts pixels as independent

Nothing here reads a store: :func:`plan_seq_terms` says which frames and which
product time each term needs, the caller (``sda.case_video``) supplies the
product frames, and :func:`sda.obs.build_terms` (unchanged) builds each term.

    python -m sda.obs_video --selftest
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from sda import obs as O

TIME_MODES = ("each", "day_mean", "span_mean")
DAY = 86400.0


# ---------------------------------------------------------------------------
# which frames, which product
# ---------------------------------------------------------------------------
@dataclass
class TermPlan:
    """One term to build: its YAML entry, frame weights, and the product time."""
    cfg: dict
    weights: np.ndarray               # (L,) float64, sums to 1
    t_product: float                  # unix time the store product should carry
    match: str                        # "exact" (same stamp) or "nearest"
    label: str                        # unique within a sequence, e.g. "sst_sat@07"
    frame: int = -1                   # the frame for `each`, -1 for a mean

    @property
    def name(self) -> str:
        return self.cfg["name"]


def plan_seq_terms(term_cfgs: list[dict], t_unix, *, min_day_frames: int = 12
                   ) -> list[TermPlan]:
    """Expand YAML terms over the frames at ``t_unix (L,)`` (see module docstring)."""
    t = np.asarray(t_unix, dtype=np.float64)
    n = t.size
    out: list[TermPlan] = []
    for cfg in term_cfgs:
        mode = cfg.get("time", "each")
        if mode not in TIME_MODES:
            raise ValueError(f"term {cfg['name']}: time must be one of {TIME_MODES}, got {mode!r}")
        if cfg.get("detide") and mode != "each":
            raise ValueError(f"term {cfg['name']}: detide needs time: each (a mean over a "
                             "day has no tide to remove)")
        if mode == "each":
            for i in range(n):
                w = np.zeros(n)
                w[i] = 1.0
                out.append(TermPlan(cfg, w, float(t[i]), "exact", f"{cfg['name']}@{i:02d}", i))
        elif mode == "day_mean":
            day = np.floor(t / DAY).astype(np.int64)
            for d in np.unique(day):
                sel = day == d
                if int(sel.sum()) < int(cfg.get("min_day_frames", min_day_frames)):
                    continue
                w = sel / float(sel.sum())
                out.append(TermPlan(cfg, w, float(d) * DAY + DAY / 2, "exact",
                                    f"{cfg['name']}@day{int(d)}"))
        else:
            out.append(TermPlan(cfg, np.full(n, 1.0 / n), float(t.mean()), "nearest",
                                f"{cfg['name']}@span"))
    return out


def detide_frame(frame, ssh_full, ssh_nt):
    """A store SSH product minus the tide of that hour (``full - tide-free``)."""
    return np.asarray(frame, np.float64) - (np.asarray(ssh_full, np.float64)
                                            - np.asarray(ssh_nt, np.float64))


# ---------------------------------------------------------------------------
# climatology along the sequence
# ---------------------------------------------------------------------------
def frame_clim(clim_first: torch.Tensor, clim_last: torch.Tensor, n: int) -> torch.Tensor:
    """``(L, C, H, W)`` climatology, linear in time between the first and last
    frame. The static channels do not move at all and the monthly ones (sst,
    sss) by less than 0.01 sigma in a day, so two fields describe a sequence."""
    if n == 1:
        return clim_first[None]
    a = torch.linspace(0.0, 1.0, n, device=clim_first.device).view(n, 1, 1, 1)
    return clim_first[None] * (1.0 - a) + clim_last[None] * a


# ---------------------------------------------------------------------------
# a term over frames
# ---------------------------------------------------------------------------
@dataclass
class SeqTerm:
    term: O.ObsTerm
    weights: torch.Tensor             # (L,) sums to 1
    ctx: O.ObsContext                 # clim = weighted mean of the frames' fields
    label: str
    frame: int = -1
    _idx: torch.Tensor | None = field(default=None, repr=False)

    def __post_init__(self):
        self._idx = torch.nonzero(self.weights, as_tuple=False).flatten()

    @property
    def name(self) -> str:
        return self.term.name

    @property
    def n(self) -> int:
        return self.term.n

    def state(self, x_hat: torch.Tensor) -> torch.Tensor:
        """``(B, L, C, H, W) -> (B, C, H, W)``: the frame, or the mean of frames."""
        if self._idx.numel() == 1:
            return x_hat[:, int(self._idx[0])]
        w = self.weights[self._idx].to(x_hat.dtype).view(1, -1, 1, 1, 1)
        return (x_hat[:, self._idx] * w).sum(dim=1)

    def apply(self, x_hat: torch.Tensor) -> torch.Tensor:
        return self.term.apply(self.state(x_hat), self.ctx)


def seq_context(ocean: torch.Tensor, clim_seq: torch.Tensor, std: torch.Tensor, is_log,
                dx_km: float, target: list, weights: torch.Tensor) -> O.ObsContext:
    w = weights.to(clim_seq.dtype).view(-1, 1, 1, 1)
    return O.ObsContext(ocean=ocean, clim=(clim_seq * w).sum(dim=0), std=std,
                        is_log=list(is_log), dx_km=float(dx_km), target=list(target))


_THIN_VAR = "__thin_lattice__"


def thin_lattice(hw, step: int, border: int) -> np.ndarray:
    """``(H, W)`` bool lattice of spacing ``step`` inside the rim of ``border`` px."""
    h, w = hw
    m = np.zeros((h, w), dtype=bool)
    step = max(int(step), 1)
    m[border + step // 2:h - border:step, border + step // 2:w - border:step] = True
    return m


def _thinned(cfg: dict, frames: dict, defaults: dict, hw, dx_km: float):
    """``thin: auto | <px>`` on a blur term: keep one pixel per blur sigma.

    A field blurred at sigma holds about one independent value per sigma^2, and
    the Gaussian likelihood treats every pixel as independent: 34,000 pixels of
    a 65 km product would weigh like 34,000 measurements where there are about
    25. The lattice goes in as a `store_finite` mask, so `sda.obs.build_terms`
    computes y, the demeaning and the operator on the thinned set consistently.
    """
    if cfg["kind"] != "blur" or (cfg.get("mask") or {}).get("source", "full") != "full":
        raise ValueError(f"term {cfg['name']}: thin needs kind: blur with mask: full")
    spx = O._sigma_px(cfg, dx_km)
    step = max(1, int(round(spx))) if cfg["thin"] == "auto" else int(cfg["thin"])
    b = cfg.get("border_px", defaults.get("border_px", "auto"))
    border = int(np.ceil(spx)) if b == "auto" else int(b)
    frames = dict(frames)
    frames[_THIN_VAR] = np.where(thin_lattice(hw, step, border), 1.0, np.nan)
    return dict(cfg, mask={"source": "store_finite", "var": _THIN_VAR}), frames


def build_seq_terms(plans: list[TermPlan], defaults: dict, *, ocean: torch.Tensor,
                    clim_seq: torch.Tensor, std: torch.Tensor, is_log, dx_km: float,
                    target: list, truth_norm: torch.Tensor,
                    frames_for: Callable[[TermPlan], dict],
                    rng: np.random.Generator) -> list[SeqTerm]:
    """Instantiate every planned term with :func:`sda.obs.build_terms`.

    ``truth_norm (L, C, H, W)`` normalised; ``clim_seq (L, C, H, W)``;
    ``frames_for(plan)`` returns the ``{store var: (H, W) physical frame}`` the
    term reads (cropped; ``None`` or a missing key = no product). Terms that
    end up with no pixel are kept, inert, so the list has a fixed layout.
    """
    out = []
    for p in plans:
        w = torch.from_numpy(p.weights).float().to(ocean.device)
        ctx = seq_context(ocean, clim_seq, std, is_log, dx_km, target, w)
        tw = (truth_norm.to(ocean.device) * w.view(-1, 1, 1, 1)).sum(dim=0)
        cfg, frames = p.cfg, dict(frames_for(p) or {})
        if cfg.get("thin"):
            cfg, frames = _thinned(cfg, frames, defaults, tuple(ocean.shape), dx_km)
        (term,) = O.build_terms([cfg], defaults, ctx, tw, frames, rng)
        out.append(SeqTerm(term=term, weights=w, ctx=ctx, label=p.label, frame=p.frame))
    return out


def build_seq_operator(seq_terms: list[SeqTerm]):
    """``A: x_hat (B, L, C, H, W) -> (B, N)``, the layout of :func:`concat_seq_y`."""
    active = [s for s in seq_terms if s.n > 0]

    def A(x_hat: torch.Tensor) -> torch.Tensor:
        if not active:
            return x_hat.new_zeros(x_hat.shape[0], 0)
        return torch.cat([s.apply(x_hat) for s in active], dim=1)

    return A


def concat_seq_y(seq_terms: list[SeqTerm], batch: int, device):
    """``(y (B, N), std (N,), gamma (N,))`` (:func:`sda.obs.concat_y` on the terms)."""
    return O.concat_y([s.term for s in seq_terms], batch, device)


def overlap_sums(seq_terms: list[SeqTerm], shape, device) -> torch.Tensor:
    """``g (N,)`` in the layout of :func:`concat_seq_y`: ``g_i = sum_j a_i . a_j``
    over the observations ``j`` of the same term, ``a_i`` the row of the linear
    part of ``A`` for observation ``i``. ``shape`` is ``(L, C, H, W)``.

    Why. The guidance variance ``std^2 + gamma sigma^2`` stands in for
    ``std^2 + diag(A Cov(x | x_sigma) A^T)``. With ``Cov <= sigma^2 I`` that
    diagonal is at most ``sigma^2 ||a_i||^2``: 1 for a pixel of one frame, 3e-6
    for a daily mean blurred at 65 km. A scalar ``gamma`` then under-weights an
    averaged observation by orders of magnitude (members miss it by 8 to 12
    error stds on the real experts, 10 to 20 on a Gaussian toy where the exact
    variance gives 1 to 2). ``||a_i||^2`` alone is too small when rows overlap:
    the largest gain of the term is set by the largest eigenvalue of ``A A^T``,
    which the row sum ``g_i`` bounds (Gershgorin). So ``gamma_i = gamma min(1,
    g_i)`` leaves a pointwise term as it was (``g = 1``) and gives every term
    the same bound on its gain, ``1 / gamma``.

    One backward and one forward of the operator per term: ``g = J (J^T 1)``,
    exact because the rows are non-negative (blur kernels and frame weights).
    A term's own demeaning is left out (it would make ``J^T 1`` zero)."""
    import dataclasses
    out = []
    for s in seq_terms:
        if s.n == 0:
            continue
        t0 = dataclasses.replace(s.term, demean=False) if s.term.demean else s.term
        s0 = SeqTerm(t0, s.weights, s.ctx, s.label, s.frame)
        with torch.enable_grad():
            x = torch.zeros((1, *shape), device=device, requires_grad=True)
            a0 = s0.apply(x)
            (v,) = torch.autograd.grad(a0.sum(), x)
        with torch.no_grad():
            out.append((s0.apply(v) - a0.detach())[0].abs().float())
    if not out:
        return torch.zeros(0, device=device)
    return torch.cat(out)


def pointwise_cover(seq_terms: list[SeqTerm], shape, device) -> torch.Tensor:
    """``f (N,)`` in the layout of :func:`concat_seq_y`: the share of an averaged
    observation's footprint (its row, by weight) that pointwise terms observe on
    the same channel; 0 for the pointwise terms themselves.

    Why. Where hourly pixels already observe a field, they alone reach the gain
    bound ``1 / gamma``; an averaged term on the same field adds its own gain in
    the direction "smooth, constant through the day". With the hourly
    temperature covering 88 % of the pixel-frames and the daily temperature on
    top, the sum passed the bound and the sampler diverged (validation sequence
    4). The averaged row therefore gets the share that is left:
    ``gamma_i = gamma min(1, C g_i / (1 - f_i))``."""
    cover = torch.zeros(shape, device=device)
    for s in seq_terms:
        if s.n and s.term.kind == "pointwise":
            for t in s._idx.tolist():
                cover[t, s.term.channel][s.term.mask] = 1.0
    ones = torch.ones((1, *shape), device=device)
    zero = torch.zeros((1, *shape), device=device)
    import dataclasses
    out = []
    with torch.no_grad():
        for s in seq_terms:
            if s.n == 0:
                continue
            if s.term.kind == "pointwise":
                out.append(torch.zeros(s.n, device=device))
                continue
            t0 = dataclasses.replace(s.term, demean=False) if s.term.demean else s.term
            s0 = SeqTerm(t0, s.weights, s.ctx, s.label, s.frame)
            a0 = s0.apply(zero)
            num = (s0.apply(cover[None]) - a0)[0]
            den = (s0.apply(ones) - a0)[0]
            out.append((num / den.clamp_min(1e-12)).clamp(0.0, 1.0).float())
    if not out:
        return torch.zeros(0, device=device)
    return torch.cat(out)


def describe(seq_terms: list[SeqTerm], hw) -> str:
    """One line per YAML term: how many instances carry data, and how many pixels."""
    rows, npx = [], hw[0] * hw[1]
    by: dict = {}
    for s in seq_terms:
        by.setdefault(s.name, []).append(s)
    for name, lst in by.items():
        t = lst[0].term
        live = [s for s in lst if s.n > 0]
        tot = sum(s.n for s in live)
        rows.append(f"    {name:<12s} {t.var:<7s} {t.kind:<9s} {len(live):>3d}/{len(lst):<3d} "
                    f"instances  n={tot:>8d} ({100.0 * tot / max(npx * len(lst), 1):5.1f}% of "
                    f"pixel-instances)  std_norm={t.std_norm:.3g} gamma={t.gamma:.3g}"
                    + (f" sigma_px={t.sigma_px:.1f}" if t.kind == "blur" else "")
                    + (" demean" if t.demean else "") + (" anomaly" if t.anomaly else "")
                    + f"  y<-{t.y_source}")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def _selftest() -> int:
    torch.manual_seed(0)
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    print("[sda.obs_video] selftest")
    L, c, h, w = 24, 3, 40, 48
    target = ["ssh_nt", "sst", "sss"]
    ocean_np = np.ones((h, w), dtype=bool)
    ocean_np[:4] = False
    ocean = torch.from_numpy(ocean_np)
    std = torch.tensor([0.26, 0.73, 0.06])
    c0 = torch.randn(c, h, w) * 0.3
    c1 = c0.clone()
    c1[1] += 0.05                                   # sst climatology drifts over the day
    clim = frame_clim(c0, c1, L)
    t0 = 1496275200.0                               # 2017-06-01 00:00 UTC
    t_unix = t0 + 3600.0 * np.arange(L)
    truth = torch.randn(L, c, h, w)
    truth[:, :, ~ocean] = 0.0

    # 1. time logic
    cfgs = [
        {"name": "sst_sat", "var": "sst", "kind": "pointwise", "noise_std": 0.05,
         "y_source": "store:sst_sat", "mask": {"source": "store_finite", "var": "sst_sat"}},
        {"name": "ssh_swot", "var": "ssh_nt", "kind": "pointwise", "demean": True,
         "anomaly": True, "detide": True, "noise_std": 0.05, "y_source": "store:ssha_swot",
         "mask": {"source": "store_finite", "var": "ssha_swot"}},
        {"name": "sst_l4", "var": "sst", "kind": "blur", "sigma_km": 6.0, "noise_std": 0.03,
         "time": "day_mean", "mask": {"source": "full"}},
        {"name": "ssh_aviso", "var": "ssh_nt", "kind": "blur", "sigma_km": 12.0,
         "demean": True, "anomaly": True, "noise_std": 0.03, "time": "day_mean",
         "mask": {"source": "full"}},
        {"name": "sss_week", "var": "sss", "kind": "blur", "sigma_km": 8.0, "noise_std": 0.03,
         "time": "span_mean", "mask": {"source": "full"}},
    ]
    plans = plan_seq_terms(cfgs, t_unix)
    names = [p.name for p in plans]
    check(names.count("sst_sat") == L and names.count("ssh_swot") == L
          and names.count("sst_l4") == 1 and names.count("sss_week") == 1,
          "each -> one term per frame; a UTC-aligned 24 h sequence has one day_mean term")
    day = [p for p in plans if p.name == "sst_l4"][0]
    check(np.allclose(day.weights, 1.0 / L) and day.t_product == t0 + 43200.0
          and day.match == "exact", "day_mean: uniform over the day, product stamped 12:00")
    shifted = plan_seq_terms(cfgs[2:3], t_unix + 6 * 3600.0)
    check(len(shifted) == 1 and abs(shifted[0].weights.sum() - 1.0) < 1e-12
          and int((shifted[0].weights > 0).sum()) == 18,
          "a sequence starting at 06:00 keeps the day it holds 18 h of and drops the 6 h one")
    two = plan_seq_terms(cfgs[2:3], t0 + 3600.0 * np.arange(48))
    check(len(two) == 2 and two[1].t_product == t0 + DAY + 43200.0, "48 h -> two daily terms")
    try:
        plan_seq_terms([dict(cfgs[2], detide=True)], t_unix)
        check(False, "detide on a daily mean is refused")
    except ValueError:
        check(True, "detide on a daily mean is refused")

    # 2. build: store frames for two hours of sst_sat and one swath, truth-sourced means
    rng = np.random.default_rng(3)
    phys = lambda l, ch: (truth[l, ch] * std[ch] + clim[l, ch]).numpy()
    tide = 0.3 + 0.02 * np.linspace(-1, 1, w)[None, :].repeat(h, 0)   # near-uniform tide
    swath = np.zeros((h, w), bool)
    swath[:, 10:18] = True

    def frames_for(p):
        if p.name == "sst_sat" and p.frame in (3, 7):
            f = phys(p.frame, 1).copy()
            f[:, : w // 2] = np.nan                                # clouds
            return {"sst_sat": f}
        if p.name == "ssh_swot" and p.frame == 9:
            # the product: SSH anomaly INCLUDING the tide, on its own reference level
            raw = (truth[9, 0] * std[0]).numpy() + tide + 0.41
            raw = np.where(swath, raw, np.nan)
            return {"ssha_swot": detide_frame(raw, tide + 1.0, np.full((h, w), 1.0))}
        return {}
    defaults = {"gamma": 0.1, "border_px": 2}
    terms = build_seq_terms(plans, defaults, ocean=ocean, clim_seq=clim, std=std,
                            is_log=[False] * c, dx_km=1.818, target=target,
                            truth_norm=truth, frames_for=frames_for, rng=rng)
    live = [s.label for s in terms if s.n > 0]
    check(live == ["sst_sat@03", "sst_sat@07", "ssh_swot@09", "sst_l4@day17318",
                   "ssh_aviso@day17318", "sss_week@span"], f"frames without a product are inert ({len(live)} live of {len(terms)})")

    # 3. y == A(truth) for every term (no noise: store terms; truth terms rebuilt quiet)
    quiet = build_seq_terms(plans, defaults, ocean=ocean, clim_seq=clim, std=std,
                            is_log=[False] * c, dx_km=1.818, target=target,
                            truth_norm=truth,
                            frames_for=frames_for, rng=np.random.default_rng(3))
    for s in quiet:
        if s.term.y_source == "truth" and s.n:
            s.term.y_norm = s.apply(truth[None])[0]
    A = build_seq_operator(quiet)
    y, sd_, gam = concat_seq_y(quiet, 1, "cpu")
    res = (y[0] - A(truth[None])[0]).abs().max()
    check(float(res) < 1e-4 and y.shape[1] == sum(s.n for s in quiet) == sd_.numel(),
          f"store-sourced y equals A(truth) (max diff {float(res):.1e}); the de-tided swath "
          "with its own reference level is matched by the demeaned operator")

    # 4. the mean-of-frames identity, with a climatology that moves in time
    sst_l4 = [s for s in terms if s.name == "sst_l4"][0]
    per_frame = []
    for l in range(L):
        one = torch.zeros(L)
        one[l] = 1.0
        ctx_l = seq_context(ocean, clim, std, [False] * c, 1.818, target, one)
        per_frame.append(sst_l4.term.apply(truth[l][None], ctx_l))
    lhs = sst_l4.apply(truth[None])
    rhs = torch.stack(per_frame).mean(0)
    check(float((lhs - rhs).abs().max()) < 1e-5,
          "a day_mean term on the sequence == the mean of the term applied frame by frame")
    aviso = [s for s in terms if s.name == "ssh_aviso"][0]
    xb = truth.clone()
    xb[:, 0] += torch.linspace(-2, 2, L).view(L, 1, 1)             # zero-mean tide-like offset
    check(float((aviso.apply(truth[None]) - aviso.apply(xb[None])).abs().max()) < 1e-4,
          "a daily-mean term ignores an offset that averages to zero over the day")

    # 5. adjoint by autograd on the whole sequence, and no gradient on land
    A = build_seq_operator(terms)
    x = torch.randn(2, L, c, h, w, requires_grad=True)
    ax = A(x)
    v = torch.randn_like(ax)
    (atv,) = torch.autograd.grad((ax * v).sum(), x)
    x2 = torch.randn(2, L, c, h, w)
    lhs = float((A(x2) * v).sum()) - float((A(torch.zeros_like(x2)) * v).sum())
    rhs = float((x2 * atv).sum())
    check(abs(lhs - rhs) < 1e-3 * max(1.0, abs(rhs)),
          f"adjoint via autograd: {lhs:.4f} vs {rhs:.4f}")
    check(float(atv[..., ~ocean].abs().max()) == 0.0, "land receives no gradient")
    g_frames = atv.abs().sum(dim=(0, 2, 3, 4))
    check(bool((g_frames > 0).all()) and float(atv[:, 5, 0].abs().max()) > 0
          and float(atv[:, 5, 1].abs().max()) > 0,
          "daily-mean terms reach every frame of the sequence")
    only = build_seq_operator([s for s in terms if s.label == "ssh_swot@09"])
    (g9,) = torch.autograd.grad(only(x).sum() * 0 + (only(x) ** 2).sum(), x)
    check(float(g9[:, [i for i in range(L) if i != 9]].abs().max()) == 0.0
          and float(g9[:, 9, 0].abs().max()) > 0,
          "a snapshot term touches its own frame only (the prior must carry it further)")

    # 5b. thin: one pixel per sigma, y and the demeaning stay consistent
    thin_cfg = dict(cfgs[3], thin="auto", border_px="auto")       # ssh_aviso, sigma 6.6 px
    tp = plan_seq_terms([thin_cfg], t_unix)
    full_t = build_seq_terms(plan_seq_terms([dict(cfgs[3], border_px="auto")], t_unix),
                             defaults, ocean=ocean, clim_seq=clim, std=std,
                             is_log=[False] * c, dx_km=1.818, target=target, truth_norm=truth,
                             frames_for=lambda p: {}, rng=np.random.default_rng(0))[0]
    thin_t = build_seq_terms(tp, defaults, ocean=ocean, clim_seq=clim, std=std,
                             is_log=[False] * c, dx_km=1.818, target=target, truth_norm=truth,
                             frames_for=lambda p: {}, rng=np.random.default_rng(0))[0]
    thin_t.term.y_norm = thin_t.apply(truth[None])[0]             # drop the added noise
    ys, xs = np.nonzero(thin_t.term.mask.numpy())
    check(0 < thin_t.n < full_t.n / 20 and set(np.diff(np.unique(ys))) == {7}
          and set(np.diff(np.unique(xs))) == {7} and ys.min() >= 7 and xs.min() >= 7,
          f"thin: auto keeps a 7 px lattice inside the rim ({thin_t.n} of {full_t.n} pixels)")
    xo = truth.clone()
    xo[:, 0] += 1.7
    check(float((thin_t.apply(xo[None]) - thin_t.apply(truth[None])).abs().max()) < 1e-4
          and float((thin_t.term.y_norm - thin_t.apply(truth[None])[0]).abs().max()) < 1e-6,
          "the thinned term demeans over its own pixels on both sides")

    # 6. frame_clim end points
    check(torch.equal(clim[0], c0) and torch.allclose(clim[-1], c1)
          and torch.allclose(clim[:, 0], c0[0].expand(L, -1, -1)),
          "frame_clim: exact at both ends, static channels do not move")
    print(describe(terms, (h, w)))
    print(f"[sda.obs_video] {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(_selftest())
    ap.error("nothing to do; pass --selftest")
