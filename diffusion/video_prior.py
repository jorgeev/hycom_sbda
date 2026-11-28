"""The two-expert video prior as one reusable object: load, denoise, sample.

    prior = VideoPrior.load(small_run, large_run, device, cache_dir=...)
    d_fn  = prior.denoiser(ctx)                 # d_fn(x, sigma) -> D, x (B,T,C,H,W)

Everything that samples from the prior -- the unguided evaluation in
``eval/gen_video.py`` now, observation-guided sampling later -- goes through
that ``d_fn``. It is the contract :mod:`sda.vpsde` and
:class:`sda.guidance.GaussianGuidance` already use (EDM form, one sigma for the
whole batch, fp32 out), so a guidance wrapper takes it unchanged.

What this adds to :mod:`diffusion.sample_video` (which it imports, not edits):

* ``VideoPrior.denoiser(ctx, expert=...)``: ``"auto"`` switches experts on
  sigma (GenLLC4320); ``"small"`` / ``"large"`` pin one. Every call returns its
  own callable with its own ``ctx`` (``ExpertSwitch.bind`` mutates the switch),
  and with a SIGMA GUARD: above the large expert's trained range the network is
  not queried and the denoiser of a unit Gaussian prior is returned instead.
  ``sda.vpsde.vp_sample`` starts at sigma 1000, and churn pushes the first EDM
  steps past the range too.
* ``calendar_ctx``: the network's calendar and tidal-phase inputs from
  timestamps alone, with no store window behind them.
* A two-stage Heun sampler: ``plan_stages`` puts each candidate switch sigma ON
  a grid node, ``heun_segment`` integrates one stretch of the grid with one
  denoiser. Stage dispatch is by step index, so no step calls both experts, and
  the churn is capped so no call leaves an expert's trained range. The state at
  the first node (the "trunk") can be stored and continued with another small
  expert or another switch.
* ``precision_gate``: bf16 against fp32 output of the experts at chosen sigmas.

    python -m diffusion.video_prior --selftest
"""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Callable

import numpy as np
import torch

from .config import Config
from .data import _doy_angle
from .edm import karras_sigmas
from .edm_video import ExpertSwitch, VideoPrecond, heun_sampler_video
from .tides import tidal_labels

CTX_KEYS = ("cond", "labels", "sod", "doy", "lon")
_GAMMA_MAX = 2.0 ** 0.5 - 1.0


# ---------------------------------------------------------------------------
# denoiser
# ---------------------------------------------------------------------------
class VideoDenoiser:
    """``d_fn(x, sigma) -> D`` over one or two experts, with a bound ``ctx``.

    ``sigma_hi`` is the guard: for ``sigma > sigma_hi`` the networks are not
    called and ``x * sd^2 / (sd^2 + sigma^2)`` is returned, the exact denoiser
    of ``N(0, sd^2)`` data (and what the preconditioner returns for a zero
    network output). ``calls`` counts what was asked of whom.
    """

    def __init__(self, switch: ExpertSwitch, *, sigma_hi: float | None = None,
                 sigma_data: float = 1.0, expert: str = "auto"):
        self.switch = switch
        self.expert = expert
        self.sigma_hi = None if sigma_hi is None else float(sigma_hi)
        self.sigma_data = float(sigma_data)
        self.reset_calls()

    def reset_calls(self) -> None:
        self.calls = {"small": [], "large": [], "guard": []}

    def __call__(self, x: torch.Tensor, sigma) -> torch.Tensor:
        sig = torch.as_tensor(sigma, dtype=torch.float32, device=x.device)
        s0 = float(sig.reshape(-1)[0])
        if self.sigma_hi is not None and s0 > self.sigma_hi * (1.0 + 1e-6):
            self.calls["guard"].append(s0)
            sd2 = self.sigma_data ** 2
            return x * (sd2 / (sd2 + s0 ** 2))
        if self.expert == "auto":
            which = "large" if self.switch.pick(s0) is self.switch.large else "small"
        else:
            which = self.expert        # pinned: the switch holds that one network
        self.calls[which].append(s0)
        return self.switch(x, sig)

    def summary(self) -> dict:
        out = {}
        for k, v in self.calls.items():
            out[k] = {"n": len(v), "min": min(v) if v else None,
                      "max": max(v) if v else None}
        return out


# ---------------------------------------------------------------------------
# the prior
# ---------------------------------------------------------------------------
def _trained_range(cfg: Config | None) -> tuple[float | None, float | None]:
    if cfg is None or cfg.sigma_sampling != "loguniform":
        return None, None
    return float(cfg.train_sigma_min), float(cfg.train_sigma_max)


class VideoPrior:
    """Two noise-level experts (or one network) and what sampling needs of them.

    ``cfg`` is the configuration sampling follows: the large expert's when
    there are two (as in ``diffusion.sample_video``), the only one otherwise.
    """

    def __init__(self, small: VideoPrecond, large: VideoPrecond | None, cfg: Config, *,
                 cfg_small: Config | None = None, cfg_large: Config | None = None,
                 step_small: int | None = None, step_large: int | None = None,
                 sigma_divide: float | None = None, precision: str = "bf16",
                 weights: str = "ema"):
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be 'bf16' or 'fp32', got {precision!r}")
        self.small, self.large, self.cfg = small, large, cfg
        self.cfg_small = cfg_small if cfg_small is not None else cfg
        self.cfg_large = cfg_large if cfg_large is not None else (cfg if large is not None else None)
        self.step_small, self.step_large = step_small, step_large
        self.sigma_divide = float(cfg.sigma_divide if sigma_divide is None else sigma_divide)
        self.precision = precision
        self.weights = weights
        # trained sigma ranges; None when an expert was not trained on a fixed range
        self.small_lo, self.small_hi = _trained_range(self.cfg_small)
        top = self.cfg_large if large is not None else self.cfg_small
        self.large_lo, self.large_hi = _trained_range(top)

    # -- construction ---------------------------------------------------------
    @classmethod
    def load(cls, small: str, large: str | None = None, device="cpu", *,
             weights: str = "ema", cache_dir: str | None = None,
             sigma_divide: float | None = None, precision: str = "bf16",
             overrides: dict | None = None) -> "VideoPrior":
        """From run directories or ``.pt`` files. ``large=None`` = one network.

        ``cache_dir`` re-roots the climatology / norm caches: a checkpoint
        records them as they resolved on the training host (``/mnt/runs/cache``
        on AWS). ``overrides`` are set on both configs (``dataset``,
        ``zarr_path``, ``max_days`` ...).
        """
        from .sample_video import check_pair, load_expert
        net_s, cfg_s, step_s = load_expert(small, device, weights)
        if large is not None:
            net_l, cfg_l, step_l = load_expert(large, device, weights)
        else:
            net_l, cfg_l, step_l = None, None, None
        cfgs = [c for c in (cfg_s, cfg_l) if c is not None]
        for c in cfgs:
            for k, v in (overrides or {}).items():
                if v is not None:
                    setattr(c, k, v)
            if cache_dir:
                for k in ("clim_cache", "norm_cache"):
                    setattr(c, k, os.path.join(cache_dir, os.path.basename(getattr(c, k))))
        cfg = cfg_l if cfg_l is not None else cfg_s
        if cfg.norm_mode == "anomaly" and not os.path.exists(cfg.clim_cache):
            raise FileNotFoundError(
                f"climatology cache {cfg.clim_cache!r} not found. The experts were "
                "trained against one specific cache; pass cache_dir (or CACHE_DIR) "
                "pointing at it rather than letting a new one be fitted.")
        div = cfg.sigma_divide if sigma_divide is None else sigma_divide
        if cfg_l is not None:
            errors = check_pair(cfg_s, cfg_l, div, cfg.sigma_min, cfg.sigma_max)
            if errors:
                raise ValueError("the two experts are not interchangeable:\n  - "
                                 + "\n  - ".join(errors))
        return cls(net_s, net_l, cfg, cfg_small=cfg_s, cfg_large=cfg_l,
                   step_small=step_s, step_large=step_l, sigma_divide=div,
                   precision=precision, weights=weights)

    @property
    def two_experts(self) -> bool:
        return self.large is not None

    @property
    def state_shape(self) -> tuple[int, int]:
        """``(T, C)`` of the state."""
        return int(self.cfg.n_frames), len(self.cfg.target)

    def _autocast(self, precision: str | None):
        p = self.precision if precision is None else precision
        return torch.bfloat16 if p == "bf16" else None

    # -- the d_fn -------------------------------------------------------------
    def denoiser(self, ctx: dict, expert: str = "auto", *, guard: bool = True,
                 sigma_divide: float | None = None,
                 precision: str | None = None) -> VideoDenoiser:
        """``d_fn(x, sigma) -> D`` with ``ctx`` bound (batched, on the device).

        ``expert="auto"`` switches on sigma at ``sigma_divide``; ``"small"`` /
        ``"large"`` use that network at every sigma. ``guard=False`` lets the
        network be queried above its trained range.
        """
        dt = self._autocast(precision)
        div = self.sigma_divide if sigma_divide is None else float(sigma_divide)
        if expert == "auto":
            sw = ExpertSwitch(self.small, self.large, sigma_divide=div, autocast_dtype=dt)
            hi = self.large_hi
        elif expert == "small":
            sw = ExpertSwitch(self.small, None, autocast_dtype=dt)
            hi = None          # pinned on purpose: the caller owns the range
        elif expert == "large":
            if self.large is None:
                raise ValueError("this prior has a single network; use expert='small'")
            # ExpertSwitch answers with ``small`` when there is no ``large``
            sw = ExpertSwitch(self.large, None, autocast_dtype=dt)
            hi = self.large_hi
        else:
            raise ValueError(f"expert must be auto, small or large, got {expert!r}")
        sw.bind(ctx)
        return VideoDenoiser(sw, sigma_hi=hi if guard else None,
                             sigma_data=self.cfg.sigma_data, expert=expert)

    def meta(self) -> dict:
        return {"two_experts": self.two_experts, "sigma_divide": self.sigma_divide,
                "weights": self.weights, "precision": self.precision,
                "step_small": self.step_small, "step_large": self.step_large,
                "small_range": [self.small_lo, self.small_hi],
                "large_range": [self.large_lo, self.large_hi]}


# ---------------------------------------------------------------------------
# ctx builders
# ---------------------------------------------------------------------------
def calendar_ctx(cfg: Config, t_unix, lon, *, label_values=None, cond=None) -> dict:
    """Unbatched ``ctx`` for frames at ``t_unix (T,)`` on a ``lon (h, w)`` grid.

    The same numbers ``ZarrVideoDataset.window`` returns, from the timestamps
    alone: second of day, year fraction, tidal phase labels. A model with
    ``label_vars`` or per-frame conditioning channels needs those values given
    (``label_values (T, len(label_vars))``, ``cond (T, Cc, h, w)``): they are
    data, not calendar.
    """
    t = np.atleast_1d(np.asarray(t_unix, dtype=np.float64))
    lon = np.asarray(lon, dtype=np.float32)
    h, w = lon.shape
    n_lab = len(cfg.label_vars)
    if n_lab:
        if label_values is None:
            raise ValueError(f"this model has label_vars {cfg.label_vars}; pass label_values")
        lab = np.asarray(label_values, dtype=np.float32).reshape(t.size, n_lab)
    else:
        lab = np.zeros((t.size, 0), dtype=np.float32)
    phase = tidal_labels(t, cfg.tidal_labels, cfg.tidal_epoch)
    if phase.shape[1]:
        lab = np.concatenate([lab, phase], axis=1)
    n_cond = len(cfg.cond_vars) + int(bool(cfg.use_ocean_mask))
    if n_cond:
        if cond is None:
            raise ValueError("this model has per-frame conditioning channels; pass cond")
        cond = np.asarray(cond, dtype=np.float32)
        if cond.shape != (t.size, n_cond, h, w):
            raise ValueError(f"cond has shape {cond.shape}, expected {(t.size, n_cond, h, w)}")
    else:
        cond = np.zeros((t.size, 0, h, w), dtype=np.float32)
    return {
        "cond": torch.from_numpy(cond),
        "labels": torch.from_numpy(lab),
        "sod": torch.from_numpy(np.mod(t, 86400.0).astype(np.float32)),
        "doy": torch.from_numpy((_doy_angle(t) / (2.0 * np.pi)).astype(np.float32)),
        "lon": torch.from_numpy(np.ascontiguousarray(lon)),
    }


def window_ctx(item: dict) -> dict:
    """The ``ctx`` part of a ``ZarrVideoDataset.window`` item (unbatched)."""
    return {k: item[k] for k in CTX_KEYS}


def stack_ctx(ctxs: list[dict], device=None) -> dict:
    """Batch unbatched ``ctx`` dicts: one row per entry (windows may differ)."""
    out = {}
    for k in CTX_KEYS:
        v = torch.stack([torch.as_tensor(c[k]) for c in ctxs], dim=0)
        out[k] = v.to(device) if device is not None else v
    return out


def expand_ctx(ctx: dict, m: int, device=None) -> dict:
    """One unbatched ``ctx`` repeated for ``m`` members."""
    return stack_ctx([ctx] * m, device)


# ---------------------------------------------------------------------------
# two-stage Heun sampler
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class StagePlan:
    """A sigma grid with the candidate switch sigmas on nodes.

    ``sigmas`` has ``n + 1`` entries (trailing 0). ``node[v]`` is the index of
    the node snapped to sigma ``v``; ``trunk`` is the first (largest-sigma) of
    them, where a stored state can be picked up. ``gammas(k)`` gives the
    per-step churn for a switch at node index ``k``.
    """
    sigmas: torch.Tensor
    node: dict
    s_churn: float
    s_tmin: float
    s_tmax: float
    large_hi: float | None
    small_hi: float | None

    @property
    def n(self) -> int:
        return int(self.sigmas.numel()) - 1

    @property
    def trunk(self) -> int:
        return min(self.node.values()) if self.node else 0

    def index(self, sigma_divide: float) -> int:
        for v, i in self.node.items():
            if abs(v - sigma_divide) <= 1e-9 * max(1.0, abs(v)):
                return i
        raise KeyError(f"switch sigma {sigma_divide} is not a node of this plan "
                       f"(nodes: {sorted(self.node, reverse=True)})")

    def gammas(self, k: int) -> list[float]:
        """Churn per step for a switch at node ``k``: the EDM value, capped so
        ``sigma * (1 + gamma)`` stays inside the range of the expert that takes
        the step (large for steps ``< k``, small from ``k`` on)."""
        base = min(self.s_churn / self.n, _GAMMA_MAX) if self.s_churn > 0 else 0.0
        out = []
        for i in range(self.n):
            s = float(self.sigmas[i])
            g = base if (self.s_tmin <= s <= self.s_tmax) else 0.0
            hi = self.large_hi if i < k else self.small_hi
            if hi is not None and g > 0.0:
                g = max(min(g, hi / s - 1.0), 0.0)
                if g < 1e-6:        # float32 grid ends (199.99998): no token churn
                    g = 0.0
            out.append(g)
        return out


def plan_stages(num_steps: int, sigma_min: float, sigma_max: float, rho: float, *,
                nodes=(), s_churn: float = 0.0, s_tmin: float = 0.0,
                s_tmax: float = float("inf"), large_hi: float | None = None,
                small_hi: float | None = None, device=None) -> StagePlan:
    """The Karras grid, with the node nearest (in log sigma) to each value in
    ``nodes`` moved onto it. With no nodes this is ``karras_sigmas`` exactly."""
    sig = karras_sigmas(num_steps, sigma_min, sigma_max, rho, device).clone()
    node: dict = {}
    logs = sig[:-1].double().log()
    for v in sorted(set(float(x) for x in nodes), reverse=True):
        if not (sigma_min < v < sigma_max):
            raise ValueError(f"switch sigma {v} is outside ({sigma_min}, {sigma_max})")
        i = int((logs - math.log(v)).abs().argmin())
        if i == 0 or i >= num_steps - 1:
            raise ValueError(f"switch sigma {v} snaps to an end of the grid")
        if i in node.values():
            raise ValueError(f"two switch sigmas snap to grid node {i}; use more steps")
        sig[i] = v
        node[v] = i
    if not bool((sig[1:] < sig[:-1]).all()):
        raise ValueError("the snapped sigma grid is not decreasing; use more steps")
    return StagePlan(sig, node, float(s_churn), float(s_tmin), float(s_tmax),
                     large_hi, small_hi)


def plan_from_cfg(cfg: Config, prior: "VideoPrior | None" = None, *, nodes=(),
                  device=None, **over) -> StagePlan:
    """``plan_stages`` from a config's sampler block (keyword overrides win)."""
    kw = dict(num_steps=cfg.sampler_steps, sigma_min=cfg.sigma_min,
              sigma_max=cfg.sigma_max, rho=cfg.rho, s_churn=cfg.s_churn,
              s_tmin=cfg.s_tmin, s_tmax=cfg.s_tmax)
    kw.update({k: v for k, v in over.items() if v is not None})
    if prior is not None:
        kw.setdefault("large_hi", prior.large_hi)
        kw.setdefault("small_hi", prior.small_hi)
    return plan_stages(nodes=nodes, device=device, **kw)


def _randn(shape, generator=None, device=None) -> torch.Tensor:
    """Standard normal of ``shape``. ``generator`` may be a list with one
    generator per batch row: each row then draws from its own stream, so a
    sample does not depend on what else is in its batch."""
    if isinstance(generator, (list, tuple)):
        if len(generator) != shape[0]:
            raise ValueError(f"{len(generator)} generators for a batch of {shape[0]}")
        return torch.stack([torch.randn(tuple(shape[1:]), device=device, generator=g)
                            for g in generator], dim=0)
    return torch.randn(tuple(shape), device=device, generator=generator)


def initial_noise(shape, sigma0, generator=None, device=None) -> torch.Tensor:
    return _randn(shape, generator, device) * sigma0


@torch.no_grad()
def heun_segment(d_fn: Callable, x: torch.Tensor, sigmas: torch.Tensor, gammas,
                 *, s_noise: float = 1.0,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """EDM Algorithm 2 from ``sigmas[0]`` to ``sigmas[-1]`` with ONE denoiser.

    ``x`` is the state at ``sigmas[0]``; ``gammas[i]`` is the churn of the step
    that leaves ``sigmas[i]``. Every network call of the segment, including the
    2nd-order correction at ``sigmas[-1]``, goes to ``d_fn`` -- that is what
    keeps a stage on one expert. The loop is that of
    :func:`diffusion.edm_video.heun_sampler_video`.
    """
    n = int(sigmas.numel()) - 1
    if len(gammas) != n:
        raise ValueError(f"{len(gammas)} gammas for {n} steps")
    for i in range(n):
        s_cur, s_next = sigmas[i], sigmas[i + 1]
        gamma = float(gammas[i])
        if gamma > 0:
            s_hat = s_cur * (1.0 + gamma)
            eps = _randn(x.shape, generator, x.device) * s_noise
            x = x + (s_hat ** 2 - s_cur ** 2).sqrt() * eps
        else:
            s_hat = s_cur
        d_cur = (x - d_fn(x, s_hat)) / s_hat
        x_next = x + (s_next - s_hat) * d_cur
        if s_next > 0:
            d_next = (x_next - d_fn(x_next, s_next)) / s_next
            x_next = x + (s_next - s_hat) * 0.5 * (d_cur + d_next)
        x = x_next
    return x


def seeded(device, *key) -> torch.Generator:
    """A generator seeded from a tuple of non-negative ints (seed, start, ...)."""
    s = int(np.random.SeedSequence([int(k) for k in key]).generate_state(1, np.uint64)[0])
    g = torch.Generator(device=device)
    g.manual_seed(s % (2 ** 63 - 1))
    return g


def sample_trunk(d_large: Callable, shape, plan: StagePlan, k: int, *, s_noise=1.0,
                 generator=None, device=None) -> torch.Tensor:
    """Noise at ``sigmas[0]`` -> the state at the plan's trunk node, large expert.

    ``k`` (the switch node the run is heading for) only sets the churn caps,
    which do not depend on it above the trunk.
    """
    t = plan.trunk
    x = initial_noise(shape, plan.sigmas[0], generator, device)
    return heun_segment(d_large, x, plan.sigmas[: t + 1], plan.gammas(k)[:t],
                        s_noise=s_noise, generator=generator)


def sample_from_trunk(d_large: Callable, d_small: Callable, x_trunk: torch.Tensor,
                      plan: StagePlan, k: int, *, s_noise=1.0,
                      generator=None) -> torch.Tensor:
    """Trunk state -> sample: large expert down to node ``k``, small from there."""
    t = plan.trunk
    if k < t:
        raise ValueError(f"switch node {k} lies above the trunk node {t}")
    g = plan.gammas(k)
    x = x_trunk
    if k > t:
        x = heun_segment(d_large, x, plan.sigmas[t: k + 1], g[t:k],
                         s_noise=s_noise, generator=generator)
    return heun_segment(d_small, x, plan.sigmas[k:], g[k:],
                        s_noise=s_noise, generator=generator)


# ---------------------------------------------------------------------------
# precision gate
# ---------------------------------------------------------------------------
@torch.no_grad()
def precision_gate(prior: VideoPrior, x0: torch.Tensor, ctx: dict, sigmas,
                   generator: torch.Generator | None = None) -> list[dict]:
    """bf16 against fp32 for each expert that is in range at each sigma.

    Compared on the raw network output ``F`` (``D = c_skip x + c_out F``), which
    is not dominated by the skip term at any sigma: cosine and norm ratio of
    ``F``, and ``rel_err`` = rms(D_bf16 - D_fp32) / rms(D_fp32 - x0), the
    precision error as a fraction of the denoising error itself.
    """
    sd = prior.cfg.sigma_data
    rows = []
    experts = [("small", prior.small_lo, prior.small_hi)]
    if prior.two_experts:
        experts.append(("large", prior.large_lo, prior.large_hi))
    for s in sigmas:
        s = float(s)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        x = x0 + s * noise
        c_skip = sd ** 2 / (s ** 2 + sd ** 2)
        c_out = s * sd / math.sqrt(s ** 2 + sd ** 2)
        for name, lo, hi in experts:
            if (lo is not None and s < lo * 0.999) or (hi is not None and s > hi * 1.001):
                continue
            d16 = prior.denoiser(ctx, name, guard=False, precision="bf16")(x, s)
            d32 = prior.denoiser(ctx, name, guard=False, precision="fp32")(x, s)
            f16, f32 = (d16 - c_skip * x) / c_out, (d32 - c_skip * x) / c_out
            cos = float((f16 * f32).sum() / (f16.norm() * f32.norm() + 1e-30))
            rows.append({
                "sigma": s, "expert": name, "cos_F": cos,
                "norm_F": float(f16.norm() / (f32.norm() + 1e-30)),
                "rel_err": float((d16 - d32).square().mean().sqrt()
                                 / ((d32 - x0).square().mean().sqrt() + 1e-30)),
            })
    return rows


# ---------------------------------------------------------------------------
# selftest (CPU, stand-in networks)
# ---------------------------------------------------------------------------
def _selftest() -> None:
    from .edm_video import _SpyNet
    torch.manual_seed(0)
    T, C, H, W = 6, 3, 8, 8
    cfg = Config(target=["a", "b", "c"], n_frames=T, sigma_min=0.002, sigma_max=200.0,
                 rho=7.0, sampler_steps=64, s_churn=10.0, sigma_divide=0.5,
                 use_calendar=False, tidal_labels=["M2", "K1"], cond_vars=[],
                 label_vars=[], use_ocean_mask=False)
    cfg_s = dataclasses.replace(cfg, sigma_sampling="loguniform", train_sigma_min=0.001,
                                train_sigma_max=1.0)
    cfg_l = dataclasses.replace(cfg, sigma_sampling="loguniform", train_sigma_min=0.1,
                                train_sigma_max=200.0)

    def spy_prior():
        sm, lg = _SpyNet(C), _SpyNet(C)
        p = VideoPrior(VideoPrecond(sm), VideoPrecond(lg), cfg_l, cfg_small=cfg_s,
                       cfg_large=cfg_l)
        return p, sm, lg

    def seen(spy):                       # sigmas a spy network was called at
        return [float(torch.exp(4.0 * c["noise"][0, 0])) for c in spy.calls]

    # 1. the grid: no nodes = karras_sigmas; nodes are snapped, order is kept
    plain = plan_stages(64, 0.002, 200.0, 7.0)
    assert torch.equal(plain.sigmas, karras_sigmas(64, 0.002, 200.0, 7.0, None))
    plan = plan_stages(64, 0.002, 200.0, 7.0, nodes=(1.0, 0.5, 0.3), s_churn=10.0,
                       large_hi=200.0, small_hi=1.0)
    assert plan.node == {1.0: 41, 0.5: 45, 0.3: 47}, plan.node
    assert plan.trunk == 41 and plan.index(0.5) == 45
    moved = (plan.sigmas != plain.sigmas).nonzero().flatten().tolist()
    assert moved == [41, 45, 47]
    assert bool((plan.sigmas[1:] < plan.sigmas[:-1]).all())
    print("[ok] grid: 64 Karras nodes, 1.089->1.0, 0.490->0.5, 0.316->0.3 "
          "(nodes 41, 45, 47), nothing else moved")

    # 2. heun_segment IS heun_sampler_video on the plain grid, and splitting a
    #    run at a node with a continuing generator changes nothing
    sd = 0.7
    d_exact = lambda xx, s_: xx * sd ** 2 / (sd ** 2 + s_ ** 2)
    shape = (4, T, C, H, W)
    for churn in (0.0, 10.0):
        ref = heun_sampler_video(d_exact, shape, num_steps=64, sigma_min=0.002,
                                 sigma_max=200.0, s_churn=churn,
                                 generator=torch.Generator().manual_seed(5))
        p0 = plan_stages(64, 0.002, 200.0, 7.0, s_churn=churn)
        g = torch.Generator().manual_seed(5)
        x = initial_noise(shape, p0.sigmas[0], g)
        one = heun_segment(d_exact, x, p0.sigmas, p0.gammas(0), generator=g)
        assert torch.equal(ref, one)
        g = torch.Generator().manual_seed(5)
        x = initial_noise(shape, p0.sigmas[0], g)
        gam = p0.gammas(0)
        a = heun_segment(d_exact, x, p0.sigmas[:31], gam[:30], generator=g)
        two = heun_segment(d_exact, a, p0.sigmas[30:], gam[30:], generator=g)
        assert torch.equal(ref, two)
    print("[ok] heun_segment is bit-identical to heun_sampler_video, in one piece "
          "or split at a node (churn 0 and 10)")

    # 3. churn caps: nothing above the large expert's 200, nothing above the
    #    small expert's 1.0 at the first small step
    gam = plan.gammas(plan.index(1.0))
    s = plan.sigmas[:-1]
    assert gam[0] == 0.0 and 0.0 < gam[1] < 10.0 / 64 and gam[2] == 10.0 / 64
    assert max(float(s[i]) * (1 + gam[i]) for i in range(41)) <= 200.0 * (1 + 1e-6)
    assert gam[41] == 0.0 and gam[42] > 0.0
    assert plan.gammas(plan.index(0.5))[45] == 10.0 / 64
    print(f"[ok] churn capped: step 0 none, step 1 {gam[1]:.3f}, then 10/64; the "
          "first small-expert step at switch 1.0 gets none")

    # 4. who is asked what. (a) the sampler as it is today
    prior, sm, lg = spy_prior()
    ctx = {"labels": torch.zeros(2, T, 4)}
    shape = (2, T, C, H, W)
    d = prior.denoiser(ctx, "auto", guard=False)
    heun_sampler_video(d, shape, num_steps=64, sigma_min=0.002, sigma_max=200.0,
                       s_churn=10.0, generator=torch.Generator().manual_seed(1))
    big, small_seen = seen(lg), seen(sm)
    assert abs(max(big) - 231.25) < 0.01 and sum(v > 200.0 for v in big) == 2
    # a Heun step is "mixed" when its two evaluations go to different experts
    asis_small_first = small_seen[0]
    assert 0.48 < asis_small_first < 0.5            # a correction at 0.490, mid-step
    print(f"[ok] as-is sampler: large expert queried at {max(big):.1f} and "
          f"{sorted(big)[-2]:.1f} (> 200); the small expert's first call is the "
          f"correction of a step the large one started")

    #    (b) two stages: each expert only inside its range, no shared step
    for div in (1.0, 0.5, 0.3):
        prior, sm, lg = spy_prior()
        k = plan.index(div)
        d_l, d_s = prior.denoiser(ctx, "large"), prior.denoiser(ctx, "small")
        x_t = sample_trunk(d_l, shape, plan, k, generator=seeded("cpu", 0, 7, 0, 1))
        n_trunk = len(lg.calls)
        sample_from_trunk(d_l, d_s, x_t, plan, k, generator=seeded("cpu", 0, 7, 0, 2))
        big, small_seen = seen(lg), seen(sm)
        assert max(big) <= 200.0 * (1 + 1e-5) and min(big) >= div * (1 - 1e-5)
        assert max(small_seen) <= 1.0 * (1 + 1e-5)
        assert abs(max(small_seen) - min(div * (1 + 10.0 / 64), 1.0)) < 1e-4
        assert len(d_l.calls["guard"]) == 0
        assert n_trunk == 2 * 41                    # trunk is the same for every switch
        assert len(lg.calls) == 2 * k and len(sm.calls) == 2 * (64 - k) - 1
    print("[ok] two-stage: large expert within [switch, 200], small within its "
          "range, 2k + 2(64-k)-1 = 127 calls, trunk of 82 calls shared by all switches")

    # 5. a run continued from a stored trunk state reproduces the direct run,
    #    and the trunk does not depend on the switch
    net_l = lambda xx, s_: xx * 0.9 / (0.9 + s_ ** 2)
    net_s = lambda xx, s_: xx * 0.5 / (0.5 + s_ ** 2)
    outs, trunks = {}, []
    for div in (1.0, 0.5):
        k = plan.index(div)
        x_t = sample_trunk(net_l, shape, plan, k, generator=seeded("cpu", 0, 7, 0, 1))
        trunks.append(x_t)
        outs[div] = sample_from_trunk(net_l, net_s, x_t, plan, k,
                                      generator=seeded("cpu", 0, 7, 0, 2))
    assert torch.equal(trunks[0], trunks[1])
    again = sample_from_trunk(net_l, net_s, trunks[0].clone(), plan, plan.index(0.5),
                              generator=seeded("cpu", 0, 7, 0, 2))
    assert torch.equal(again, outs[0.5]) and not torch.equal(outs[1.0], outs[0.5])
    # one generator per row: a sample is the same alone or in any batch
    k = plan.index(0.5)
    rows = [(0, 7, 0), (0, 7, 1), (0, 20, 0)]

    def run(sel):
        g1 = [seeded("cpu", *rows[i], 1) for i in sel]
        g2 = [seeded("cpu", *rows[i], 2) for i in sel]
        x_t = sample_trunk(net_l, (len(sel), T, C, H, W), plan, k, generator=g1)
        return sample_from_trunk(net_l, net_s, x_t, plan, k, generator=g2)

    together, alone = run([0, 1, 2]), run([2])
    assert torch.equal(together[2:], alone) and not torch.equal(together[0], together[1])
    print("[ok] the trunk state is switch-independent; continuing from a stored "
          "trunk reproduces the run bit for bit; with one generator per row a "
          "sample does not depend on its batch")

    # 6. the guard, and the VP sampler behind it
    prior, sm, lg = spy_prior()
    d = prior.denoiser(ctx, "auto")
    x = torch.randn(shape)
    out = d(x, torch.tensor(1000.0))
    assert torch.allclose(out, x / (1.0 + 1000.0 ** 2)) and not lg.calls and not sm.calls
    try:
        from sda.vpsde import vp_sample
    except Exception as e:                                         # pragma: no cover
        print(f"[skip] sda.vpsde not importable here: {e}")
    else:
        d.reset_calls()
        vp_sample(d, shape, steps=256, device="cpu",
                  generator=torch.Generator().manual_seed(0))
        assert max(seen(lg)) <= 200.0 * (1 + 1e-5)
        n_guard = len(d.calls["guard"])
        assert n_guard == 7, n_guard
        print(f"[ok] guard: sigma 1000 answered without the network; vp_sample's "
              f"first {n_guard} of 256 steps are guarded, none reaches the expert above 200")

    # 7. ctx from timestamps
    t0 = 1483232400.0 + 3600.0 * 3500
    t = t0 + 3600.0 * np.arange(T)
    lon = np.linspace(-80, -50, H * W, dtype=np.float32).reshape(H, W)
    c1 = calendar_ctx(cfg, t, lon)
    assert c1["labels"].shape == (T, 4) and c1["cond"].shape == (T, 0, H, W)
    assert torch.allclose(c1["labels"], torch.from_numpy(tidal_labels(t, ["M2", "K1"])))
    assert torch.allclose(c1["sod"], torch.from_numpy(np.mod(t, 86400.0).astype(np.float32)))
    assert float(c1["doy"].min()) >= 0.0 and float(c1["doy"].max()) < 1.0
    b = stack_ctx([c1, c1, c1])
    assert b["labels"].shape == (3, T, 4) and b["lon"].shape == (3, H, W)
    assert expand_ctx(c1, 2)["sod"].shape == (2, T)
    try:
        calendar_ctx(dataclasses.replace(cfg, label_vars=["tau_x"]), t, lon)
    except ValueError:
        pass
    else:
        raise AssertionError("missing label values were not caught")
    print("[ok] calendar_ctx: second of day, year fraction and tidal phases from "
          "timestamps; label_vars without values refused")

    # 8. a guidance wrapper takes the d_fn as it is (5-D state, no_grad sampler)
    try:
        from sda.guidance import GaussianGuidance
    except Exception as e:                                         # pragma: no cover
        print(f"[skip] sda.guidance not importable here: {e}")
    else:
        class _Lin(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(0.3))

            def forward(self, xx, noise_labels, labels=None):
                return self.w * xx

        p = VideoPrior(VideoPrecond(_Lin()), VideoPrecond(_Lin()), cfg_l,
                       cfg_small=cfg_s, cfg_large=cfg_l)
        d = p.denoiser({}, "auto")
        A = lambda xh: xh[:, :, 0].flatten(1)
        y = torch.full((T * H * W,), 2.0)
        guided = GaussianGuidance(d, A, y, std=0.1, gamma=0.1)
        free = GaussianGuidance(d, A, y, std=0.1, gamma=0.1, enabled=False)
        k = plan.index(0.5)
        res = {}
        for name, fn in (("free", free), ("guided", guided)):
            x_t = sample_trunk(fn, shape, plan, k, generator=seeded("cpu", 0, 1, 0, 1))
            res[name] = sample_from_trunk(fn, fn, x_t, plan, k,
                                          generator=seeded("cpu", 0, 1, 0, 2))
        assert torch.isfinite(res["guided"]).all()
        e_free = float((res["free"][:, :, 0] - 2.0).abs().mean())
        e_guid = float((res["guided"][:, :, 0] - 2.0).abs().mean())
        assert e_guid < 0.5 * e_free, (e_guid, e_free)
        print(f"[ok] sda.guidance.GaussianGuidance wraps the d_fn unchanged: observed "
              f"channel misfit {e_free:.2f} -> {e_guid:.2f}")

    # 9. precision gate runs (on CPU both precisions are fp32)
    prior, sm, lg = spy_prior()
    rows = precision_gate(prior, torch.randn(shape), ctx, [200.0, 2.0, 0.5, 0.05])
    assert [(r["sigma"], r["expert"]) for r in rows] == [
        (200.0, "large"), (2.0, "large"), (0.5, "small"), (0.5, "large"), (0.05, "small")]
    print("[ok] precision gate: each expert compared only inside its trained range")
    print("video_prior selftest passed")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        _selftest()
    else:
        print(__doc__)
