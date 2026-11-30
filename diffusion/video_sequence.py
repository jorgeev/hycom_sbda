"""Sequences longer than the prior's window: overlapping windows, one estimate.

    seq = SequenceDenoiser(prior, ctx, "large", stride=3, blend="hat")
    D   = seq(x, sigma)                 # x, D: (B, L, C, H, W), L >= n_frames

The experts denoise exactly ``T = cfg.n_frames`` frames (the temporal attention
refuses anything else) and were trained with one noise level for the whole
window. A sequence of ``L`` frames at ONE sigma is covered by windows of ``T``
frames at stride ``S``; every window is then a valid input to an expert, and
the sequence estimate is the weighted mean of the windows' estimates, frame by
frame. With ``L == T`` there is one window and this is ``prior.denoiser(ctx)``.

What this construction costs (``--selftest`` reproduces it on a Gaussian
sequence whose window denoisers are exact): a field that hardly changes over
the window length loses variance and long-lag correlation, because at high
noise each window decides the slow part from its own six frames. A field with
hour-to-hour correlation 0.999 keeps 45-70 % of its variance and correlates
0.11 at 12 h (truth 0.99); one with 0.7 is reproduced. Blend weights and
stride do not change that. Under observation guidance the windows still pass
information to their neighbours, about one window length each way.

Gradient. The callable is what :class:`sda.guidance.GaussianGuidance` wraps.
When ``x`` requires grad and there is more than one chunk of windows, each
chunk runs under ``torch.utils.checkpoint`` (non-reentrant): the forward keeps
no graph, the backward re-runs one chunk at a time. Peak memory is one chunk's
graph instead of all windows'; the price is one extra forward per chunk.
``sda.guidance.wrap_checkpoint`` on the UNet blocks nests inside.

    python -m diffusion.video_sequence --selftest
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as _checkpoint

from .video_prior import (CTX_KEYS, StagePlan, VideoPrior, calendar_ctx, heun_segment,
                          initial_noise)

BLENDS = ("hat", "uniform", "center")
_PER_FRAME = ("cond", "labels", "sod", "doy")        # ctx entries with a frame axis


# ---------------------------------------------------------------------------
# window layout
# ---------------------------------------------------------------------------
def window_starts(seq_len: int, n_frames: int, stride: int) -> list[int]:
    """First frame of every window. The last window must end on the last frame."""
    if seq_len < n_frames:
        raise ValueError(f"a sequence of {seq_len} frames is shorter than the window ({n_frames})")
    if seq_len == n_frames:
        return [0]
    if not (1 <= stride <= n_frames):
        raise ValueError(f"stride {stride} must lie in 1..{n_frames} (windows must touch)")
    if (seq_len - n_frames) % stride:
        ok = [s for s in range(1, n_frames + 1) if (seq_len - n_frames) % s == 0]
        raise ValueError(f"{seq_len} frames cannot be covered by {n_frames}-frame windows at "
                         f"stride {stride}; strides that fit: {ok}")
    return list(range(0, seq_len - n_frames + 1, stride))


def blend_weights(seq_len: int, n_frames: int, starts: list[int], blend: str = "hat"
                  ) -> torch.Tensor:
    """``(J, T)`` weights, normalised so that every frame's weights sum to one.

    ``hat``: triangular in the position inside the window (central frames, which
    see context on both sides, count most). ``uniform``: plain mean. ``center``:
    each frame is taken from the one window in which it is most central (ties
    go to the earlier window), nothing is averaged.
    """
    if blend not in BLENDS:
        raise ValueError(f"blend must be one of {BLENDS}, got {blend!r}")
    t = n_frames
    pos = torch.arange(t, dtype=torch.float64)
    if blend == "uniform":
        base = torch.ones(t, dtype=torch.float64)
    else:
        base = torch.minimum(pos + 1.0, t - pos)             # 1 2 3 3 2 1 for T = 6
    w = torch.zeros(len(starts), t, dtype=torch.float64)
    if blend == "center":
        best = torch.full((seq_len,), float("inf"), dtype=torch.float64)
        owner = torch.full((seq_len,), -1, dtype=torch.long)
        for j, s in enumerate(starts):
            dist = (pos - (t - 1) / 2.0).abs()
            for p in range(t):
                if dist[p] < best[s + p] - 1e-9:
                    best[s + p] = dist[p]
                    owner[s + p] = j
        for j, s in enumerate(starts):
            w[j] = (owner[s:s + t] == j).double()
    else:
        tot = torch.zeros(seq_len, dtype=torch.float64)
        for s in starts:
            tot[s:s + t] += base
        for j, s in enumerate(starts):
            w[j] = base / tot[s:s + t]
    cover = torch.zeros(seq_len, dtype=torch.float64)
    for j, s in enumerate(starts):
        cover[s:s + t] += w[j]
    if not torch.allclose(cover, torch.ones_like(cover)):
        raise RuntimeError("blend weights do not sum to one on every frame")
    return w.float()


# ---------------------------------------------------------------------------
# ctx for a sequence
# ---------------------------------------------------------------------------
def clamp_doy(ctx: dict, doy_clamp) -> dict:
    """``ctx`` with the year fraction clipped to ``doy_clamp = (lo, hi)``.

    The ``tide_nt`` experts saw year fractions up to 0.383 only; outside that
    range the small-sigma expert fails (``eval/README_video.md``). The clamp is
    for the networks' input: files keep the true dates.
    """
    if doy_clamp is None:
        return ctx
    lo, hi = sorted(float(v) for v in doy_clamp)
    out = dict(ctx)
    out["doy"] = torch.as_tensor(ctx["doy"]).clamp(lo, hi)
    return out


def sequence_ctx(cfg, t_unix, lon, *, doy_clamp=None, label_values=None, cond=None) -> dict:
    """Unbatched ``ctx`` for ``L`` frames at ``t_unix (L,)``: :func:`calendar_ctx`
    (which takes any number of frames) plus the year-fraction clamp."""
    return clamp_doy(calendar_ctx(cfg, t_unix, lon, label_values=label_values, cond=cond),
                     doy_clamp)


def slice_ctx(ctx: dict, start: int, n_frames: int) -> dict:
    """The part of a BATCHED sequence ``ctx`` that one window sees."""
    out = {}
    for k, v in ctx.items():
        out[k] = v[:, start:start + n_frames] if k in _PER_FRAME else v
    return out


def _cat_ctx(ctxs: list[dict]) -> dict:
    return {k: torch.cat([c[k] for c in ctxs], dim=0) for k in ctxs[0]}


# ---------------------------------------------------------------------------
# the sequence denoiser
# ---------------------------------------------------------------------------
class SequenceDenoiser:
    """``d_fn(x, sigma) -> D`` on ``(B, L, C, H, W)`` from a ``T``-frame prior.

    Args:
        prior: a :class:`VideoPrior`.
        ctx: BATCHED ctx for the sequence: per-frame entries ``(B, L, ...)``,
            ``lon (B, h, w)``. Only the keys present are sliced and passed on.
        expert: ``"auto"``, ``"small"`` or ``"large"`` (see ``VideoPrior.denoiser``).
        stride, blend: the window layout and the weights (module docstring).
        max_batch: largest batch (members x windows) given to the network in
            one call; ``None`` = all windows of all members at once.
        seq_ckpt: checkpoint each chunk of windows when ``x`` requires grad
            (``None`` = whenever there is more than one chunk).
        make_d_fn: test hook, ``(ctx_chunk) -> d_fn`` instead of ``prior.denoiser``.
    """

    def __init__(self, prior: VideoPrior | None, ctx: dict, expert: str = "auto", *,
                 stride: int = 3, blend: str = "hat", max_batch: int | None = None,
                 seq_ckpt: bool | None = None, guard: bool = True,
                 sigma_divide: float | None = None, precision: str | None = None,
                 n_frames: int | None = None, make_d_fn: Callable | None = None):
        ref = next(v for k, v in ctx.items() if k in _PER_FRAME)
        self.batch, self.seq_len = int(ref.shape[0]), int(ref.shape[1])
        self.n_frames = int(n_frames if n_frames is not None else prior.cfg.n_frames)
        self.stride, self.blend, self.expert = int(stride), blend, expert
        self.starts = window_starts(self.seq_len, self.n_frames, self.stride)
        self.weights = blend_weights(self.seq_len, self.n_frames, self.starts, blend)
        # windows whose every weight is zero (possible with "center") cost a
        # network call and change nothing
        used = [j for j in range(len(self.starts)) if float(self.weights[j].abs().sum()) > 0]
        per_call = len(used) if max_batch is None else max(1, int(max_batch) // self.batch)
        self.chunks = [used[i:i + per_call] for i in range(0, len(used), per_call)]
        self.seq_ckpt = seq_ckpt
        if make_d_fn is None:
            make_d_fn = lambda c: prior.denoiser(c, expert, guard=guard,
                                                 sigma_divide=sigma_divide,
                                                 precision=precision)
        self.d_fns = [make_d_fn(_cat_ctx([slice_ctx(ctx, self.starts[j], self.n_frames)
                                          for j in ch])) for ch in self.chunks]

    @property
    def n_windows(self) -> int:
        return sum(len(c) for c in self.chunks)

    def __call__(self, x: torch.Tensor, sigma) -> torch.Tensor:
        b, length = x.shape[:2]
        if b != self.batch or length != self.seq_len:
            raise ValueError(f"state {tuple(x.shape)} does not match the bound ctx "
                             f"(batch {self.batch}, {self.seq_len} frames)")
        t = self.n_frames
        need_grad = torch.is_grad_enabled() and x.requires_grad
        ckpt = (len(self.chunks) > 1) if self.seq_ckpt is None else bool(self.seq_ckpt)
        out = x.new_zeros(x.shape, dtype=torch.float32)
        w = self.weights.to(x.device)
        for ch, d_fn in zip(self.chunks, self.d_fns):
            xw = torch.cat([x[:, self.starts[j]:self.starts[j] + t] for j in ch], dim=0)
            if need_grad and ckpt:
                dw = _checkpoint(lambda v, f=d_fn: f(v, sigma), xw, use_reentrant=False)
            else:
                dw = d_fn(xw, sigma)
            for i, j in enumerate(ch):
                s = self.starts[j]
                piece = dw[i * b:(i + 1) * b] * w[j].view(1, t, 1, 1, 1)
                out = out + torch.nn.functional.pad(
                    piece, (0, 0, 0, 0, 0, 0, s, length - s - t))
        return out

    def summary(self) -> dict:
        """Network calls by expert, summed over the chunks (``VideoDenoiser.summary``)."""
        tot: dict = {}
        for f in self.d_fns:
            if not hasattr(f, "summary"):
                continue
            for k, v in f.summary().items():
                a = tot.setdefault(k, {"n": 0, "min": None, "max": None})
                a["n"] += v["n"]
                for key, pick in (("min", min), ("max", max)):
                    if v[key] is not None:
                        a[key] = v[key] if a[key] is None else pick(a[key], v[key])
        return tot


# ---------------------------------------------------------------------------
# two-stage Heun over a sequence
# ---------------------------------------------------------------------------
@torch.no_grad()
def euler_segment(d_fn: Callable, x: torch.Tensor, sigmas: torch.Tensor, gammas, *,
                  s_noise: float = 1.0, generator=None) -> torch.Tensor:
    """:func:`diffusion.video_prior.heun_segment` without the 2nd-order
    correction: one call per step, same churn."""
    from .video_prior import _randn
    for i in range(int(sigmas.numel()) - 1):
        s_cur, s_next = sigmas[i], sigmas[i + 1]
        gamma = float(gammas[i])
        if gamma > 0:
            s_hat = s_cur * (1.0 + gamma)
            x = x + (s_hat ** 2 - s_cur ** 2).sqrt() * _randn(x.shape, generator, x.device) * s_noise
        else:
            s_hat = s_cur
        x = x + (s_next - s_hat) * (x - d_fn(x, s_hat)) / s_hat
    return x


@torch.no_grad()
def two_stage(d_large: Callable, d_small: Callable, shape, plan: StagePlan, k: int, *,
              s_noise: float = 1.0, generator=None, device=None, order: int = 2,
              progress: Callable | None = None) -> torch.Tensor:
    """Noise -> sample: ``d_large`` on the steps above node ``k``, ``d_small``
    from there. The two callables may be guided (``GaussianGuidance``); a step
    never calls both. ``generator`` may be a list, one per batch row.
    ``order`` 2 = Heun, 1 = Euler."""
    seg = heun_segment if order == 2 else euler_segment
    g = plan.gammas(k)
    x = initial_noise(shape, plan.sigmas[0], generator, device)
    if k > 0:
        x = seg(d_large, x, plan.sigmas[:k + 1], g[:k], s_noise=s_noise, generator=generator)
    if progress is not None:
        progress("switch")
    return seg(d_small, x, plan.sigmas[k:], g[k:], s_noise=s_noise, generator=generator)


def step_fractions(plan: StagePlan, k: int) -> list[float]:
    """``1 - sigma_next / sigma_hat`` per step: how far a step moves the state
    towards the (guided) estimate. See :func:`guidance_stiffness`."""
    g = plan.gammas(k)
    return [1.0 - float(plan.sigmas[i + 1]) / (float(plan.sigmas[i]) * (1.0 + g[i]))
            for i in range(plan.n - 1)]             # the last step goes to sigma 0


def guidance_stiffness(plan: StagePlan, k: int, gamma: float, std: float = 0.0) -> float:
    """Largest ``step fraction x guidance gain`` over the grid; must stay below 2.

    With the guidance variance ``std^2 + gamma sigma^2`` the guided estimate of
    a directly observed mode is ``D + g (y - D)`` with gain
    ``g = sigma^2 / (std^2 + gamma sigma^2)``, which tends to ``1 / gamma`` once
    ``sigma >> std / sqrt(gamma)``. A step moves the state a fraction ``r`` of
    the way to that estimate, so it multiplies the misfit by ``1 - r g``: with
    ``r g > 2`` the misfit grows at every step. On the config's 64-step grid
    with churn 10, ``r`` is 0.21 to 0.25 over most of the range, which diverges
    at GenDA's gamma 0.1 (their VP sampler takes 256 small steps) and is stable
    at 0.2 (``sda.assimilate_video --selftest``). ``std`` is the smallest error
    std among the terms; the last, large steps of the grid do no harm because
    the gain has dropped by then."""
    g = plan.gammas(k)
    worst = 0.0
    for i, r in enumerate(step_fractions(plan, k)):
        s = float(plan.sigmas[i]) * (1.0 + g[i])
        worst = max(worst, r * s * s / (float(std) ** 2 + float(gamma) * s * s))
    return worst


# ---------------------------------------------------------------------------
# selftest (CPU): exact Gaussian window denoisers
# ---------------------------------------------------------------------------
def _ar1(n: int, rho: float) -> np.ndarray:
    i = np.arange(n)
    return rho ** np.abs(i[:, None] - i[None, :])


def _window_matrix(rho: float, t: int, sigma: float) -> np.ndarray:
    """Exact denoiser of ``t`` consecutive frames of a unit AR(1) sequence."""
    sw = _ar1(t, rho)
    return sw @ np.linalg.inv(sw + sigma ** 2 * np.eye(t))


def _gauss_d_fn(rho: float, t: int):
    """``d_fn`` that applies the exact window denoiser along the frame axis."""
    def d_fn(x, sigma):
        m = torch.from_numpy(_window_matrix(rho, t, float(sigma))).to(x)
        return torch.einsum("ts,bschw->btchw", m, x)
    return d_fn


def _sequence_matrix(seq: SequenceDenoiser, sigma: float) -> np.ndarray:
    """The ``(L, L)`` matrix a linear sequence denoiser applies along frames."""
    n = seq.seq_len
    eye = torch.eye(n, dtype=torch.float64).T.reshape(n, n, 1, 1, 1)   # sample b = e_b
    return seq(eye, sigma)[:, :, 0, 0, 0].double().numpy().T


def _ode_cov(d_mat: Callable, sigmas: np.ndarray) -> np.ndarray:
    """Covariance of the Heun probability-flow sample for a LINEAR denoiser."""
    n = d_mat(float(sigmas[0])).shape[0]
    eye = np.eye(n)
    p = eye * sigmas[0]
    for i in range(len(sigmas) - 1):
        s, sn = float(sigmas[i]), float(sigmas[i + 1])
        a = (eye - d_mat(s)) / s
        if sn > 0:
            an = (eye - d_mat(sn)) / sn
            step = eye + (sn - s) * 0.5 * (a + an @ (eye + (sn - s) * a))
        else:
            step = eye + (sn - s) * a
        p = step @ p
    return p @ p.T


def _selftest() -> None:
    from .edm import karras_sigmas
    torch.manual_seed(0)
    T, L = 6, 24

    # 1. layout and weights
    assert window_starts(6, 6, 3) == [0]
    assert window_starts(24, 6, 3) == [0, 3, 6, 9, 12, 15, 18]
    assert len(window_starts(24, 6, 1)) == 19 and len(window_starts(24, 6, 2)) == 10
    for bad in (4, 5):
        try:
            window_starts(24, 6, bad)
            raise AssertionError("an impossible stride was accepted")
        except ValueError:
            pass
    for blend in BLENDS:
        for s in (1, 2, 3, 6):
            st = window_starts(L, T, s)
            w = blend_weights(L, T, st, blend)
            cover = torch.zeros(L)
            for j, s0 in enumerate(st):
                cover[s0:s0 + T] += w[j]
            assert torch.allclose(cover, torch.ones(L), atol=1e-6), (blend, s)
    wc = blend_weights(L, T, window_starts(L, T, 2), "center")
    assert set(wc.unique().tolist()) == {0.0, 1.0} and int(wc.sum()) == L
    assert wc[0].tolist() == [1, 1, 1, 1, 0, 0] and wc[3].tolist() == [0, 0, 1, 1, 0, 0]
    print("[ok] windows end on the last frame; hat / uniform / center weights sum to "
          "one on every frame; center takes each frame from one window")

    # 2. one window is the prior itself; each window sees its own hours
    rho = 0.95
    ctx = {"sod": torch.arange(2 * L, dtype=torch.float32).reshape(2, L),
           "lon": torch.zeros(2, 4, 4)}
    one = SequenceDenoiser(None, {"sod": ctx["sod"][:, :T], "lon": ctx["lon"]},
                           n_frames=T, make_d_fn=lambda c: _gauss_d_fn(rho, T))
    x6 = torch.randn(2, T, 3, 4, 4, dtype=torch.float64)
    assert torch.equal(one(x6, 0.7), _gauss_d_fn(rho, T)(x6, 0.7))

    def hour_fn(c):                       # "denoiser" that returns the frame's label
        return lambda v, s_: c["sod"].view(-1, T, 1, 1, 1).expand_as(v).to(v)
    for blend in BLENDS:
        seq = SequenceDenoiser(None, ctx, n_frames=T, stride=3, blend=blend,
                               max_batch=4, make_d_fn=hour_fn)
        got = seq(torch.zeros(2, L, 1, 4, 4), 1.0)
        want = ctx["sod"].view(2, L, 1, 1, 1).expand_as(got)
        assert torch.allclose(got, want, atol=1e-4), blend
    assert len(seq.chunks) == 4 and seq.n_windows == 7      # 2 windows per call at batch 2
    print("[ok] L = T is the window denoiser bit for bit; in a 24-frame sequence every "
          "window is given the calendar inputs of its own frames")

    # 3. the blended estimate is the weighted mean of exact window estimates
    for blend, s in (("hat", 3), ("uniform", 2), ("center", 2)):
        seq = SequenceDenoiser(None, {"sod": torch.zeros(L, L)}, n_frames=T, stride=s,
                               blend=blend, make_d_fn=lambda c: _gauss_d_fn(rho, T))
        got = _sequence_matrix(seq, 1.3)
        w = blend_weights(L, T, seq.starts, blend).double().numpy()
        want = np.zeros((L, L))
        for j, s0 in enumerate(seq.starts):
            want[s0:s0 + T, s0:s0 + T] += w[j][:, None] * _window_matrix(rho, T, 1.3)
        assert np.abs(got - want).max() < 1e-12, blend
    print("[ok] sequence estimate = weighted mean of the windows' estimates")

    # 4. what blending costs: probability-flow samples of a slow and a fast sequence
    sig = karras_sigmas(64, 0.002, 200.0, 7.0, None).double().numpy()
    rows = []
    for rho_ in (0.999, 0.7):
        truth = _ar1(L, rho_)
        seq = SequenceDenoiser(None, {"sod": torch.zeros(L, L)}, n_frames=T, stride=3,
                               blend="hat", make_d_fn=lambda c, r=rho_: _gauss_d_fn(r, T))
        cov = _ode_cov(lambda s_: _sequence_matrix(seq, s_), sig)
        exact = _ode_cov(lambda s_: truth @ np.linalg.inv(truth + s_ ** 2 * np.eye(L)), sig)
        sd = np.sqrt(np.diag(cov))
        r12 = float(np.diag(cov / np.outer(sd, sd), 12).mean())
        rows.append((rho_, float(np.diag(cov).min()), float(np.diag(cov).max()), r12,
                     rho_ ** 12))
        assert abs(np.diag(exact).mean() - 1.0) < 0.02       # the sampler itself is fine
    (_, lo, hi, r12, t12), (_, lo_f, hi_f, _, _) = rows
    assert 0.40 < lo < 0.50 and 0.65 < hi < 0.75 and 0.05 < r12 < 0.2 and t12 > 0.98
    assert lo_f > 0.9 and hi_f < 1.05
    print(f"[ok] cost of blending (hat, stride 3), exact window denoisers: hour-to-hour "
          f"correlation 0.999 -> variance {lo:.2f}..{hi:.2f} of the truth, 12 h correlation "
          f"{r12:.2f} (truth {t12:.2f}); correlation 0.7 -> variance {lo_f:.2f}..{hi_f:.2f}")

    # 5. gradient through checkpointed chunks == plain gradient (nonlinear stand-in)
    lin = torch.nn.Linear(T, T).double()
    for p in lin.parameters():
        p.requires_grad_(False)

    def nonlin(c):
        def d_fn(v, s_):
            h = torch.tanh(lin(v.transpose(1, -1))).transpose(1, -1)
            return h * c["sod"].view(-1, T, 1, 1, 1).to(v) / (1.0 + float(s_))
        return d_fn
    ctx5 = {"sod": torch.rand(2, L, dtype=torch.float64) + 0.5}
    x = torch.randn(2, L, 2, 3, 3, dtype=torch.float64)
    grads = []
    for mb, ck in ((None, False), (4, True), (2, True)):
        seq = SequenceDenoiser(None, ctx5, n_frames=T, stride=3, blend="hat",
                               max_batch=mb, seq_ckpt=ck, make_d_fn=nonlin)
        with torch.no_grad():                       # samplers run under no_grad
            with torch.enable_grad():
                xg = x.clone().requires_grad_(True)
                (g,) = torch.autograd.grad((seq(xg, 0.8) ** 2).sum(), xg)
        grads.append(g)
    assert torch.allclose(grads[0], grads[1], atol=1e-12)
    assert torch.allclose(grads[0], grads[2], atol=1e-12)
    print("[ok] gradient with checkpointed window chunks equals the plain gradient")

    # 6. two_stage: stage dispatch and per-row generators
    from .video_prior import plan_stages, seeded
    plan = plan_stages(64, 0.002, 200.0, 7.0, nodes=(0.5,), s_churn=10.0,
                       large_hi=200.0, small_hi=1.0)
    k = plan.index(0.5)
    seen = {"large": [], "small": []}

    def spy(name):
        def d_fn(v, s_):
            seen[name].append(float(s_))
            return v / (1.0 + float(s_) ** 2)
        return d_fn
    shape = (3, L, 2, 4, 4)
    gens = lambda rows_: [seeded("cpu", 0, 11, r) for r in rows_]
    full = two_stage(spy("large"), spy("small"), shape, plan, k, generator=gens(range(3)))
    assert min(seen["large"]) >= 0.5 - 1e-6 and max(seen["small"]) <= 1.0 + 1e-6
    assert max(seen["large"]) <= 200.0 * (1 + 1e-6)
    part = two_stage(spy("large"), spy("small"), (1,) + shape[1:], plan, k,
                     generator=gens([2]))
    assert torch.allclose(full[2:3], part, atol=1e-5)
    print("[ok] two_stage: large expert above the switch only, small below; a member "
          "does not depend on what else is in its batch")
    print("[selftest] diffusion.video_sequence OK")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        _selftest()
    else:
        ap.error("nothing to do; pass --selftest")
