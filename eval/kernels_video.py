"""Numerics for multi-frame (video) samples: how the frames of a window relate.

Pure numpy, on top of :mod:`eval.kernels` (the only ``eval`` module imported).
A window is ``(T, H, W)`` per channel, ``T`` hourly frames; arrays here are
``(N, T, H, W)`` with ``N`` windows (members of an ensemble are just more
windows -- flatten them into ``N`` and keep a ``groups`` vector for the
bootstrap).

With six frames there is no frequency spectrum to speak of. What six frames do
hold, and what a single-frame evaluation cannot see:

* ``increment_std``: the size of the hourly tendency.
* ``decorrelation``: ``D(k, tau) = PSD(x[t+tau] - x[t]) / (PSD(x[t]) + PSD(x[t+tau]))``,
  i.e. one minus the lag-``tau`` correlation at each wavenumber. 0 = frozen,
  1 = unrelated frames. For smooth evolution ``D`` grows like ``tau^2``, so
  ``D(k, 2) / D(k, 1)`` is near 4; frame-to-frame noise (flicker) is the same at
  every lag and pulls that ratio to 1. One quantity therefore carries the
  lag correlation per scale, the tendency spectrum and a flicker detector.
* ``rotary_rate``: the mean rotation rate of the velocity increments
  ``d(u + i v)``; negative = clockwise, to be read against ``-f``.
* ``frame_profile``: any statistic per frame index (do the edge frames of a
  window differ from the middle ones?).
* ``harmonic_fit``: least-squares amplitude and phase of a field against known
  phases (tidal constituents, local solar time) -- whether the model put the
  cycle it was told about into the frames.
* ``block_bootstrap``: confidence intervals that resample whole blocks of days.

    python -m eval.kernels_video --selftest
"""
from __future__ import annotations

import numpy as np

from . import kernels as K


# ---------------------------------------------------------------------------
# spectra, batched (same estimator as eval.kernels.radial_psd)
# ---------------------------------------------------------------------------
_BIN_CACHE: dict = {}


def _radial_bins(n: int, dx_km: float):
    key = (int(n), float(dx_km))
    if key not in _BIN_CACHE:
        freq = np.fft.fftfreq(n, d=dx_km)
        kx, ky = np.meshgrid(freq, freq)
        kmag = np.sqrt(kx ** 2 + ky ** 2).ravel()
        edges = np.linspace(0.0, float(freq.max()), n // 2 + 1)
        which = np.digitize(kmag, edges)                 # 1..nb inside, nb+1 beyond
        nb = len(edges) - 1
        order = np.argsort(which, kind="stable")
        counts = np.bincount(which, minlength=nb + 2)[1:nb + 1]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        centers = 0.5 * (edges[1:] + edges[:-1])
        keep = (counts > 0) & (centers > 0)
        win1d = np.hanning(n)
        win = np.outer(win1d, win1d)
        _BIN_CACHE[key] = (order[: counts.sum()], starts, counts, centers, keep, win)
    return _BIN_CACHE[key]


def batched_radial_psd(tiles: np.ndarray, dx_km: float, chunk: int = 64
                       ) -> tuple[np.ndarray, np.ndarray]:
    """``eval.kernels.radial_psd`` for a stack of square tiles ``(M, n, n)``.

    Same demeaning, Hann window, window-energy normalisation and radial bins;
    returns ``(k, psd (M, nk))``. The selftest pins it to the reference.
    """
    tiles = np.asarray(tiles)
    m, n, n2 = tiles.shape
    if n != n2:
        raise ValueError(f"batched_radial_psd expects square tiles, got {tiles.shape}")
    order, starts, counts, centers, keep, win = _radial_bins(n, dx_km)
    nz = counts > 0
    out = np.full((m, counts.size), np.nan)
    wsum = float(np.sum(win ** 2))
    for lo in range(0, m, chunk):
        a = tiles[lo:lo + chunk].astype(np.float64)
        a = a - a.mean(axis=(1, 2), keepdims=True)
        power = np.abs(np.fft.fft2(a * win)) ** 2 / wsum
        p = power.reshape(a.shape[0], -1)[:, order]
        sums = np.add.reduceat(p, starts[nz], axis=1)
        out[lo:lo + chunk][:, nz] = sums / counts[nz]
    return centers[keep], out[:, keep]


def psd_tiles(shape_hw, mask, tile: int, stride: int | None = None,
              min_frac: float = 0.999) -> tuple[int, list[tuple[int, int]]]:
    """``(tile, corners)`` for a field of ``shape_hw``: the whole (square) frame
    when it is no larger than ``tile``, else every ocean tile on the stride."""
    ny, nx = shape_hw
    if ny <= tile or nx <= tile:
        t = min(ny, nx)
        return t, [(0, 0)]
    stride = stride or tile // 2
    m = np.ones((ny, nx)) if mask is None else mask
    pos = K.tile_positions(m, tile, stride, min_frac)
    if not pos:
        raise ValueError(f"no {tile}x{tile} ocean tile in a {ny}x{nx} field")
    return tile, pos


def psd_frames(x: np.ndarray, mask, dx_km: float, tile: int = 256,
               stride: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Tile-averaged radial PSD of every 2-D field in ``x (..., H, W)``.

    Returns ``(k, psd (..., nk))``. The fast equivalent of
    ``eval.kernels.mean_radial_psd`` for any number of leading axes.
    """
    x = np.asarray(x)
    lead, (ny, nx) = x.shape[:-2], x.shape[-2:]
    flat = x.reshape(-1, ny, nx)
    t, pos = psd_tiles((ny, nx), mask, tile, stride)
    acc, k = None, None
    for (y0, x0) in pos:
        k, p = batched_radial_psd(flat[:, y0:y0 + t, x0:x0 + t], dx_km)
        acc = p if acc is None else acc + p
    acc = acc / len(pos)
    return k, acc.reshape(*lead, acc.shape[-1])


def band_mean(k: np.ndarray, spec: np.ndarray, lo_km: float, hi_km: float) -> np.ndarray:
    """Mean of ``spec (..., nk)`` over wavelengths ``[lo_km, hi_km]`` (NaN if empty)."""
    lam = 1.0 / k
    sel = (lam >= lo_km) & (lam <= hi_km)
    if not sel.any():
        return np.full(np.shape(spec)[:-1], np.nan)
    return np.asarray(spec)[..., sel].mean(axis=-1)


# ---------------------------------------------------------------------------
# temporal statistics
# ---------------------------------------------------------------------------
def _ocean(mask, shape_hw) -> np.ndarray:
    return np.ones(shape_hw, bool) if mask is None else (np.asarray(mask) > 0.5)


def increment_ms(x: np.ndarray, mask=None, lag: int = 1) -> np.ndarray:
    """Per-window mean square of ``x[t+lag] - x[t]`` over ocean pixels and frame
    pairs: ``(N,)``. ``sqrt`` of its mean is the increment (tendency) std."""
    x = np.asarray(x)
    m = _ocean(mask, x.shape[-2:])
    d = x[:, lag:] - x[:, :-lag]
    return (d[..., m].astype(np.float64) ** 2).mean(axis=(1, 2))


def decorrelation(x: np.ndarray, mask, dx_km: float, *, tile: int = 256,
                  stride: int | None = None, lags=None) -> dict:
    """Per-window pieces of ``D(k, tau)`` for ``x (N, T, H, W)``.

    Returns ``{"k", "lags", "num" (N, L, nk), "den" (N, L, nk), "psd" (N, nk)}``:
    ``num`` is the PSD of the lag-``tau`` increment and ``den`` the summed PSDs
    of the two frames, each averaged over the frame pairs of the window; ``psd``
    is the frame-mean PSD. ``D = num.mean(0) / den.mean(0)`` (a ratio of means,
    so a bootstrap resamples windows and re-forms it).
    """
    x = np.asarray(x)
    n, t = x.shape[:2]
    lags = list(range(1, t)) if lags is None else [int(v) for v in lags]
    k, p = psd_frames(x, mask, dx_km, tile, stride)              # (N, T, nk)
    num = np.empty((n, len(lags), k.size))
    den = np.empty_like(num)
    for li, lag in enumerate(lags):
        _, pd_ = psd_frames(x[:, lag:] - x[:, :-lag], mask, dx_km, tile, stride)
        num[:, li] = pd_.mean(axis=1)
        den[:, li] = (p[:, lag:] + p[:, :-lag]).mean(axis=1)
    return {"k": k, "lags": np.array(lags), "num": num, "den": den, "psd": p.mean(axis=1)}


def decorrelation_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """``D (L, nk)`` from per-window ``num`` / ``den`` (ratio of window means)."""
    return num.mean(axis=0) / den.mean(axis=0)


def rotary_pieces(u: np.ndarray, v: np.ndarray, mask=None) -> tuple[np.ndarray, np.ndarray]:
    """Per-window ``(c, p)`` for the rotation of the velocity increments.

    With ``w = u + i v`` and ``dw[t] = w[t+1] - w[t]``:
    ``c = sum dw[t+1] * conj(dw[t])`` (complex) and ``p = sum |dw|^2`` over
    ocean pixels and frame triples. ``angle(sum c)`` per time step is the
    amplitude-weighted rotation, negative for clockwise; ``|sum c| / sum p`` is
    how coherent that rotation is (1 = one clean rotating signal).
    Increments, not the velocity itself, so a steady current does not dilute it.
    Frame-to-frame white noise is not "no rotation" here: successive increments
    of noise share a frame with opposite sign, which reads as a half turn per
    step (angle +-pi) with coherence 0.5 -- a second flicker signature.
    """
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    m = _ocean(mask, u.shape[-2:])
    w = (u + 1j * v)[..., m]                                     # (N, T, P)
    dw = w[:, 1:] - w[:, :-1]
    c = (dw[:, 1:] * np.conj(dw[:, :-1])).sum(axis=(1, 2))
    p = 0.5 * ((np.abs(dw[:, 1:]) ** 2).sum(axis=(1, 2))
               + (np.abs(dw[:, :-1]) ** 2).sum(axis=(1, 2)))
    return c, p


def rotary_rate(c: np.ndarray, p: np.ndarray, dt_s: float = 3600.0) -> tuple[float, float]:
    """``(rate in rad/s, coherence)`` from pooled :func:`rotary_pieces`."""
    cs, ps = np.sum(c), float(np.sum(p))
    return float(np.angle(cs) / dt_s), float(np.abs(cs) / max(ps, 1e-300))


def frame_profile(x: np.ndarray, mask=None) -> np.ndarray:
    """RMS over windows and ocean pixels at each frame index: ``(T,)``."""
    x = np.asarray(x)
    m = _ocean(mask, x.shape[-2:])
    return np.sqrt((x[..., m].astype(np.float64) ** 2).mean(axis=(0, 2)))


def harmonic_fit(y: np.ndarray, phases: np.ndarray, groups=None) -> dict:
    """Least squares of ``y (S, ...)`` on ``[1, cos p_j, sin p_j]``.

    ``phases (S, J)`` in radians (one column per cycle). Returns ``amp`` and
    ``phase`` of shape ``(J, ...)`` with ``y ~ mean + amp cos(p - phase)``,
    the complex amplitude ``z = a + i b`` (``a``, ``b`` the cos and sin
    coefficients) and ``r2 (...)``, the variance fraction the cycles explain.

    ``groups (S,)`` gives every group of samples its own intercept (the fit is
    done on data and regressors demeaned within each group). Use it with one
    group per window: the slow field is a different constant in every window,
    far larger than a tidal signal, and with a single intercept it leaks into
    the cycle through the window-mean of cos/sin. ``mean`` is then 0 and ``r2``
    refers to the within-group variance.
    """
    y = np.asarray(y, dtype=np.float64)
    ph = np.asarray(phases, dtype=np.float64).reshape(y.shape[0], -1)
    s, j = ph.shape
    yy = y.reshape(s, -1)
    X = np.concatenate([np.cos(ph), np.sin(ph)], axis=1)
    if groups is None:
        n_free = 1
        A = np.concatenate([np.ones((s, 1)), X], axis=1)
    else:
        groups = np.asarray(groups)
        ids, inv = np.unique(groups, return_inverse=True)
        n_free = ids.size
        cnt = np.bincount(inv).astype(np.float64)[:, None]
        gmean = lambda a: (np.add.reduceat(a[np.argsort(inv, kind="stable")],
                                           np.concatenate([[0], np.cumsum(cnt[:-1, 0]).astype(int)]),
                                           axis=0) / cnt)[inv]
        yy = yy - gmean(yy)
        A = X - gmean(X)
    if s < 2 * j + n_free + 1:
        raise ValueError(f"{s} samples cannot constrain {j} cycles "
                         f"and {n_free} intercept(s)")
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    resid = yy - A @ coef
    tot = ((yy - yy.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1.0 - (resid ** 2).sum(axis=0) / np.maximum(tot, 1e-300)
    off = 0 if groups is not None else 1
    a, b = coef[off:off + j], coef[off + j:]
    z = (a + 1j * b).reshape(j, *y.shape[1:])
    mean = coef[0] if groups is None else np.zeros(yy.shape[1])
    return {"amp": np.abs(z), "phase": np.angle(z), "z": z,
            "mean": mean.reshape(y.shape[1:]), "r2": r2.reshape(y.shape[1:])}


def complex_pattern_match(z_gen: np.ndarray, z_real: np.ndarray, mask=None) -> dict:
    """How a generated complex amplitude map matches the real one.

    ``amp_ratio`` = rms|z_gen| / rms|z_real|; ``coh`` = |<z_gen conj(z_real)>| /
    (rms rms), 1 when the maps agree up to one global phase; ``phase_deg`` is
    that global phase (positive = generated cycle lags).
    """
    m = _ocean(mask, z_gen.shape[-2:]) if z_gen.ndim >= 2 else slice(None)
    g, r = np.asarray(z_gen)[..., m], np.asarray(z_real)[..., m]
    rg = np.sqrt((np.abs(g) ** 2).mean())
    rr = np.sqrt((np.abs(r) ** 2).mean())
    c = (g * np.conj(r)).mean() / max(rg * rr, 1e-300)
    return {"amp_ratio": float(rg / max(rr, 1e-300)), "coh": float(np.abs(c)),
            "phase_deg": float(np.degrees(np.angle(c)))}


# ---------------------------------------------------------------------------
# uncertainty
# ---------------------------------------------------------------------------
def day_blocks(time_unix: np.ndarray, block_days: float = 5.0) -> np.ndarray:
    """Block id per window from its first timestamp: consecutive ``block_days``."""
    t = np.asarray(time_unix, dtype=np.float64)
    t = t.reshape(t.shape[0], -1)[:, 0]
    return np.floor((t - t.min()) / (86400.0 * block_days)).astype(np.int64)


def block_members(groups) -> list[np.ndarray]:
    """Window indices of each block, for :func:`resample_blocks`."""
    groups = np.asarray(groups)
    return [np.flatnonzero(groups == g) for g in np.unique(groups)]


def resample_blocks(members: list[np.ndarray], rng) -> np.ndarray:
    """One bootstrap draw: as many blocks as there are, with replacement."""
    pick = rng.integers(len(members), size=len(members))
    return np.concatenate([members[i] for i in pick])


def block_bootstrap(stat, n: int, groups=None, n_boot: int = 200, seed: int = 0,
                    ci: float = 0.9) -> tuple[float, float]:
    """``(lo, hi)`` of ``stat(idx)`` under resampling of whole blocks.

    ``stat`` takes an index array into the ``n`` windows and returns a scalar;
    ``groups (n,)`` assigns windows to blocks (default: each its own). Blocks,
    not windows, are drawn with replacement: windows a few hours or days apart
    see the same eddies and are not independent samples.
    """
    groups = np.arange(n) if groups is None else np.asarray(groups)
    members = block_members(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = resample_blocks(members, rng)
        v = stat(idx)
        if np.isfinite(v):
            vals.append(float(v))
    if len(vals) < 10:
        return float("nan"), float("nan")
    a = 100.0 * (1.0 - ci) / 2.0
    lo, hi = np.percentile(vals, [a, 100.0 - a])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def _smooth_field(n: int, beta: float, rng) -> np.ndarray:
    freq = np.fft.fftfreq(n)
    kx, ky = np.meshgrid(freq, freq)
    kmag = np.sqrt(kx ** 2 + ky ** 2)
    kmag[0, 0] = 1.0
    amp = kmag ** (-beta / 2.0)
    amp[0, 0] = 0.0
    f = np.real(np.fft.ifft2(amp * np.exp(1j * rng.uniform(0, 2 * np.pi, (n, n)))))
    return f / f.std()


def _selftest() -> None:
    rng = np.random.default_rng(0)
    dx = 1.8

    # 1. the batched PSD is eval.kernels.radial_psd
    tiles = rng.standard_normal((5, 64, 64)) + 3.0
    k, p = batched_radial_psd(tiles, dx)
    for i in range(5):
        kr, pr = K.radial_psd(tiles[i], dx)
        assert np.array_equal(k, kr) and np.allclose(p[i], pr, rtol=1e-10, atol=0)
    x = rng.standard_normal((3, 4, 96, 160))
    mask = np.ones((96, 160))
    kk, pp = psd_frames(x, mask, dx, tile=64, stride=32)
    kr, pr = K.mean_radial_psd(x[1], mask, dx, tile=64, stride=32)
    assert pp.shape == (3, 4, kk.size) and np.allclose(pp[1], pr, rtol=1e-10)
    print("[ok] batched_radial_psd / psd_frames reproduce eval.kernels.radial_psd / "
          "mean_radial_psd to 1e-10")

    # 2. AR(1) frames, white in space: correlation a^tau at every wavenumber
    a, n, t, s = 0.8, 96, 6, 64
    x = np.empty((n, t, s, s))
    x[:, 0] = rng.standard_normal((n, s, s))
    for i in range(1, t):
        x[:, i] = a * x[:, i - 1] + np.sqrt(1 - a ** 2) * rng.standard_normal((n, s, s))
    d = decorrelation(x, None, dx, tile=64)
    D = decorrelation_ratio(d["num"], d["den"])
    for li, lag in enumerate(d["lags"]):
        want = 1.0 - a ** lag
        assert abs(D[li].mean() - want) < 0.01, (lag, D[li].mean(), want)
        assert np.abs(D[li] - want).max() < 0.08
    ims = increment_ms(x)
    assert abs(np.sqrt(ims.mean()) - np.sqrt(2 * (1 - a))) < 0.01
    print("[ok] AR(1) frames: D(k, tau) = 1 - 0.8^tau at every k (lags 1..5); "
          "increment std sqrt(2(1-a))")

    # 3. smooth evolution vs flicker: D(k,2)/D(k,1) ~ 4 against ~ 1
    base = np.stack([_smooth_field(s, 3.0, rng) for _ in range(24)])
    drift = np.stack([_smooth_field(s, 3.0, rng) for _ in range(24)])
    tt = np.arange(t)[None, :, None, None]
    smooth = base[:, None] + 0.05 * tt * drift[:, None]
    d = decorrelation(smooth, None, dx, tile=64)
    D = decorrelation_ratio(d["num"], d["den"])
    r_smooth = float(np.median(D[1] / D[0]))
    noisy = smooth + 0.05 * rng.standard_normal(smooth.shape)
    d2 = decorrelation(noisy, None, dx, tile=64)
    D2 = decorrelation_ratio(d2["num"], d2["den"])
    hi = (1.0 / d2["k"]) < 8 * dx                       # the smallest scales
    r_flick = float(np.median(D2[1][hi] / D2[0][hi]))
    assert 3.8 < r_smooth < 4.1, r_smooth
    assert r_flick < 1.3, r_flick
    print(f"[ok] flicker detector: D(k,2)/D(k,1) = {r_smooth:.2f} for a smooth "
          f"drift, {r_flick:.2f} at small scales once white frame noise is added")

    # 4. rotary rate: clockwise rotation at omega is -omega, whatever the mean flow
    omega, dt = 8.5e-5, 3600.0
    amp = 0.2 + rng.random((8, 1, s, s))
    ph0 = rng.uniform(0, 2 * np.pi, (8, 1, s, s))
    ang = -omega * dt * np.arange(t)[None, :, None, None] + ph0
    u = amp * np.cos(ang) + 0.7
    v = amp * np.sin(ang) - 0.3
    c, p = rotary_pieces(u, v)
    rate, coh = rotary_rate(c, p, dt)
    assert abs(rate + omega) < 1e-9 and coh > 0.999, (rate, coh)
    c, p = rotary_pieces(rng.standard_normal(u.shape), rng.standard_normal(u.shape))
    rate_n, coh_n = rotary_rate(c, p, dt)
    # successive increments of white noise share one frame with opposite sign
    assert abs(abs(rate_n) * dt - np.pi) < 0.02 and abs(coh_n - 0.5) < 0.02, (rate_n, coh_n)
    c, p = rotary_pieces(v, u)                          # mirrored = anticlockwise
    assert rotary_rate(c, p, dt)[0] > 0
    print(f"[ok] rotary rate: clockwise rotation gives {rate:.2e} rad/s = -omega "
          f"with coherence {coh:.3f}; the mirror image is positive; white frame "
          f"noise reads as a half turn per step with coherence {coh_n:.2f}")

    # 5. harmonic fit recovers amplitude and phase maps, two cycles at once
    S = 96
    hours = np.sort(rng.uniform(0, 36 * 24, S))
    p_m2 = np.deg2rad(28.9841042 * hours)
    p_k1 = np.deg2rad(15.0410686 * hours)
    amp_map = 0.5 + rng.random((16, 16))
    pha_map = rng.uniform(-np.pi, np.pi, (16, 16))
    y = (1.3 + amp_map * np.cos(p_m2[:, None, None] - pha_map)
         + 0.2 * np.cos(p_k1[:, None, None] - 0.4)
         + 0.1 * rng.standard_normal((S, 16, 16)))
    fit = harmonic_fit(y, np.stack([p_m2, p_k1], axis=1))
    assert np.abs(fit["amp"][0] - amp_map).max() < 0.08
    assert np.abs(np.angle(np.exp(1j * (fit["phase"][0] - pha_map)))).max() < 0.15
    assert abs(float(fit["amp"][1].mean()) - 0.2) < 0.02 and float(fit["r2"].mean()) > 0.9
    cm = complex_pattern_match(fit["z"][0] * np.exp(1j * 0.3), fit["z"][0])
    assert abs(cm["amp_ratio"] - 1) < 1e-9 and abs(cm["coh"] - 1) < 1e-9
    assert abs(cm["phase_deg"] - np.degrees(0.3)) < 1e-6
    # windows of 6 hourly frames, each riding on its own large offset: one
    # intercept per window recovers the cycle, a single intercept does not
    nw, tw = 30, 6
    hw = 25.0 * np.arange(nw)[:, None] + np.arange(tw)[None, :]
    pw = np.deg2rad(28.9841042 * hw).ravel()
    gw = np.repeat(np.arange(nw), tw)
    offs = np.repeat(rng.standard_normal((nw, 16, 16)), tw, axis=0)
    yw = offs + 0.6 * np.cos(pw[:, None, None] - pha_map)
    f_g = harmonic_fit(yw, pw[:, None], groups=gw)
    f_1 = harmonic_fit(yw, pw[:, None])
    err_g = np.abs(f_g["z"][0] - 0.6 * np.exp(1j * pha_map)).max()
    err_1 = np.abs(f_1["z"][0] - 0.6 * np.exp(1j * pha_map)).max()
    assert err_g < 1e-9 and err_1 > 0.1, (err_g, err_1)
    try:
        harmonic_fit(y[:4], np.stack([p_m2, p_k1], axis=1)[:4])
    except ValueError:
        pass
    else:
        raise AssertionError("an under-determined fit was accepted")
    print("[ok] harmonic fit: M2 amplitude and phase maps recovered next to a K1 "
          "cycle; a global phase shift is read back by the pattern match; a "
          f"per-window intercept removes the slow field's leak (error {err_1:.2f} -> 0)")

    # 6. frame profile and the block bootstrap
    xp = rng.standard_normal((40, t, 16, 16)) * (1.0 + 0.5 * (np.arange(t) == 0))[None, :, None, None]
    prof = frame_profile(xp)
    assert abs(prof[0] - 1.5) < 0.05 and np.abs(prof[1:] - 1.0).max() < 0.05
    vals = rng.standard_normal(200) + 2.0
    lo, hi_ = block_bootstrap(lambda i: vals[i].mean(), 200, seed=1)
    assert lo < 2.0 < hi_ and (hi_ - lo) < 0.4
    groups = np.repeat(np.arange(10), 20)
    shared = np.repeat(rng.standard_normal(10), 20) + 2.0       # 10 independent blocks
    lo_b, hi_b = block_bootstrap(lambda i: shared[i].mean(), 200, groups, seed=1)
    lo_w, hi_w = block_bootstrap(lambda i: shared[i].mean(), 200, seed=1)
    assert (hi_b - lo_b) > 2.5 * (hi_w - lo_w)
    tb = day_blocks(1.5e9 + 86400.0 * np.array([[0.0], [0.5], [4.9], [5.1], [12.0]]), 5.0)
    assert tb.tolist() == [0, 0, 0, 1, 2]
    print(f"[ok] frame profile isolates an edge frame; block bootstrap covers the "
          f"mean and is {(hi_b - lo_b) / (hi_w - lo_w):.1f}x wider when windows "
          "share their block's state")
    print("kernels_video selftest passed")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        _selftest()
    else:
        print(__doc__)
