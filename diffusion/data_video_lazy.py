"""``ZarrVideoDataset`` without the preload: frames are read when a window asks.

:class:`diffusion.data_video.ZarrVideoDataset` loads every channel of the whole
record into RAM (about 66 GB and, on a cold page cache, most of an hour for the
gulfstream video configs). Training needs that; an evaluation that wants a few
dozen real windows does not. :class:`LazyVideoDataset` keeps the same API
(``window``, ``denormalize_window``, ``valid_days``, ``full_slices`` ...) and
reads one stored frame at a time, applying the same normalisation to it:

    log10 if lognormal -> minus the climatology at the frame's phase
    -> divide by the train-split anomaly std -> non-finite and land to 0

Two deliberate differences from the parent:

* the climatology and the std come from the cache and ONLY from the cache. A
  missing entry is an error, never a refit: a model must be evaluated against
  the statistics it was trained with, and fitting them is exactly the full read
  this class exists to avoid.
* ``norm_mode: anomaly`` only (what the video configs use).

    python -m diffusion.data_video_lazy --selftest          # needs the store
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .data import (_clim_key, _load_clim_cache, _log10_positive,
                   evaluate_climatology)
from .data_video import ZarrVideoDataset


class _LazyFrames:
    """Stands in for a preloaded ``(n, NY, NX)`` array: ``a[i, ysl, xsl]``.

    ``read(i)`` returns the normalised frame ``i``; the last ``keep`` frames are
    kept, so the T frames of a window and a repeated request cost one read each.
    """

    def __init__(self, read, n: int, ny: int, nx: int, keep: int = 16):
        self._read = read
        self.shape = (int(n), int(ny), int(nx))
        self._keep = int(keep)
        self._lru: OrderedDict[int, np.ndarray] = OrderedDict()

    def frame(self, i: int) -> np.ndarray:
        i = int(i)
        if not 0 <= i < self.shape[0]:
            raise IndexError(f"frame {i} outside [0, {self.shape[0]})")
        if i in self._lru:
            self._lru.move_to_end(i)
            return self._lru[i]
        f = self._read(i)
        self._lru[i] = f
        while len(self._lru) > self._keep:
            self._lru.popitem(last=False)
        return f

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            return self.frame(key)
        return self.frame(key[0])[key[1:]]


class LazyVideoDataset(ZarrVideoDataset):
    """Windows read on demand; statistics strictly from ``cfg.clim_cache``."""

    def _load_zscore(self):
        raise NotImplementedError("LazyVideoDataset supports norm_mode: anomaly only")

    def _load_anomaly(self):
        cfg, spec = self.cfg, self.spec
        base_train = np.array(sorted(spec.splits()["train"]), dtype=np.int64)
        base_train = base_train[base_train < self.t_end]
        if base_train.size == 0:
            raise ValueError("No train steps available: the cache key needs their count")
        cache = _load_clim_cache(cfg.clim_cache)
        if not cache:
            raise FileNotFoundError(
                f"climatology cache {cfg.clim_cache!r} is missing or empty")
        ocean_b = self.ocean.astype(bool)
        clim_vars = set(cfg.clim_vars)
        stats, clim, data = {}, {}, {}
        for v in self.needed:
            is_log = spec.is_log(v)
            seasonal = v in clim_vars
            n = self._cad_extent(v)
            m = self._vmap[v]
            if m is None:
                n_train = int(base_train.size)
            else:
                mapped = m[base_train]
                n_train = int(np.unique(mapped[mapped >= 0]).size)
            n_clim = n if cfg.clim_full_record else n_train
            key = _clim_key(spec.cache_key(v), seasonal, n, n_train,
                            mode=cfg.clim_mode, n_clim=n_clim)
            if key not in cache:
                raise KeyError(
                    f"no climatology for {v!r} in {cfg.clim_cache!r} (key {key!r}; "
                    f"the cache holds {sorted(cache)}). Point clim_cache / CACHE_DIR "
                    "at the cache the model was trained with; this loader does not "
                    "fit a new one.")
            coef, s = cache[key][0], float(cache[key][1])
            ang = self._cad_phase(v)
            cad = spec.cadence_of(v)

            def read(i, v=v, cad=cad, coef=coef, s=s, ang=ang, is_log=is_log):
                raw = np.asarray(spec.family.read(cad, v, i, i + 1), dtype=np.float32)
                arr = _log10_positive(raw).astype(np.float32) if is_log else raw.copy()
                arr -= evaluate_climatology(coef, ang[i:i + 1])
                arr /= s
                arr[~np.isfinite(arr)] = 0.0
                arr[:, ~ocean_b] = 0.0
                return arr[0]

            stats[v] = (coef, s, is_log)
            clim[v] = coef
            data[v] = _LazyFrames(read, n, self.NY, self.NX)
        return stats, clim, data

    def cache_fingerprint(self) -> dict:
        """Per-variable std and a hash of the climatology coefficients, for the
        metadata of anything computed from this dataset."""
        import hashlib
        out = {}
        for v in self.cfg.target:
            coef, s, _ = self.stats[v]
            h = hashlib.sha1(np.ascontiguousarray(coef).tobytes()).hexdigest()[:12]
            out[v] = {"std": float(s), "clim_sha1": h, "clim_terms": int(coef.shape[0])}
        return out


# ---------------------------------------------------------------------------
# selftest: same windows as the preloading dataset (reads the store)
# ---------------------------------------------------------------------------
def _selftest(config: str, max_days: int) -> None:
    import os
    import tempfile

    import torch

    from .config import load_config
    from .dataset_spec import resolve_spec
    from .video_prior import calendar_ctx, window_ctx

    with tempfile.TemporaryDirectory() as tmp:
        cfg = load_config(config, max_days=max_days)
        cfg.clim_cache = os.path.join(tmp, "_clim_cache.npz")
        cfg.norm_cache = os.path.join(tmp, "_norm_cache.json")
        spec = resolve_spec(cfg)

        try:
            LazyVideoDataset(cfg, split="train", spec=spec)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("a missing cache was not refused")
        print("[ok] with no cache the lazy dataset refuses to start (it never fits one)")

        full = ZarrVideoDataset(cfg, split="train", spec=spec)     # fits + writes the cache
        lazy = LazyVideoDataset(cfg, split="train", spec=spec)
        assert np.array_equal(full.valid_days, lazy.valid_days)
        for v in cfg.target:
            assert full.stats[v][1] == lazy.stats[v][1]
            assert np.array_equal(full.stats[v][0], lazy.stats[v][0])

        rng = np.random.default_rng(0)
        p = cfg.patch
        worst = 0.0
        for start in rng.choice(full.valid_days, size=4, replace=False):
            y0 = int(rng.integers(full.NY - p + 1))
            x0 = int(rng.integers(full.NX - p + 1))
            for ysl, xsl in ((slice(y0, y0 + p), slice(x0, x0 + p)), full.full_slices()):
                a, b = full.window(int(start), ysl, xsl), lazy.window(int(start), ysl, xsl)
                for k in a:
                    if k == "target":
                        worst = max(worst, float((a[k] - b[k]).abs().max()))
                    else:
                        assert torch.equal(a[k], b[k]), k
                phys = np.asarray(a["target"][:, 0])
                assert np.array_equal(
                    full.denormalize_window(cfg.target[0], phys, int(start), ysl, xsl),
                    lazy.denormalize_window(cfg.target[0], phys, int(start), ysl, xsl))
        # the climatology of one frame vs a chunk of frames goes through a
        # different BLAS path, so allow the last float32 bit
        assert worst < 2e-6, worst
        print(f"[ok] 4 windows x (patch, full frame): lazy == preloaded "
              f"(max |diff| of the normalised state {worst:.1e}), same ctx, same "
              "denormalisation")

        start = int(full.valid_days[3])
        ysl, xsl = slice(8, 8 + p), slice(16, 16 + p)
        item = lazy.window(start, ysl, xsl)
        c0 = window_ctx(item)
        c1 = calendar_ctx(cfg, lazy.t_unix[lazy.frames_of(start)], lazy.lon[ysl, xsl])
        for k in c0:
            assert torch.allclose(c0[k], c1[k], atol=1e-6), k
        print("[ok] calendar_ctx(timestamps, lon) equals the ctx of the store window")

        bad = load_config(config, max_days=max_days - 1)
        bad.clim_cache = cfg.clim_cache
        try:
            LazyVideoDataset(bad, split="train", spec=spec)
        except KeyError:
            pass
        else:
            raise AssertionError("a cache without the needed entry was not refused")
        print("[ok] a cache fitted for another record length is refused, not refitted")
        fp = lazy.cache_fingerprint()
        assert set(fp) == set(cfg.target)
    print("data_video_lazy selftest passed")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config", default="diffusion/configs/video_smoke.yaml")
    ap.add_argument("--max-days", type=int, default=48)
    args = ap.parse_args()
    if args.selftest:
        _selftest(args.config, args.max_days)
    else:
        print(__doc__)
