"""Grid of the run under analysis, for the sequence scripts (``sda_*``, ``niw_sda_*``, ``seq_*``).

Defaults are the native runs: 256x256 patches of 1.818 km pixels. A run on another grid sets

    ITC_COARSEN   native pixels per pixel of the run (2 for the 2x block-mean runs)
    ITC_N         pixels per side of the run's fields (128 for the cropped copy of a 2x run)

``pos`` in a samples file is the corner in the run's own pixels; ``cut`` takes the matching
piece of a native store frame, block-averaged to the run's grid.
"""
import os

DX_NATIVE = 1.8183302                                   # km
F = int(os.environ.get("ITC_COARSEN", "1"))
N = int(os.environ.get("ITC_N", "256"))
DX = DX_NATIVE * F                                      # km per pixel of the run


def cut(frame, y, x):
    """``(NY, NX)`` native frame -> the run's ``N x N`` patch with corner ``(y, x)``."""
    b = frame[y * F:(y + N) * F, x * F:(x + N) * F]
    return b if F == 1 else b.reshape(N, F, N, F).mean((1, 3))
