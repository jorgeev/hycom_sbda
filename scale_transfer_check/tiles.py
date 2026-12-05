"""Tiles of the scale-transfer check.

Every tile is 256x256 pixels and comes from a 512x512 box of a full frame:

* ``native``: one of the box's four quadrants (466 km footprint), pixel = 1.8 km
* ``mean2``:  2x2 block mean of the whole box (931 km footprint), pixel = 3.6 km
* ``skip2``:  every second pixel of the whole box (931 km footprint), pixel = 3.6 km
"""
import numpy as np

N = 256
BOX = 2 * N
VARIANTS = ("native", "mean2", "skip2")


def box_origins(h, w):
    """Top-left corners of the 512 boxes: 2 rows x 3 columns spread over the frame."""
    ys = sorted({0, h - BOX})
    xs = sorted({int(round(x / 2)) * 2 for x in np.linspace(0, w - BOX, 3)})
    return [(y, x) for y in ys for x in xs]


def tile_list(n_frames, h, w, variant, limit_boxes=None):
    """Rows ``(frame, box, quadrant, y0, x0)``; ``native`` has four rows per box."""
    boxes = [(f, b, y, x) for f in range(n_frames) for b, (y, x) in enumerate(box_origins(h, w))]
    if limit_boxes:
        boxes = boxes[:limit_boxes]
    quads = range(4) if variant == "native" else (0,)
    return np.array([(f, b, q, y, x) for f, b, y, x in boxes for q in quads], dtype=np.int64)


def cut(a, y0, x0, variant, q=0):
    """``a (..., H, W)`` -> ``(..., 256, 256)``. ``mean2`` of a 0/1 mask is the valid fraction."""
    b = a[..., y0:y0 + BOX, x0:x0 + BOX]
    if variant == "native":
        dy, dx = divmod(int(q), 2)
        return b[..., dy * N:(dy + 1) * N, dx * N:(dx + 1) * N]
    if variant == "skip2":
        return b[..., ::2, ::2]
    if variant == "mean2":
        return b.reshape(*b.shape[:-2], N, 2, N, 2).mean((-3, -1))
    raise ValueError(variant)


def cut_mask(mask, y0, x0, variant, q=0):
    """Pixels of the tile whose every source pixel is valid ocean."""
    return cut(mask.astype(np.float32), y0, x0, variant, q) > 0.999
