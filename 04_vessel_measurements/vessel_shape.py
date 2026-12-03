"""Shape and size of a vessel outline.

  elongation    1 - b/a (axes of the ellipse with the same second-order moments)
  irregularity  P / P_ellipse (smooth ellipse with the same area and axis ratio)
  concavity     1 - A / A_hull
  diameter      2 sqrt(A / pi), um
"""
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import MPP  # noqa: E402


def second_moments(poly):
    """Area and central second moments (mxx, myy, mxy) of a closed polygon (Green's theorem)."""
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2
    cx, cy = ((x + x1) * cr).sum() / (6 * a), ((y + y1) * cr).sum() / (6 * a)
    mxx = ((x * x + x * x1 + x1 * x1) * cr).sum() / (12 * a) - cx * cx
    myy = ((y * y + y * y1 + y1 * y1) * cr).sum() / (12 * a) - cy * cy
    mxy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * cr).sum() / (24 * a) - cx * cy
    return abs(a), mxx, myy, mxy


def axis_ratio(mxx, myy, mxy):
    """b/a of the ellipse with the same second moments (sqrt of the eigenvalue ratio)."""
    half_tr, det = (mxx + myy) / 2, mxx * myy - mxy * mxy
    disc = np.sqrt(max(half_tr ** 2 - det, 0.0))
    return np.sqrt(max(half_tr - disc, 0.0) / (half_tr + disc))


def ellipse_perimeter(area, ratio):
    """Ramanujan's approximation."""
    a = np.sqrt(area / (np.pi * ratio))
    b = ratio * a
    return np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))


def vessel_shape(outline):
    g = Polygon(outline).buffer(0)
    if g.geom_type != "Polygon":
        g = max(g.geoms, key=lambda q: q.area)
    if g.is_empty or g.area == 0:
        return None
    p = np.asarray(g.exterior.coords)[:-1]
    area, mxx, myy, mxy = second_moments(p)
    r = axis_ratio(mxx, myy, mxy)
    return dict(
        area_px=area,
        centroid=(g.centroid.x, g.centroid.y),
        elongation=1 - r,
        irregularity=g.length / ellipse_perimeter(area, r),
        concavity=1 - area / g.convex_hull.area,
        diameter_um=2 * np.sqrt(area / np.pi) * MPP,
    )
