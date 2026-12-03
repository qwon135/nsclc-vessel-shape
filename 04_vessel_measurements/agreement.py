"""Agreement between pathologist and predicted outlines (IoU-matched pairs, ICC) and
robustness to shrinking or growing the predicted outlines."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import MATCH_IOU, MPP, SHIFT_UM  # noqa: E402
from vessel_shape import vessel_shape  # noqa: E402

DESCRIPTORS = ["elongation", "irregularity", "concavity", "diameter_um"]


def iou(a, b):
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    inter = pa.intersection(pb).area
    return inter / (pa.area + pb.area - inter) if inter else 0.0


def pairs(gt_outlines, pred_outlines):
    for g in gt_outlines:
        scores = [iou(g, p) for p in pred_outlines]
        if scores and max(scores) >= MATCH_IOU:
            yield g, pred_outlines[int(np.argmax(scores))]


def icc_a1(a, b):
    """Two-way, absolute agreement, single measurement."""
    X = np.c_[a, b].astype(float)
    n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def outline_agreement(patches):
    """patches: iterable of (patch id, pathologist outlines, predicted outlines)."""
    rows = []
    for pid, gt, pred in patches:
        for g, p in pairs(gt, pred):
            vg, vp = vessel_shape(g), vessel_shape(p)
            if vg is None or vp is None:
                continue
            rows.append({"patch": pid, **{f"gt_{m}": vg[m] for m in DESCRIPTORS}, **{f"ai_{m}": vp[m] for m in DESCRIPTORS}})
    d = pd.DataFrame(rows)
    d["gt_diameter_um"], d["ai_diameter_um"] = np.log(d.gt_diameter_um), np.log(d.ai_diameter_um)
    means = d.groupby("patch").mean()
    return {m: dict(icc_vessel=icc_a1(d[f"gt_{m}"], d[f"ai_{m}"]),
                    icc_patch_mean=icc_a1(means[f"gt_{m}"], means[f"ai_{m}"])) for m in DESCRIPTORS}


def shift(outline, px):
    g = Polygon(outline).buffer(px)
    if g.is_empty:
        return None
    if g.geom_type != "Polygon":
        g = max(g.geoms, key=lambda q: q.area)
    return np.asarray(g.exterior.coords)[:-1]


def boundary_shift(outlines):
    px = SHIFT_UM / MPP
    keep = [o for o in outlines
            if all(q is not None and vessel_shape(q) is not None for q in (o, shift(o, -px), shift(o, px)))]
    base = pd.DataFrame([vessel_shape(o) for o in keep])
    out = {}
    for sign, name in ((-1, "shrink"), (1, "grow")):
        shifted = pd.DataFrame([vessel_shape(shift(o, sign * px)) for o in keep])
        out[name] = {m: spearmanr(base[m], shifted[m]).correlation for m in DESCRIPTORS}
    return out
