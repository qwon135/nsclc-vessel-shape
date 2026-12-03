"""Comparison of the H&E vessel segmentation with same-section molecular data (Xenium lung, Orion colorectal)."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from shapely.geometry import Point, Polygon
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import LYMPH_MIN_TRANSCRIPTS, LYMPH_ZONE_UM, TOP_MARKER_FRACTION  # noqa: E402


def cell_auroc(cells, vessel_prob):
    """cells: x_px, y_px, endothelial (blood endothelial transcript share or CD31 intensity);
    vessel_prob: vessel probability map from 02_vessel_segmentation/infer.py --prob."""
    p = vessel_prob[cells.y_px.astype(int), cells.x_px.astype(int)]
    top = cells.endothelial >= cells.endothelial.quantile(1 - TOP_MARKER_FRACTION)
    return roc_auc_score(top, p)


def signed_distance_um(points, outlines, mpp):
    """Distance to the nearest outline (negative inside a vessel)."""
    polys = [Polygon(o) for o in outlines]
    out = []
    for x, y in points:
        pt = Point(x, y)
        d = min(p.exterior.distance(pt) for p in polys)
        out.append(-d * mpp if any(p.contains(pt) for p in polys) else d * mpp)
    return np.array(out)


def distance_profile(cells, outlines, mpp, markers, bins_um):
    d = signed_distance_um(cells[["x_px", "y_px"]].values, outlines, mpp)
    return cells.groupby(np.digitize(d, bins_um))[markers].mean()


def density_correlation(vessel_xy_um, marker_cell_xy_um, in_area, side):
    """Spearman correlation of vessel and endothelial-marker cell densities across square regions of
    side `side` um; in_area(square index, side) -> True for squares inside the tumor region."""
    key = lambda xy: [tuple(k) for k in (np.asarray(xy) // side).astype(int)]  # noqa: E731
    squares = sorted({k for k in key(marker_cell_xy_um) if in_area(k, side)})
    area_mm2 = (side / 1000) ** 2
    count = lambda xy: np.array([key(xy).count(s) for s in squares]) / area_mm2  # noqa: E731
    return spearmanr(count(vessel_xy_um), count(marker_cell_xy_um)).correlation


def lymphatic_predominant(transcripts_by_vessel, lymphatic, pan_endothelial):
    """transcripts_by_vessel: per vessel, genes of transcripts inside the outline and within
    LYMPH_ZONE_UM outside it. Returns count, total and Wilson 95% CI."""
    flags = []
    for genes in transcripts_by_vessel:
        n_l = sum(g in lymphatic for g in genes)
        n_p = sum(g in pan_endothelial for g in genes)
        flags.append(n_l >= LYMPH_MIN_TRANSCRIPTS and n_l > n_p)
    k, n = int(np.sum(flags)), len(flags)
    return k, n, proportion_confint(k, n, method="wilson")
