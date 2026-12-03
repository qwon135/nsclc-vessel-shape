"""Cells around vessels and vessel-wall marker profiles."""
import sys
from pathlib import Path

import numpy as np
import statsmodels.formula.api as smf
from scipy.stats import norm
from shapely.geometry import Point, Polygon
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import PERIVASCULAR_UM, PSEUDOCOUNT, RING_UM, WALL_UM  # noqa: E402

SHAPES = ["elongation", "irregularity", "concavity"]


def zone(outline, outer_um, mpp, inner_um=0, include_vessel=False):
    p = Polygon(outline)
    z = p.buffer(outer_um / mpp)
    return z if include_vessel else z.difference(p.buffer(inner_um / mpp) if inner_um else p)


def cell_shares(outline, cells, mpp, width_um=PERIVASCULAR_UM[1], types=("tumor_epithelium", "immune")):
    z = zone(outline, width_um, mpp)
    inside = cells[[z.contains(Point(x, y)) for x, y in cells[["x_px", "y_px"]].values]]
    return {t: (inside.cell_type == t).mean() if len(inside) else np.nan for t in types}


def wall_score(transcripts, outline, mpp, subtype_genes, pan_genes):
    """Missing (NaN) when the gene set is absent from the section panel."""
    if not len(subtype_genes):
        return np.nan
    z = zone(outline, WALL_UM, mpp, include_vessel=True)
    genes = transcripts[[z.contains(Point(x, y)) for x, y in transcripts[["x_px", "y_px"]].values]].gene
    return np.log2((genes.isin(subtype_genes).sum() + PSEUDOCOUNT) / (genes.isin(pan_genes).sum() + PSEUDOCOUNT))


def ring_score(transcripts, outline, mpp, gene_set, density_per_mm2, tissue):
    """log2((observed + 0.5) / (expected + 0.5)) in the ring 10–30 um outside the outline;
    expected = tissue area within the ring x section-wide transcript density of the gene set.
    tissue: shapely geometry of the section tissue (pixels). Missing (NaN) when the gene set is absent from the section panel."""
    if not len(gene_set):
        return np.nan
    z = zone(outline, RING_UM[1], mpp, inner_um=RING_UM[0]).intersection(tissue)
    genes = transcripts[[z.contains(Point(x, y)) for x, y in transcripts[["x_px", "y_px"]].values]].gene
    expected = density_per_mm2 * z.area * (mpp / 1000) ** 2
    return np.log2((genes.isin(gene_set).sum() + PSEUDOCOUNT) / (expected + PSEUDOCOUNT))


def mixed_model(vessels, share, shape):
    """vessels: one row per vessel (standardized shape, log_diameter, group = section or patient)."""
    return smf.mixedlm(f"{share} ~ {shape} + log_diameter", vessels, groups=vessels["group"]).fit()


def pooled_wall_associations(vessels, scores):
    """Per-section regression, inverse-variance pooling, Benjamini–Hochberg across scores.
    Sections where a score is missing (gene set absent from the panel) are left out for that score."""
    out = []
    for shape in SHAPES:
        for s in scores:
            fits = [smf.ols(f"{s} ~ {shape} + log_diameter", g).fit()
                    for _, g in vessels.groupby("section") if g[s].notna().any()]
            b = np.array([f.params[shape] for f in fits])
            w = 1 / np.array([f.bse[shape] ** 2 for f in fits])
            est, se = (w * b).sum() / w.sum(), np.sqrt(1 / w.sum())
            out.append(dict(shape=shape, score=s, estimate=est, se=se, p=2 * norm.sf(abs(est / se))))
    for shape in SHAPES:
        idx = [i for i, r in enumerate(out) if r["shape"] == shape]
        q = multipletests([out[i]["p"] for i in idx], method="fdr_bh")[1]
        for i, qi in zip(idx, q):
            out[i]["q"] = qi
    return out
