"""Elongation and pathology findings (AUMC).

python pathology_findings.py --table aumc_patients.csv --out results/
Finding columns: "present", "absent", "not reported" or "not applicable".
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cox_models import censor, fit, standardize  # noqa: E402
from params import CLINICAL  # noqa: E402

M = "elongation"
PATTERNS = ["lepidic", "acinar", "papillary", "micropapillary", "solid"]
FINDING_GROUPS = {
    "IASLC grade 3": ["iaslc_grade3"],
    "solid or micropapillary predominant": ["solid_or_micropapillary"],
    "LVI, VPI, STAS": ["lymphovascular_invasion", "visceral_pleural_invasion", "stas"],
}
FINDINGS = sum(FINDING_GROUPS.values(), [])


def comparisons(d):
    g = d[d.iaslc_grade.isin([1, 2, 3])]
    grade = mannwhitneyu(g.loc[g.iaslc_grade < 3, M], g.loc[g.iaslc_grade == 3, M], alternative="two-sided").pvalue
    pattern = kruskal(*[d.loc[d.predominant_pattern == p, M] for p in PATTERNS]).pvalue
    return grade, pattern


def code_findings(d):
    """present = 1; absent, not reported and not applicable = 0; plus not-reported indicators."""
    x = d.copy()
    for f in FINDINGS:
        x[f"{f}_not_reported"] = (d[f] == "not reported").astype(float)
        x[f] = (d[f] == "present").astype(float)
    return x


def sequential(d):
    """Unadjusted, + clinical variables, then each group of findings added to the model of the row above;
    last row: all findings with not reported as separate categories."""
    x = code_findings(standardize(censor(d), [M]))
    out, covs = {"unadjusted": fit(x, [M], covariates=[], strata=None).summary.loc[M]}, list(CLINICAL)
    out["+ clinical variables"] = fit(x, [M], covariates=covs, strata=None).summary.loc[M]
    for name, group in FINDING_GROUPS.items():
        covs = covs + group
        out[f"+ {name}"] = fit(x, [M], covariates=covs, strata=None).summary.loc[M]
    nr = [f"{f}_not_reported" for f in FINDINGS if x[f"{f}_not_reported"].any()]
    out["not reported as separate categories"] = fit(x, [M], covariates=covs + nr, strata=None).summary.loc[M]
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.table)
    pd.Series(dict(zip(["grade_mann_whitney_p", "pattern_kruskal_p"], comparisons(d)))).to_csv(out / "pathology_comparisons.csv")
    pd.DataFrame(sequential(d)).T.to_csv(out / "pathology_cox.csv")
