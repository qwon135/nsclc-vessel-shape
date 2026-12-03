"""Kaplan–Meier analysis and the TCGA cohort.

python km_and_tcga.py --table patients.csv --tcga tcga.csv --out results/
tcga.csv: dfi_time (months), dfi_event, site, age, sex, stage, histology, measurement columns
"""
import sys
from pathlib import Path

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cox_models import MEASUREMENTS, censor, fit  # noqa: E402
from params import TCGA_COVARIATES, TCGA_MIN_SITE_SLIDES  # noqa: E402


def km_median_split(d, m, time="time", event="event", cut=None):
    """cut: median used for the split (default: median of d)."""
    high = d[m] > (d[m].median() if cut is None else cut)   # above vs at or below the median
    curves = {name: KaplanMeierFitter().fit(d.loc[k, time], d.loc[k, event], label=name)
              for name, k in (("above median", high), ("at or below median", ~high))}
    p = logrank_test(d.loc[high, time], d.loc[~high, time], d.loc[high, event], d.loc[~high, event]).p_value
    return curves, p


def median_follow_up(d, time="time", event="event"):
    return KaplanMeierFitter().fit(d[time], 1 - d[event]).median_survival_time_      # reverse KM


def standardize_within_site(d, cols):
    n = d.groupby("site").site.transform("size")
    site = d.site.where(n >= TCGA_MIN_SITE_SLIDES, "pooled")
    d = d.copy()
    d[cols] = d.groupby(site)[cols].transform(lambda x: (x - x.mean()) / x.std())
    return d


def tcga(d):
    """d: one row per patient; dfi_time (months), dfi_event, site, age, sex, stage, histology, measurements."""
    d = standardize_within_site(censor(d, time="dfi_time", event="dfi_event"), MEASUREMENTS)
    cox = {m: fit(d, [m], covariates=TCGA_COVARIATES, strata=None, time="dfi_time", event="dfi_event").summary.loc[m]
           for m in MEASUREMENTS}
    km = km_median_split(d, "elongation", time="dfi_time", event="dfi_event")
    return cox, km


if __name__ == "__main__":
    import argparse
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--tcga")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = censor(pd.read_csv(a.table))
    pd.Series({m: km_median_split(d, m)[1] for m in MEASUREMENTS}, name="logrank_p").to_csv(out / "km_logrank.csv")
    stage1 = d[(d.stage == "I") & (d.adjuvant == "no")]          # stage I without adjuvant therapy, cohort median
    pd.Series({"elongation_logrank_p": km_median_split(stage1, "elongation", cut=d.elongation.median())[1]}).to_csv(
        out / "km_stage1_no_adjuvant.csv")
    pd.Series({"median_follow_up_months": median_follow_up(d)}).to_csv(out / "follow_up.csv")
    if a.tcga:
        cox, km = tcga(pd.read_csv(a.tcga))
        pd.DataFrame(cox).T.to_csv(out / "tcga_cox.csv")
        pd.Series({"elongation_logrank_p": km[1]}).to_csv(out / "tcga_km.csv")
