"""Cox models for the recurrence-free interval (stratified by institution, clinical covariates, HR per 1 SD).

python cox_models.py --table patients.csv --out results/
patients.csv: time (months), event, institution, clinical columns (params.CLINICAL), measurement columns
"""
import sys
from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import CLINICAL, HORIZON_MONTHS, REFERENCE  # noqa: E402

MEASUREMENTS = ["elongation", "irregularity", "concavity", "log_diameter", "vessel_density"]
SHAPES = ["elongation", "irregularity", "concavity"]


def censor(d, horizon=HORIZON_MONTHS, time="time", event="event"):
    d = d.copy()
    over = d[time] > horizon
    d.loc[over, event], d.loc[over, time] = 0, horizon
    return d


def standardize(d, cols):
    d = d.copy()
    d[cols] = (d[cols] - d[cols].mean()) / d[cols].std()
    return d


def with_reference(c):
    """Categorical covariates with the reference level of params.REFERENCE first."""
    c = c.copy()
    for k in c.columns:
        if k in REFERENCE and not pd.api.types.is_numeric_dtype(c[k]):
            c[k] = pd.Categorical(c[k], categories=[REFERENCE[k]] + sorted(set(c[k].dropna()) - {REFERENCE[k]}))
    return c


def design(d, terms, covariates, keep):
    """Dummy-code categorical covariates against the reference levels in params.REFERENCE; numeric columns as is."""
    parts = [d[list(keep)], d[list(terms)]]
    if covariates:
        parts.append(pd.get_dummies(with_reference(d[list(covariates)]), drop_first=True, dtype=float))
    return pd.concat(parts, axis=1)


def fit(d, terms, covariates=CLINICAL, strata="institution", time="time", event="event"):
    keep = [time, event] + ([strata] if strata else [])
    x = design(d, terms, covariates, keep)
    return CoxPHFitter().fit(x, time, event, strata=[strata] if strata else None)


def lr_test(full, reduced, df=1):
    stat = 2 * (full.log_likelihood_ - reduced.log_likelihood_)
    return stat, chi2.sf(stat, df)


def joint_model(d, terms):
    full = fit(d, terms)
    p = {t: lr_test(full, fit(d, [u for u in terms if u != t]))[1] for t in terms}
    return full.summary.loc[terms, ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%"]].assign(lr_p=pd.Series(p))


def main(d):
    """d: one row per patient; time (months), event (recurrence), institution, clinical columns, measurements."""
    d = standardize(censor(d), MEASUREMENTS)
    single = pd.DataFrame({m: fit(d, [m]).summary.loc[m] for m in MEASUREMENTS}).T
    single["q_bh"] = multipletests(single["p"], method="fdr_bh")[1]
    unadjusted = pd.DataFrame({m: fit(d, [m], covariates=[]).summary.loc[m] for m in MEASUREMENTS}).T
    joint_shape = joint_model(d, SHAPES)
    joint_all = joint_model(d, SHAPES + ["log_diameter", "vessel_density"])
    primary = fit(d, ["elongation"])
    ph = proportional_hazard_test(primary, design(d, ["elongation"], CLINICAL, ["time", "event", "institution"]),
                                  time_transform="rank")
    return dict(single=single, unadjusted=unadjusted, joint_shape=joint_shape, joint_all=joint_all, ph=ph)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    res = main(pd.read_csv(a.table))
    for name in ("single", "unadjusted", "joint_shape", "joint_all"):
        res[name].to_csv(Path(a.out) / f"{name}.csv")
    res["ph"].summary.to_csv(Path(a.out) / "proportional_hazards.csv")
