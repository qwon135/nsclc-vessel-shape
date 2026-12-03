"""Univariable models, group comparisons, interactions, Harrell's C and sensitivity analyses of elongation.

python supporting_analyses.py --table patients.csv --out results/
(recurrence-or-death columns: time_rd, event_rd)
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy.stats import mannwhitneyu, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cox_models import censor, design, fit, lr_test, standardize, with_reference  # noqa: E402
from params import CLINICAL, FOLLOW_UP_INTERVALS, N_BOOT  # noqa: E402

M = "elongation"
SUBGROUP_VARS = ["histology", "stage", "egfr", "adjuvant", "resection_extent"]


def without(*names):
    return [c for c in CLINICAL if c not in names]


def univariable(d):
    out = {M: fit(d, [M], covariates=[]).summary}
    out.update({v: fit(d, [], covariates=[v]).summary for v in CLINICAL})
    return out


def group_comparisons(d):
    out = {}
    for v in ("histology", "stage", "egfr"):
        for a, b in combinations([g for g in d[v].dropna().unique() if g not in ("other", "unknown")], 2):
            out[(v, a, b)] = mannwhitneyu(d.loc[d[v] == a, M], d.loc[d[v] == b, M], alternative="two-sided").pvalue
    return out


def interaction(d, by):
    levels = sorted(d[by].unique())[1:]
    d = d.assign(**{f"{M}_x_{lv}": d[M] * (d[by] == lv) for lv in levels})
    inter = [f"{M}_x_{lv}" for lv in levels]
    full, reduced = fit(d, [M] + inter), fit(d, [M])   # institution main effect is carried by the strata
    return lr_test(full, reduced, df=len(inter))


# ── discrimination ──
MODELS = {"clinical": ([], CLINICAL), "elongation": ([M], []),
          "clinical + elongation": ([M], CLINICAL), "clinical + vessel density": (["vessel_density"], CLINICAL)}


def harrell_c(d):
    out = {}
    for name, (terms, covs) in MODELS.items():
        model = fit(d, terms, covariates=covs)
        x = design(d, terms, covs, ["time", "event", "institution"])
        out[name] = concordance_index(d.time, -model.predict_partial_hazard(x), d.event)
    return out


def c_statistics(d, seed=0):
    est = harrell_c(d)
    rng = np.random.default_rng(seed)
    boot = pd.DataFrame([harrell_c(d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True))
                         for _ in range(N_BOOT)])
    for name in ("clinical + elongation", "clinical + vessel density"):
        boot[f"{name} - clinical"] = boot[name] - boot["clinical"]
        est[f"{name} - clinical"] = est[name] - est["clinical"]
    return pd.DataFrame({"C": est, "ci_low": boot.quantile(0.025), "ci_high": boot.quantile(0.975)})


# ── sensitivity analyses ──
def hr(model, term=M):
    return model.summary.loc[term, ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]


def sensitivity(raw):
    cols = [M, "log_diameter", "vessel_density"]
    d = standardize(censor(raw), cols)
    out = {"primary": hr(fit(d, [M])),
           "+ vessel density": hr(fit(d, [M, "vessel_density"])),
           "+ vessel density + diameter": hr(fit(d, [M, "vessel_density", "log_diameter"]))}
    for var in SUBGROUP_VARS:
        for level, g in d.groupby(var):
            out[f"{var} = {level}"] = hr(fit(g, [M], covariates=without(var)))
    s1 = d[(d.stage == "I") & (d.adjuvant == "no")]
    out["stage I, no adjuvant therapy"] = hr(fit(s1, [M], covariates=without("stage", "adjuvant")))
    rd = standardize(censor(raw, time="time_rd", event="event_rd"), cols)      # recurrence or death
    out["recurrence or death"] = hr(fit(rd, [M], time="time_rd", event="event_rd"))
    out["no 60-month cap"] = hr(fit(standardize(raw, cols), [M]))
    out["complete case: EGFR known"] = hr(fit(d[d.egfr != "unknown"], [M]))
    out["complete case: EGFR and adjuvant known"] = hr(fit(d[(d.egfr != "unknown") & (d.adjuvant != "unknown")], [M]))
    out["multiple imputation"] = multiple_imputation(d)
    for a, b in FOLLOW_UP_INTERVALS:
        out[f"follow-up {a}–{b} months"] = hr(fit(interval(d, a, b), [M]))
    for inst, g in d.groupby("institution"):
        out[f"within {inst}"] = hr(fit(g, [M], strata=None))
        out[f"without {inst}"] = hr(fit(d[d.institution != inst], [M]))
    return pd.DataFrame(out).T


def interval(d, start, end):
    """Patients at risk at `start`, followed from `start` and censored at `end`."""
    g = d[d.time > start].copy()
    g["event"] = ((g.event == 1) & (g.time <= end)).astype(int)
    g["time"] = g.time.clip(upper=end) - start
    return g


def multiple_imputation(d, m=20, seed=0):
    """Unknown EGFR status and adjuvant therapy imputed by chained equations; Rubin's rules."""
    from statsmodels.imputation.mice import MICEData
    x = with_reference(d)
    for c in ("egfr", "adjuvant"):
        codes = x[c].cat.set_categories([k for k in x[c].cat.categories if k != "unknown"]).cat.codes.astype(float)   # reference = 0
        x[c] = np.where(codes < 0, np.nan, codes)
    num = pd.get_dummies(x[["time", "event", M, "age", "sex", "histology", "stage", "smoking",
                            "resection_extent", "egfr", "adjuvant"]], drop_first=True, dtype=float)
    imp = MICEData(num)
    est, var = [], []
    np.random.seed(seed)
    for _ in range(m):
        imp.update_all()
        y = imp.data.round({"egfr": 0, "adjuvant": 0}).assign(institution=d.institution.values)
        r = fit(y, [M], covariates=[c for c in num.columns if c not in ("time", "event", M)])
        est.append(r.params_[M]); var.append(r.standard_errors_[M] ** 2)
    q, u, b = np.mean(est), np.mean(var), np.var(est, ddof=1)
    se = np.sqrt(u + (1 + 1 / m) * b)
    return pd.Series({"exp(coef)": np.exp(q), "exp(coef) lower 95%": np.exp(q - 1.96 * se),
                      "exp(coef) upper 95%": np.exp(q + 1.96 * se), "p": 2 * norm.sf(abs(q / se))})


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(a.table)
    d = standardize(censor(raw), [M, "log_diameter", "vessel_density"])
    pd.concat(univariable(d)).to_csv(out / "univariable.csv")
    pd.Series(group_comparisons(d)).to_csv(out / "mann_whitney.csv")
    pd.DataFrame({by: interaction(d, by) for by in ("histology", "institution")}, index=["lr_stat", "p"]).T.to_csv(out / "interactions.csv")
    c_statistics(d).to_csv(out / "harrell_c.csv")
    sensitivity(raw).to_csv(out / "sensitivity.csv")
