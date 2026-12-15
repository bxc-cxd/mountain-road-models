import json
import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2, norm

from . import core, models
from .config import folder

Z975 = norm.ppf(0.975)
OUT = folder("models")


def result_row(name: str, result, term: str, *, scale: str = "irr") -> dict:
    beta = float(result.params[term])
    se = float(result.bse[term])
    low = beta - Z975 * se
    high = beta + Z975 * se
    if scale == "irr":
        estimate, ci_low, ci_high = (math.exp(beta), math.exp(low), math.exp(high))
    else:
        estimate, ci_low, ci_high = (beta, low, high)
    return {
        "analysis": name,
        "term": term,
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "coefficient": beta,
        "std_error": se,
        "p_value": float(result.pvalues[term]),
        "n_obs": int(result.nobs),
        "converged": bool(getattr(result, "converged", True)),
    }


def positive_segment_panel(panel: pd.DataFrame) -> pd.DataFrame:
    totals = panel.groupby("segment")["y"].sum()
    return panel.loc[panel["segment"].isin(totals[totals.gt(0)].index)].copy()


def main():
    from .config import require_inputs

    require_inputs("comparisons")
    p = pd.read_pickle(folder("cache") / "panel.pkl")
    baseline = pd.read_pickle(folder("cache") / "baseline.pkl")
    fe = positive_segment_panel(p)
    rows = []
    r = core.fit_poisson("y ~ D + C(segment) + C(calendar)", fe)
    rows.append(result_row("Segment and calendar-month FE PPML", r, "D"))
    r_fe_se = rows[0]["std_error"]
    threshold = baseline.pre_crashes.quantile(0.9)
    trim = fe[fe.segment.isin(baseline.loc[baseline.pre_crashes.le(threshold), "segment"])]
    rt = core.fit_poisson("y ~ D + C(segment) + C(calendar)", trim)
    rows.append(result_row("FE PPML excluding top common-pre crash decile", rt, "D"))
    placebo = fe.copy()
    placebo["placebo_12m"] = (
        placebo.treated.eq(1) & placebo.event_time.ge(-12) & placebo.event_time.lt(0)
    ).astype(int)
    rp = core.fit_poisson("y ~ D + placebo_12m + C(segment) + C(calendar)", placebo)
    rows.append(
        result_row(
            "Placebo 12 months early, actual treatment retained", rp, "placebo_12m", scale="coefficient"
        )
    )
    pd.DataFrame(rows).to_csv(OUT / "comparisons.csv", index=False)
    history = baseline.set_index("segment").pre_crashes.gt(0)
    p["history"] = p.segment.map(history).astype(int)
    counts = p.groupby(["treated", "history", "D"]).agg(
        segments=("segment", "nunique"), segment_months=("y", "size"), crashes=("y", "sum")
    )
    counts.to_csv(OUT / "history counts.csv")
    alpha = json.loads((OUT / "run metadata.json").read_text())["alpha"]
    r = smf.gee(
        models.TREND + " + history + treated:history + D:history + time_after:history",
        groups="segment",
        data=p,
        family=sm.families.NegativeBinomial(alpha=alpha),
        cov_struct=sm.cov_struct.Independence(),
        offset=p.log_exposure,
        weights=p.overlap_weight,
    ).fit(maxiter=500)
    assert r.converged
    m = float(np.average(p.loc[p.D.eq(1), "time_after"], weights=p.loc[p.D.eq(1), "overlap_weight"]))

    def contrast(label, weights):
        c = pd.Series(0.0, index=r.params.index)
        for k, v in weights.items():
            c[k] = v
        b = float(c @ r.params)
        se = float(np.sqrt(c @ r.cov_params() @ c))
        return dict(
            term=label,
            coefficient=b,
            std_error=se,
            estimate=float(np.exp(b)),
            ci_low=float(np.exp(b - Z975 * se)),
            ci_high=float(np.exp(b + Z975 * se)),
            p_value=float(2 * norm.sf(abs(b / se))),
        )

    hr = [
        contrast("D:history", {"D:history": 1}),
        contrast("time_after:history", {"time_after:history": 1}),
        contrast("No crashes", {"D": 1, "time_after": m}),
        contrast(
            "At least one crash", {"D": 1, "time_after": m, "D:history": 1, "time_after:history": m}
        ),
        contrast("Ratio of IRRs", {"D:history": 1, "time_after:history": m}),
    ]
    terms = ["D:history", "time_after:history"]
    b = r.params[terms].to_numpy()
    V = r.cov_params().loc[terms, terms].to_numpy()
    w = float(b @ np.linalg.solve(V, b))
    pd.DataFrame(hr).to_csv(OUT / "history interaction results.csv", index=False)
    (OUT / "history interaction metadata.json").write_text(
        json.dumps(
            dict(
                common_post_month=m,
                weights="overlap",
                chi2=w,
                df=2,
                p_value=float(chi2.sf(w, 2)),
                trim_threshold=float(threshold),
                excluded_high_crash_segments=int(baseline.pre_crashes.gt(threshold).sum()),
                minimum_detectable_reduction_fe=float(1 - np.exp(-(Z975 + norm.ppf(0.80)) * r_fe_se)),
                retained_FE_segments=int(fe.segment.nunique()),
                trimmed_FE_segments=int(trim.segment.nunique()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
