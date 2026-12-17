"""CTR gap analysis: expected-CTR curve, Monte Carlo gap test, multivariable model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

FEATURE_LABELS = {
    "np.log(position)": "Log of average position",
    'C(header_type, Treatment("Informative"))[T.Action-oriented]': "Action-oriented header (vs Informative)",
    'C(header_type, Treatment("Informative"))[T.Quick-reference]': "Quick-reference header (vs Informative)",
    "snippet_cta": "Snippet contains a call-to-action verb",
    "second_person": "Second person (you / your)",
    "prep_phrase": "Audience/context phrase (for beginners, at home)",
    "question": "Title phrased as a question",
    "has_number": "Number in title (7 steps, 10 tips)",
    "truncated": "Snippet over 155 characters (truncated)",
}
GAP_CLASSES = ("Exceptional", "Within expected range", "Underperforming")


def fit_expected_curve(df: pd.DataFrame):
    """Binomial GLM of clicks on log(position): the niche's own expected-CTR curve."""
    endog = np.column_stack([df["clicks"], df["impressions"] - df["clicks"]])
    exog = sm.add_constant(np.log(df["position"].to_numpy()))
    return sm.GLM(endog, exog, family=sm.families.Binomial()).fit()


def expected_ctr(curve, position) -> np.ndarray:
    position = np.atleast_1d(np.asarray(position, dtype=float))
    b0, b1 = curve.params
    return 1 / (1 + np.exp(-(b0 + b1 * np.log(position))))


def curve_table(df: pd.DataFrame, curve) -> pd.DataFrame:
    """Expected CTR at positions 1-10 next to the pooled observed CTR in each band."""
    rows = []
    for pos in range(1, 11):
        band = df[(df["position"] >= pos - 0.5) & (df["position"] < pos + 0.5)]
        obs = band["clicks"].sum() / band["impressions"].sum() if len(band) else np.nan
        rows.append({"position": pos, "expected_ctr": float(expected_ctr(curve, pos)[0]),
                     "observed_ctr": float(obs), "n_queries": int(len(band))})
    return pd.DataFrame(rows)


def gap_monte_carlo(df: pd.DataFrame, curve, n_sim: int = 10000, seed: int = 7,
                    fdr: float = 0.05) -> pd.DataFrame:
    """For each query, simulate clicks under 'no gap' and test the observed gap.

    Under no gap, clicks ~ Binomial(impressions, expected CTR). The two-sided
    Monte Carlo p-value counts simulated gaps at least as large as observed.
    Benjamini-Hochberg controls false discoveries across all queries.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    p_exp = expected_ctr(curve, out["position"].to_numpy())
    impr = out["impressions"].to_numpy()
    obs = out["clicks"].to_numpy() / impr
    sims = rng.binomial(impr[:, None], p_exp[:, None], size=(len(out), n_sim)) / impr[:, None]
    lo, hi = np.percentile(sims, [2.5, 97.5], axis=1)
    extreme = (np.abs(sims - p_exp[:, None]) >= np.abs(obs - p_exp)[:, None] - 1e-12).sum(axis=1)
    pval = (extreme + 1) / (n_sim + 1)
    q = multipletests(pval, method="fdr_bh")[1]
    out["observed_ctr"] = obs
    out["expected_ctr"] = p_exp
    out["gap_pp"] = (obs - p_exp) * 100
    out["null_lo"] = lo
    out["null_hi"] = hi
    out["mc_p"] = pval
    out["q"] = q
    out["gap_class"] = np.where(q < fdr, np.where(obs > p_exp, GAP_CLASSES[0], GAP_CLASSES[2]), GAP_CLASSES[1])
    return out


def fit_feature_model(df: pd.DataFrame):
    """Multivariable binomial GLM (quasi-binomial scale for extra page-level variation)."""
    d = df.copy()
    d["ctr"] = d["clicks"] / d["impressions"]
    formula = ('ctr ~ np.log(position) + C(header_type, Treatment("Informative"))'
               ' + snippet_cta + second_person + prep_phrase + question + has_number + truncated')
    # Proportion response weighted by impressions = events/trials binomial model.
    return smf.glm(formula, data=d, family=sm.families.Binomial(),
                   var_weights=d["impressions"]).fit(scale="X2")


def odds_ratio_table(model) -> pd.DataFrame:
    ci = model.conf_int()
    tab = pd.DataFrame({
        "term": model.params.index,
        "odds_ratio": np.exp(model.params.values),
        "ci_low": np.exp(ci[0].values),
        "ci_high": np.exp(ci[1].values),
        "p": model.pvalues.values,
    })
    tab = tab[tab["term"] != "Intercept"].copy()
    tab["label"] = tab["term"].map(FEATURE_LABELS).fillna(tab["term"])
    return tab.reset_index(drop=True)


@dataclass
class HeaderTest:
    table: pd.DataFrame
    chi2: float
    mc_p: float
    n_perm: int


def header_summary(gaps: pd.DataFrame, n_perm: int = 10000, seed: int = 11) -> HeaderTest:
    """Header type x gap class, with a Monte Carlo (permutation) chi-square p-value."""
    g = gaps.groupby("header_type")
    tab = pd.DataFrame({
        "queries": g.size(),
        "impressions": g["impressions"].sum(),
        "pooled_ctr": g["clicks"].sum() / g["impressions"].sum(),
        "mean_gap_pp": g["gap_pp"].mean(),
        "pct_exceptional": g["gap_class"].apply(lambda s: (s == GAP_CLASSES[0]).mean() * 100),
        "pct_under": g["gap_class"].apply(lambda s: (s == GAP_CLASSES[2]).mean() * 100),
    })
    # Gap direction (above / below expected) keeps every cell populated.
    direction = np.where(gaps["gap_pp"] > 0, "above", "below")
    ct = pd.crosstab(gaps["header_type"], direction)
    stat = chi2_contingency(ct, correction=False)[0]
    # Monte Carlo p-value: shuffle header labels, recompute chi-square (vectorised).
    rng = np.random.default_rng(seed)
    codes_h = pd.Categorical(gaps["header_type"]).codes
    above = (direction == "above").astype(int)
    k = codes_h.max() + 1
    row_tot = np.bincount(codes_h, minlength=k).astype(float)
    n = len(above)
    col_tot = np.array([n - above.sum(), above.sum()], dtype=float)
    expected = np.outer(row_tot, col_tot) / n
    perms = np.argsort(rng.random((n_perm, n)), axis=1)
    shuffled = codes_h[perms]                                  # (n_perm, n)
    above_counts = np.stack([((shuffled == j) * above).sum(axis=1) for j in range(k)], axis=1)
    obs_tab = np.stack([row_tot[None, :] - above_counts, above_counts], axis=2)  # (n_perm, k, 2)
    stats = (((obs_tab - expected[None]) ** 2) / expected[None]).sum(axis=(1, 2))
    hits = int((stats >= stat - 1e-9).sum())
    return HeaderTest(tab, float(stat), (hits + 1) / (n_perm + 1), n_perm)


def recoverable_clicks(gaps: pd.DataFrame, curve, n_sim: int = 10000, seed: int = 13) -> dict:
    """Monthly clicks gained if underperforming snippets reached the expected CTR
    at their current position (no ranking change)."""
    under = gaps[gaps["gap_class"] == GAP_CLASSES[2]]
    if under.empty:
        return {"n_queries": 0, "median": 0.0, "lo": 0.0, "hi": 0.0, "current_clicks": 0}
    rng = np.random.default_rng(seed)
    impr = under["impressions"].to_numpy()
    p_exp = under["expected_ctr"].to_numpy()
    sims = rng.binomial(impr[:, None], p_exp[:, None], size=(len(under), n_sim)).sum(axis=0)
    gain = sims - under["clicks"].sum()
    return {"n_queries": int(len(under)), "median": float(np.median(gain)),
            "lo": float(np.percentile(gain, 2.5)), "hi": float(np.percentile(gain, 97.5)),
            "current_clicks": int(under["clicks"].sum())}


def run_all(df: pd.DataFrame, n_sim: int = 10000) -> dict:
    curve = fit_expected_curve(df)
    gaps = gap_monte_carlo(df, curve, n_sim=n_sim)
    model = fit_feature_model(gaps)
    return {
        "curve": curve,
        "curve_table": curve_table(df, curve),
        "gaps": gaps,
        "model": model,
        "or_table": odds_ratio_table(model),
        "header": header_summary(gaps, n_perm=min(n_sim, 5000)),
        "recover": recoverable_clicks(gaps, curve, n_sim=n_sim),
    }
