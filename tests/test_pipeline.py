import numpy as np
import pandas as pd
import pytest

from serp_ctr.analysis import (GAP_CLASSES, expected_ctr, fit_expected_curve, fit_feature_model,
                               gap_monte_carlo, header_summary, odds_ratio_table, recoverable_clicks,
                               run_all)
from serp_ctr.report import render
from serp_ctr.simulate import REQUIRED_COLUMNS, simulate, validate


@pytest.fixture(scope="module")
def data():
    return validate(simulate(n_queries=360, seed=1))


@pytest.fixture(scope="module")
def results(data):
    return run_all(data, n_sim=2000)


def test_simulation_is_deterministic_and_valid(data):
    again = validate(simulate(n_queries=360, seed=1))
    pd.testing.assert_frame_equal(data, again)
    assert set(REQUIRED_COLUMNS) <= set(data.columns)
    assert (data["clicks"] <= data["impressions"]).all()
    assert data["query"].is_unique


def test_validate_rejects_bad_input(data):
    with pytest.raises(ValueError):
        validate(data.drop(columns=["clicks"]))
    bad = data.copy()
    bad.loc[0, "clicks"] = bad.loc[0, "impressions"] + 1
    with pytest.raises(ValueError):
        validate(bad)


def test_expected_curve_falls_with_position(data):
    curve = fit_expected_curve(data)
    ctr = expected_ctr(curve, np.arange(1, 11))
    assert np.all(np.diff(ctr) < 0)
    assert 0.05 < ctr[4] < 0.15  # position 5 lands in a plausible band


def test_monte_carlo_flags_large_gap_not_zero_gap():
    pos = np.linspace(1, 10, 40)
    p = 1 / (1 + np.exp(-(-0.9 - 1.0 * np.log(pos))))
    df = pd.DataFrame({"position": pos, "impressions": 2000, "clicks": np.round(2000 * p).astype(int)})
    df.loc[0, "clicks"] = int(df.loc[0, "clicks"] * 0.5)   # large shortfall at position 1
    df.loc[1, "clicks"] = int(df.loc[1, "clicks"] * 1.6)   # large excess
    curve = fit_expected_curve(df)
    gaps = gap_monte_carlo(df, curve, n_sim=4000, seed=3)
    assert gaps.loc[0, "gap_class"] == GAP_CLASSES[2]
    assert gaps.loc[1, "gap_class"] == GAP_CLASSES[0]
    assert (gaps.loc[2:, "gap_class"] == GAP_CLASSES[1]).all()


def test_model_recovers_true_effect_directions(results):
    ort = results["or_table"].set_index("label")
    assert ort.loc["Snippet contains a call-to-action verb", "odds_ratio"] > 1
    assert ort.loc["Snippet over 155 characters (truncated)", "odds_ratio"] < 1
    assert ort.loc["Log of average position", "ci_high"] < 1
    assert results["model"].scale > 1  # extra page-level variation is detected


def test_header_test_and_recovery(results):
    hdr = results["header"]
    assert 0 < hdr.mc_p <= 1
    assert set(hdr.table.index) == {"Informative", "Action-oriented", "Quick-reference"}
    rec = results["recover"]
    assert rec["lo"] <= rec["median"] <= rec["hi"]
    assert rec["median"] > 0


def test_report_renders_without_missing_values(results):
    page = render(results, n_sim=2000)
    assert page.startswith("<!DOCTYPE html>")
    for needle in ["Expected CTR curve", "Monte Carlo", "GENLIN", "Sample output - illustrative data only",
                   "Feel free to share with your team"]:
        assert needle in page
    assert "nan" not in page.replace("nant", "")
    assert "http" not in page  # no external links in the client-facing sample


def test_cli_end_to_end(tmp_path):
    from serp_ctr.__main__ import main
    out, csv = tmp_path / "r.html", tmp_path / "s.csv"
    assert main(["--out", str(out), "--csv", str(csv), "--n-sim", "500"]) == 0
    scored = pd.read_csv(csv)
    assert {"gap_pp", "q", "gap_class"} <= set(scored.columns)
    assert out.stat().st_size > 10000
