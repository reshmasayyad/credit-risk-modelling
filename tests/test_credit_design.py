import sqlite3

import numpy as np
import pandas as pd
import pytest

from credit_risk.data import BASE, LABEL
from credit_risk.models import probability_logit
from credit_risk.policy import lending_policy, psi


def test_sql_handles_inclusive_horizon_and_inconsistent_status():
    cases = pd.DataFrame([
        ("2012-02-29", "2014-02-28", "CHGOFF", 1),
        ("2012-02-29", "2014-03-01", "CHGOFF", 0),
        ("2012-01-01", None, "EXEMPT", 0),
        ("2012-01-01", None, "CHGOFF", None),
        ("2012-01-01", "2011-12-31", "CHGOFF", None),
        ("2012-01-01", None, "PIF", 0),
        ("2012-01-01", None, "CANCLD", None),
    ], columns=["disbursed", "charge_off_date", "status", "expected"])
    cases["gross_approval"] = np.arange(1, len(cases) + 1, dtype=float)
    cases = cases.assign(snapshot="2026-09-30", approval_date="2011-11-01",
                         guaranteed_amount=1., initial_rate=7., industry="33",
                         processing="7a", rate_type="F", business_type="Firm", revolver="N")
    with sqlite3.connect(":memory:") as conn:
        cases.drop(columns="expected").to_sql("loans", conn, index=False)
        realised = pd.read_sql_query((BASE / "prepare.sql").read_text(), conn)
    labels = realised.set_index("gross_approval")[LABEL].sort_index()
    expected = cases.dropna(subset=["expected"]).set_index("gross_approval").expected
    pd.testing.assert_series_equal(labels, expected.astype(int), check_names=False)
    assert "charge_off_date" not in realised
    assert "status" not in realised


def test_policy_cutoffs_do_not_reestimate_on_holdout():
    loans = pd.DataFrame({"gross_approval": [100, 150, 200], "pd": [.01, .03, .20],
                          LABEL: [0, 1, 1]})
    calibration = np.array([.01, .02, .03, .04, .05])
    baseline = lending_policy(loans, calibration).set_index("policy")
    changed = lending_policy(loans.assign(pd=[.02, .15, .85]), calibration).set_index("policy")
    pd.testing.assert_series_equal(baseline["pd_cutoff"], changed["pd_cutoff"])
    assert baseline.loc["Base break-even cutoff", "pd_cutoff"] == pytest.approx(.04 / .49)
    assert baseline.loc["Stress break-even cutoff", "pd_cutoff"] < .04 / .49
    assert baseline.loc["Base break-even cutoff", "loans_retained"] == 2
    assert baseline.loc["Base break-even cutoff", "observed_chargeoffs_screened_share"] == .5
    assert (baseline.stress_expected_loss_usd > baseline.base_expected_loss_usd).all()


def test_stability_index_is_zero_for_identical_distributions():
    reference = np.array([.01, .02, .03, .06])
    bins = [-np.inf, .025, np.inf]
    assert psi(reference, reference, bins) == 0
    assert psi(reference, np.array([.06, .07, .08, .07]), bins) > 0


def test_calibration_logits_clip_extreme_probabilities():
    logits = probability_logit(np.array([0, .5, 1])).ravel()
    assert np.isfinite(logits).all()
    assert logits[0] < logits[1] < logits[2]
    assert logits[1] == 0
