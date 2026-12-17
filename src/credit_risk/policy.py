"""Assess monitoring statistics and apply retrospective policy scenarios."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, roc_auc_score

from .data import LABEL

MARGIN, LGD, STRESS_LGD, STRESS_ODDS = .04, .45, .60, 1.5


def psi(expected, actual, bins):
    a = np.histogram(expected, bins)[0] + .5
    b = np.histogram(actual, bins)[0] + .5
    a, b = a / a.sum(), b / b.sum()
    return np.sum((b - a) * np.log(b / a))


def monitor(train_scores, data):
    bins = np.unique(np.quantile(train_scores, np.linspace(0, 1, 11)))
    bins[0], bins[-1] = -np.inf, np.inf
    rows = []
    for quarter, batch in data.groupby(data["disbursed"].dt.to_period("Q")):
        y, p = batch[LABEL], batch["pd"]
        rows.append([str(quarter), len(y), int(y.sum()), p.mean(), y.mean(),
                     roc_auc_score(y, p), brier_score_loss(y, p), psi(train_scores, p, bins)])
    return pd.DataFrame(rows, columns=["quarter", "n", "events", "mean_pd", "observed_rate",
                                       "roc_auc", "brier", "score_psi_vs_train"])


def lending_policy(data, calibration_scores):
    exposure = data["gross_approval"].to_numpy()
    pd_base = data["pd"].to_numpy()
    realized_chargeoff = data[LABEL].to_numpy()
    base_cutoff = MARGIN / (MARGIN + LGD)
    stressed_cutoff = MARGIN / (MARGIN + STRESS_LGD)
    stressed_cutoff = expit(logit(stressed_cutoff) - np.log(STRESS_ODDS))
    cutoffs = [
        ("Historical cohort", 1.0),
        ("Base break-even cutoff", base_cutoff),
        ("Stress break-even cutoff", stressed_cutoff),
        ("Screen above calibration 95th percentile", np.quantile(calibration_scores, .95)),
        ("Screen above calibration 85th percentile", np.quantile(calibration_scores, .85)),
    ]
    rows = []
    for label, cutoff in cutoffs:
        accept = pd_base <= cutoff
        ead, p, y = exposure[accept], pd_base[accept], realized_chargeoff[accept]
        stressed = expit(logit(p) + np.log(STRESS_ODDS))
        rows.append({
            "policy": label, "pd_cutoff": cutoff, "retained_share": accept.mean(),
            "loans_retained": int(accept.sum()), "approved_amount_proxy_usd": ead.sum(),
            "observed_chargeoff_rate": y.mean() if len(y) else None,
            "observed_chargeoffs_screened_share": 1 - y.sum() / realized_chargeoff.sum(),
            "base_expected_loss_usd": (ead * p * LGD).sum(),
            "stress_expected_loss_usd": (ead * stressed * STRESS_LGD).sum(),
            "modelled_net_usd": (ead * ((1 - p) * MARGIN - p * LGD)).sum(),
            "observed_outcome_net_proxy_usd": (ead * ((1 - y) * MARGIN - y * LGD)).sum(),
        })
    return pd.DataFrame(rows)
