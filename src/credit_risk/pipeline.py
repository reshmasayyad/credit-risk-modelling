"""Generate the full credit risk study and its aggregate outputs."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

from .data import FEATURES, LABEL, SOURCE, load_cohorts
from .models import compare_models, probability, probability_logit
from .policy import lending_policy, monitor
from .reporting import diagnostics


def run_analysis(loans, output):
    output.mkdir(parents=True, exist_ok=True)
    train, calibration, holdout, source_rows, audit = load_cohorts(loans)
    name, candidates, model_metrics = compare_models(train, calibration, holdout)
    model, scaler, _ = candidates[name]
    train_scores = probability(scaler, probability_logit(probability(model, train[FEATURES])))
    cal_scores = probability(scaler, probability_logit(probability(model, calibration[FEATURES])))
    holdout["pd"] = probability(scaler, probability_logit(probability(model, holdout[FEATURES])))
    summary = {
        "source_rows": source_rows, "eligible_rows": int(audit.eligible_loans.sum()), "champion": name,
        "calibration_cohort_average_precision": {
            model_name: candidate[2] for model_name, candidate in candidates.items()
        },
        "cohorts": {label: {"n": len(cohort), "events": int(cohort[LABEL].sum()),
                            "rate": cohort[LABEL].mean()}
                    for label, cohort in [("train_2010_2012", train),
                                          ("calibration_2015", calibration),
                                          ("holdout_2018_2019", holdout)]},
    }
    (output / "study_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    audit.to_csv(output / "cohort_audit.csv")
    model_metrics.to_csv(output / "model_metrics.csv", index=False)
    monitor(train_scores, holdout).to_csv(output / "quarterly_monitoring.csv", index=False)
    policy = lending_policy(holdout, cal_scores)
    policy.to_csv(output / "lending_policy.csv", index=False)
    sample = holdout.sample(min(len(holdout), 30_000), random_state=42)
    importance = permutation_importance(model, sample[FEATURES], sample[LABEL],
                                        scoring="average_precision", n_repeats=5, random_state=42)
    pd.DataFrame({"feature": FEATURES, "mean_ap_drop": importance.importances_mean,
                  "sd_ap_drop": importance.importances_std}).sort_values(
        "mean_ap_drop", ascending=False).to_csv(output / "permutation_importance.csv", index=False)
    diagnostics(holdout, holdout["pd"].to_numpy(), policy, output)
    return summary, model_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loans", default=SOURCE, help="Local SBA snapshot CSV or source URL")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    summary, model_metrics = run_analysis(args.loans, args.output)
    print(json.dumps(summary, indent=2))
    print(model_metrics.round(5).to_string(index=False))
