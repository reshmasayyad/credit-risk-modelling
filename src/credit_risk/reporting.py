"""Plot holdout performance and save the calibration table."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .data import LABEL


def diagnostics(holdout, scores, policy, output):
    chart_data = pd.DataFrame({"actual": holdout[LABEL].to_numpy(), "pd": scores})
    chart_data["risk_group"] = pd.qcut(chart_data["pd"], 10, duplicates="drop")
    grouped = chart_data.groupby("risk_group", observed=True).agg(
        loans=("actual", "size"), observed=("actual", "mean"), predicted=("pd", "mean"))
    grouped.to_csv(output / "calibration_by_decile.csv")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    limit = grouped[["observed", "predicted"]].max().max() * 1.12
    axes[0].plot([0, limit], [0, limit], "--", color=".5")
    axes[0].plot(grouped["predicted"], grouped["observed"], "o-", color="#175b77")
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed charge-off rate",
                title="Reliability by risk decile")
    precision, recall, _ = precision_recall_curve(chart_data["actual"], scores)
    axes[1].step(recall[:-1], precision[:-1], where="post", color="#175b77")
    axes[1].axhline(chart_data["actual"].mean(), linestyle="--", color=".5")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall on holdout")
    axes[0].xaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(output / "holdout_diagnostics.png", dpi=170)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(7, 4))
    retained = policy.sort_values("retained_share")
    ax.plot(retained["retained_share"], retained["observed_chargeoffs_screened_share"],
            "o-", color="#175b77")
    ax.set(xlabel="Share of holdout loans retained", ylabel="Share of charge-offs screened out",
           title="Retrospective lending cutoffs")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(output / "policy_tradeoff.png", dpi=170)
    plt.close(figure)
