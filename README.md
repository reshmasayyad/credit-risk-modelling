# Credit Risk Modelling and Lending Strategy

Model 24-month SBA 7(a) charge-off risk with SQL-prepared loan cohorts, class-weighted classifiers and temporal probability calibration. Compare out-of-time performance and examine the trade-off between loan retention and expected credit loss under fixed lending and stress assumptions.

## Measured results

The 2018–2019 holdout contained 92,456 funded loans, including 655 charge-offs within 24 months. The classifier for the policy analysis was selected using 2015 average precision.

| Calibrated model | Holdout ROC-AUC | Holdout average precision |
|---|---:|---:|
| Constant training prevalence | 0.500 | 0.71% |
| Logistic regression | 0.720 | 1.71% |
| Histogram gradient boosting | 0.732 | 1.64% |

Logistic regression ranked loans well enough to improve average precision over the constant baseline, while absolute precision stayed low. Its mean predicted event rate was 0.70% against an observed 0.71%, with variation across quarters. A cutoff fixed at the 95th percentile of 2015 scores retained 92.5% of holdout loans and screened out 22.9% of observed charge-offs, while lowering simulated net margin dollars.

![Calibration and precision–recall on held-out loans](results/holdout_diagnostics.png)

## Run

Tested with Python 3.12. From the repository root, use:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements-dev.txt
python scripts/download_data.py
python -m pytest -q
python scripts/execute_notebook.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The download is about 255 MB. To run the analysis without Jupyter, use `python study.py --loans data/raw/sba-7a.csv`. Both commands regenerate the aggregate outputs. A run with a different local source can use `--loans PATH` or `scripts/execute_notebook.py --input PATH`.

## Repository guide

| Path | Contents |
|---|---|
| [Executed notebook](notebooks/credit_risk_modelling.ipynb) · [HTML reading copy](notebooks/credit_risk_modelling.html) | Cohort audit, classifier comparison, monitoring and policy interpretation |
| [`src/credit_risk/`](src/credit_risk/) | SQL data preparation, model fitting, monitoring, policy and reporting |
| [`tests/`](tests/) | Outcome timing, policy cutoff and calibration boundary checks |
| [`results/`](results/) | Aggregate model metrics, calibration deciles, quarterly monitoring, lending scenarios and charts |
| [Data provenance](data/README.md) · [Methodology](docs/methodology.md) · [Walkthrough](docs/walkthrough.md) · [Publishing](docs/publishing.md) | Data source, assumptions, field definitions and GitHub metadata |

## Interpretation

The endpoint is a dated administrative charge-off. The study conditions on historically approved and funded loans and uses approved amount as an exposure proxy. Net margins and LGD are hypothetical. The 2018–2019 sample covers disbursements in an approval-year extract, so the end of 2019 has partial coverage. See the [methodology](docs/methodology.md) for the feature and cohort design.
