# Methodology

## Cohorts and label timing

The sample comes from approvals in fiscal years 2010–2019 and uses calendar years of first disbursement. A 24-month horizon starts on the disbursement date. A charge-off on the horizon endpoint counts as an event. For a leap-day disbursement the endpoint is February 28 two years later. The query checks eligibility against the release date and excludes inconsistent approval, disbursement, status and charge-off records.

Training uses 2010–2012, calibration uses 2015 and holdout uses 2018–2019. Both earlier outcome windows end before the next cohort starts. [Cohort audit](../results/cohort_audit.csv)

## Feature provenance and calibration

| Features | Treatment |
|---|---|
| Gross approval and guaranteed amount | Log-transformed gross approval and guaranteed share |
| Initial interest rate | Keep positive values, then impute using training medians |
| Industry | Two-digit NAICS prefix |
| Processing method, rate type, business type and revolver | One-hot encode with rare levels pooled using training data |

Missing numeric indicators may enter the model. Charged-off status and date only determine the label. Contractual term is excluded since the extract cannot show historical term revisions. The release is retrospective, so availability and permissible use at origination would need independent corroboration before operational scoring.

The classifiers are class-weighted logistic regression and histogram gradient boosting. The calibrator is a sigmoid fitted on the logit of the raw score, using unweighted 2015 data. The candidate with greater 2015 average precision is used for diagnostics and policy comparisons. The pooled holdout and per-quarter metrics are retrospective and require fully matured labels. PSI compares changes in score distributions using training decile bins with shared count smoothing.

## Lending-policy arithmetic

The base expected loss proxy for loan i is `PD_i × gross_approval_i × 0.45`. In stress, multiply the probability odds by 1.5 and use an LGD of 0.60. The base break-even threshold solves `(1 − PD) × 0.04 = PD × 0.45`. The stress cutoff solves that expression with stressed PD and LGD, then maps the answer back to the base-score scale. Screening percentiles are also frozen on the calibration cohort.

The study has funded loans only. Screening results describe retention from that cohort under stated assumptions. The exposure proxy omits amortisation, guarantee payments and recoveries, and the margin proxy omits funding and timing variability. The analysis does not identify the causal effect of changing a bank's approval policy.
