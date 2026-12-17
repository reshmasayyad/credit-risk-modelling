# Project walkthrough

**Why model a fixed horizon?** A two-year observation window gives the positive and negative outcomes the same opportunity to be observed. The chronological gaps let each earlier cohort's labels mature before the next cohort starts.

**Why report average precision and ROC-AUC?** The test prevalence is just 0.71%. ROC-AUC summarises ranking across thresholds, while average precision shows how many flagged loans are actual events at different recall levels. The average precision baseline for a constant score is the event prevalence. Neither metric measures calibration, so the project also reports Brier score and reliability by decile.

**What drives the lending result?** The base cutoff is above the top fitted probabilities in this study. A tighter screen can capture a greater share of observed events while reducing retained loans and estimated margin. The retained cohort, margin and loss-rate assumptions matter as much as the ranking metric.

## Résumé wording

Compared class-weighted logistic regression and gradient boosting for 24-month charge-off risk using SQL and Python. Validated calibrated logistic regression on 92,456 out-of-time SBA loans, achieving 0.720 ROC-AUC and 2.4 times the average precision of a constant score.
