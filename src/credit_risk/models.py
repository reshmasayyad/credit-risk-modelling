"""Fit classifiers and evaluate probability calibration."""

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, LABEL, NUMERIC


def preprocessor(scale):
    numeric = SimpleImputer(strategy="median", add_indicator=True)
    if scale:
        numeric = make_pipeline(numeric, StandardScaler())
    categories = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                               sparse_output=False)
    return ColumnTransformer([("numeric", numeric, NUMERIC),
                              ("categories", categories, CATEGORICAL)])


def probability(model, features):
    return model.predict_proba(features)[:, 1]


def probability_logit(raw):
    return logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def compare_models(train, calibration, holdout):
    models = {
        "Logistic regression": make_pipeline(
            preprocessor(scale=True),
            LogisticRegression(class_weight="balanced", max_iter=500)),
        "Gradient boosting": make_pipeline(
            preprocessor(scale=False),
            HistGradientBoostingClassifier(max_iter=125, learning_rate=.06,
                                           max_leaf_nodes=12, min_samples_leaf=100,
                                           l2_regularization=1, class_weight="balanced",
                                           early_stopping=False, random_state=42)),
    }
    metric_rows = []
    candidates = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train[LABEL])
        cal_probability = probability(model, calibration[FEATURES])
        scaler = LogisticRegression().fit(probability_logit(cal_probability), calibration[LABEL])
        candidates[name] = (model, scaler, average_precision_score(calibration[LABEL], cal_probability))
        raw = probability(model, holdout[FEATURES])
        for label, values in [("Raw", raw),
                              ("Calibrated", probability(scaler, probability_logit(raw)))]:
            metric_rows.append(metrics(name, label, holdout[LABEL], values))
    baseline = np.full(len(holdout), train[LABEL].mean())
    metric_rows.append(metrics("Training base rate", "Constant", holdout[LABEL], baseline))
    champion = max(candidates, key=lambda name: candidates[name][2])
    return champion, candidates, pd.DataFrame(metric_rows)


def metrics(name, label, actual, scores):
    return {"model": name, "probability": label,
            "roc_auc": roc_auc_score(actual, scores),
            "average_precision": average_precision_score(actual, scores),
            "brier": brier_score_loss(actual, scores), "log_loss": log_loss(actual, scores),
            "mean_pd": scores.mean(), "observed_rate": actual.mean()}
