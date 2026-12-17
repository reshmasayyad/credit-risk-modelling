"""Prepare eligible cohorts and features from the pinned SBA release."""

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
SOURCE = ("https://data.sba.gov/sites/default/files/uploaded_resources/"
          "FOIA_7a_FY2010_FY2019_asof_260930.csv")
COLUMNS = {
    "AsOfDate": "snapshot", "ApprovalDate": "approval_date",
    "FirstDisbursementDate": "disbursed", "ChargeOffDate": "charge_off_date",
    "LoanStatus": "status", "GrossApproval": "gross_approval",
    "SBAGuaranteedApproval": "guaranteed_amount",
    "InitialInterestRate": "initial_rate", "NaicsCode": "industry",
    "ProcessingMethod": "processing", "FixedorVariableInterestInd": "rate_type",
    "BusinessType": "business_type", "RevolverStatus": "revolver",
}
NUMERIC = ["log_approved_amount", "guarantee_share", "initial_rate"]
CATEGORICAL = ["industry", "processing", "rate_type", "business_type", "revolver"]
FEATURES = NUMERIC + CATEGORICAL
LABEL = "chargeoff_24m"


def load_cohorts(source):
    source_rows = 0
    with sqlite3.connect(":memory:") as conn:
        reader = pd.read_csv(source, usecols=COLUMNS.keys(), dtype=str, chunksize=75_000,
                             encoding="cp1252", encoding_errors="replace")
        for raw in reader:
            source_rows += len(raw)
            chunk = raw.rename(columns=COLUMNS).copy()
            for col in ["snapshot", "approval_date", "disbursed", "charge_off_date"]:
                date = pd.to_datetime(chunk[col], format="mixed", errors="coerce")
                if (date.isna() & chunk[col].notna() & chunk[col].str.strip().ne("")).any():
                    raise ValueError(f"Invalid source date in {col}")
                chunk[col] = date.dt.strftime("%Y-%m-%d")
            for col in ["gross_approval", "guaranteed_amount", "initial_rate"]:
                chunk[col] = pd.to_numeric(chunk[col].str.replace(r"[$,%]", "", regex=True),
                                           errors="coerce").astype(float)
            chunk["industry"] = chunk["industry"].str.strip().str.extract(r"^(\d{2})\d{4}$")[0]
            chunk["status"] = chunk["status"].str.upper().str.replace(r"\s+", "", regex=True)
            chunk.to_sql("loans", conn, if_exists="append", index=False)
        data = pd.read_sql_query((BASE / "prepare.sql").read_text(), conn,
                                 parse_dates=["disbursed", "observation_end"])
    data["log_approved_amount"] = np.log1p(data["gross_approval"])
    year = data["disbursed"].dt.year
    train = data.loc[year.between(2010, 2012)].copy()
    calibration = data.loc[year == 2015].copy()
    holdout = data.loc[year.between(2018, 2019)].copy()
    for early, later in [(train, calibration), (calibration, holdout)]:
        if (early.empty or later.empty or
                early["observation_end"].max() >= later["disbursed"].min()):
            raise ValueError("Cohort windows must be populated with a full label embargo.")
    for cohort in [train, calibration, holdout]:
        if cohort[LABEL].nunique() != 2:
            raise ValueError("Each cohort must contain both outcomes.")
    audit = data.groupby(year.rename("disbursement_year"))[LABEL].agg(
        eligible_loans="size", chargeoffs="sum", observed_rate="mean"
    )
    audit["role"] = ["Training" if 2010 <= y <= 2012 else "Calibration" if y == 2015
                     else "Holdout" if y >= 2018 else "Embargo" for y in audit.index]
    return train, calibration, holdout, source_rows, audit
