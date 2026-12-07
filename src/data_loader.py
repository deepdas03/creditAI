"""Dataset loading, alias normalization, and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


COLUMN_ALIASES: dict[str, list[str]] = {
    "loan_id": ["loan_id", "id", "account_id", "customer_id", "borrower_id"],
    "segment": [
        "segment",
        "portfolio",
        "loan_type",
        "product",
        "category",
        "sector",
        "grade",
        "purpose",
    ],
    "ead": [
        "ead",
        "exposure_at_default",
        "exposure",
        "loan_amnt",
        "loan_amount",
        "balance",
        "outstanding_balance",
        "principal",
        "amount",
    ],
    "lgd": ["lgd", "loss_given_default", "loss_severity"],
    "pd": ["pd", "probability_of_default", "prob_default", "default_prob", "predicted_pd"],
    "default_flag": [
        "default_flag",
        "default",
        "is_default",
        "target",
        "loan_status",
        "bad_flag",
        "y",
    ],
    "credit_score": ["credit_score", "fico", "fico_score", "cibil_score", "score"],
    "annual_income": ["annual_income", "annual_inc", "income", "salary"],
    "dti_ratio": ["dti_ratio", "dti", "debt_to_income"],
    "utilization_rate": ["utilization_rate", "revol_util", "utilization", "credit_utilization"],
    "past_due_days": ["past_due_days", "dpd", "days_past_due", "delinquency_days"],
    "interest_rate": ["interest_rate", "int_rate", "rate", "apr"],
    "loan_term_months": ["loan_term_months", "term", "tenor", "months"],
}


@dataclass
class DataLoadResult:
    df: pd.DataFrame
    source_name: str
    warnings: list[str]
    auto_mapped: dict[str, str]


def _normalize_col_name(col: Any) -> str:
    return str(col).strip().lower().replace(" ", "_").replace("-", "_")


def read_uploaded_file(uploaded_file: Any) -> pd.DataFrame:
    """Read a Streamlit UploadedFile (CSV or Parquet) into a DataFrame."""
    filename = getattr(uploaded_file, "name", "uploaded.csv").lower()
    if filename.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    return pd.read_csv(uploaded_file)


def normalize_and_validate_dataframe(
    raw_df: pd.DataFrame,
    source_name: str = "Sample Portfolio",
    manual_mapping: dict[str, str] | None = None,
) -> DataLoadResult:
    """Normalize uploaded or sample data into canonical Credit Risk schema safely.

    Never raises KeyError on missing optional/segment columns; fills safe defaults
    and records clear user warnings instead.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("The provided dataset is empty. Please upload a non-empty CSV or Parquet file.")

    df = raw_df.copy()
    original_cols = list(df.columns)
    norm_to_orig = {_normalize_col_name(c): c for c in original_cols}

    warnings: list[str] = []
    auto_mapped: dict[str, str] = {}

    # Apply explicit user mapping first if provided
    if manual_mapping:
        rename_map = {}
        for canonical, source_col in manual_mapping.items():
            if source_col and source_col != "(Auto / Default)" and source_col in df.columns:
                if canonical != source_col:
                    rename_map[source_col] = canonical
                    auto_mapped[canonical] = source_col
        if rename_map:
            df = df.rename(columns=rename_map)

    # Auto-map remaining canonical columns using alias dictionary
    current_norm = {_normalize_col_name(c): c for c in df.columns}
    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in current_norm:
                src = current_norm[alias]
                if src not in df.columns or src == canonical:
                    continue
                if canonical not in df.columns:
                    df = df.rename(columns={src: canonical})
                    auto_mapped[canonical] = src
                    current_norm = {_normalize_col_name(c): c for c in df.columns}
                    break

    # Safe fallback for loan_id
    if "loan_id" not in df.columns:
        df["loan_id"] = [f"REC-{i + 1:05d}" for i in range(len(df))]

    # Safe fallback for segment (prevents KeyError on datasets without segment column)
    if "segment" not in df.columns:
        df["segment"] = "General Portfolio"
        warnings.append("No segment/category column found; assigned all records to 'General Portfolio'.")
    else:
        df["segment"] = (
            df["segment"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
        )

    # Coerce numeric EAD safely
    if "ead" not in df.columns:
        df["ead"] = 25_000.0
        warnings.append("No EAD / loan amount column found; defaulted Exposure at Default (EAD) to 25,000.")
    else:
        df["ead"] = pd.to_numeric(df["ead"], errors="coerce").fillna(0.0).clip(lower=0.0)

    # Coerce LGD safely (handle percentages 0-100 vs fractions 0-1)
    if "lgd" not in df.columns:
        df["lgd"] = 0.45
        warnings.append("No LGD column found; defaulted Loss Given Default (LGD) to 0.45 (45%).")
    else:
        lgd_vals = pd.to_numeric(df["lgd"], errors="coerce")
        if lgd_vals.dropna().max() > 1.0:
            lgd_vals = lgd_vals / 100.0
            warnings.append("Detected LGD values > 1.0; normalized from percentage scale to [0, 1].")
        df["lgd"] = lgd_vals.fillna(0.45).clip(0.01, 1.0)

    # Normalize optional PD column if present
    if "pd" in df.columns:
        pd_vals = pd.to_numeric(df["pd"], errors="coerce")
        if pd_vals.dropna().max() > 1.0:
            pd_vals = pd_vals / 100.0
            warnings.append("Detected PD values > 1.0; normalized from percentage scale to [0, 1].")
        df["pd"] = pd_vals.clip(0.0001, 0.9999)

    # Normalize optional default_flag if present
    if "default_flag" in df.columns:
        raw_target = df["default_flag"]
        if raw_target.dtype == object or str(raw_target.dtype) == "string":
            lowered = raw_target.astype(str).str.lower().str.strip()
            positive_tokens = {"1", "true", "yes", "default", "charged off", "bad", "late"}
            df["default_flag"] = lowered.isin(positive_tokens).astype(int)
        else:
            df["default_flag"] = (pd.to_numeric(raw_target, errors="coerce").fillna(0) > 0).astype(int)

    # Coerce standard numeric feature columns if present
    numeric_cols = [
        "loan_amount",
        "credit_score",
        "annual_income",
        "dti_ratio",
        "utilization_rate",
        "past_due_days",
        "interest_rate",
        "loan_term_months",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "dti_ratio" in df.columns and df["dti_ratio"].dropna().max() > 1.5:
        df["dti_ratio"] = df["dti_ratio"] / 100.0
    if "utilization_rate" in df.columns and df["utilization_rate"].dropna().max() > 1.5:
        df["utilization_rate"] = df["utilization_rate"] / 100.0

    # Ensure loan_amount exists for display/revenue metrics
    if "loan_amount" not in df.columns:
        df["loan_amount"] = df["ead"]

    return DataLoadResult(
        df=df,
        source_name=source_name,
        warnings=warnings,
        auto_mapped=auto_mapped,
    )
