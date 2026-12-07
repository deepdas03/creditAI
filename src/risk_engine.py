"""Credit Risk PD modeling, Expected Credit Loss (ECL) engine, and stress simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ModelType = Literal["Logistic Regression", "Gradient Boosting", "Random Forest"]


@dataclass
class RiskModelMetrics:
    model_name: str
    roc_auc: float | None
    pr_auc: float | None
    brier_score: float | None
    train_size: int
    test_size: int
    default_rate: float
    feature_importance: pd.DataFrame
    notes: str | None = None


@dataclass
class PortfolioSummary:
    total_loans: int
    total_ead: float
    avg_pd: float
    avg_lgd: float
    baseline_ecl: float
    stressed_ecl: float
    ecl_coverage_pct: float
    stressed_coverage_pct: float
    flagged_count: int
    flagged_ead: float
    ecl_prevented_by_cutoff: float
    approved_ead_pct: float
    stage_breakdown: pd.DataFrame


def _heuristic_pd(df: pd.DataFrame) -> np.ndarray:
    """Fallback PD heuristic when neither 'pd' nor 'default_flag' is available."""
    n = len(df)
    score_term = 0.0
    dti_term = 0.0
    util_term = 0.0
    dpd_term = 0.0

    if "credit_score" in df.columns:
        cs = df["credit_score"].fillna(680.0).to_numpy(dtype=float)
        score_term = (680.0 - cs) / 70.0
    if "dti_ratio" in df.columns:
        dti = df["dti_ratio"].fillna(0.32).to_numpy(dtype=float)
        dti_term = (dti - 0.32) * 3.0
    if "utilization_rate" in df.columns:
        util = df["utilization_rate"].fillna(0.40).to_numpy(dtype=float)
        util_term = (util - 0.40) * 2.0
    if "past_due_days" in df.columns:
        dpd = df["past_due_days"].fillna(0.0).to_numpy(dtype=float)
        dpd_term = np.clip(dpd / 35.0, 0.0, 3.0)

    logits = -2.2 + score_term + dti_term + util_term + dpd_term
    if isinstance(logits, float):
        return np.full(n, 1.0 / (1.0 + np.exp(-logits)))
    return np.clip(1.0 / (1.0 + np.exp(-logits)), 0.005, 0.95)


def train_and_score_pd(
    df: pd.DataFrame,
    model_type: ModelType = "Logistic Regression",
    recompute_from_target: bool = True,
) -> tuple[pd.DataFrame, RiskModelMetrics]:
    """Score Probability of Default (PD) for every loan and compute evaluation metrics."""
    scored = df.copy()

    if not recompute_from_target and "pd" in scored.columns and scored["pd"].notna().all():
        scored["pd"] = scored["pd"].clip(0.001, 0.999)
        default_rate = float(scored["default_flag"].mean()) if "default_flag" in scored.columns else float(scored["pd"].mean())
        metrics = RiskModelMetrics(
            model_name="Provided PD Column",
            roc_auc=float(roc_auc_score(scored["default_flag"], scored["pd"]))
            if "default_flag" in scored.columns and scored["default_flag"].nunique() == 2
            else None,
            pr_auc=float(average_precision_score(scored["default_flag"], scored["pd"]))
            if "default_flag" in scored.columns and scored["default_flag"].nunique() == 2
            else None,
            brier_score=float(brier_score_loss(scored["default_flag"], scored["pd"]))
            if "default_flag" in scored.columns and scored["default_flag"].nunique() == 2
            else None,
            train_size=0,
            test_size=len(scored),
            default_rate=default_rate,
            feature_importance=pd.DataFrame({"feature": [], "importance": []}),
            notes="Using pre-existing PD values from uploaded dataset.",
        )
        return scored, metrics

    has_valid_target = (
        "default_flag" in scored.columns
        and scored["default_flag"].nunique() == 2
        and len(scored) >= 30
        and scored["default_flag"].value_counts().min() >= 5
    )

    if not has_valid_target:
        if "pd" in scored.columns and scored["pd"].notna().any():
            scored["pd"] = scored["pd"].fillna(scored["pd"].median()).clip(0.001, 0.999)
            note = "Used existing PD column (insufficient binary target rows to retrain)."
        else:
            scored["pd"] = _heuristic_pd(scored)
            note = "Used risk-factor heuristic PD (no binary default_flag target column detected)."
        metrics = RiskModelMetrics(
            model_name="Heuristic Risk Scorer",
            roc_auc=None,
            pr_auc=None,
            brier_score=None,
            train_size=0,
            test_size=len(scored),
            default_rate=float(scored["pd"].mean()),
            feature_importance=pd.DataFrame({"feature": [], "importance": []}),
            notes=note,
        )
        return scored, metrics

    # Select predictive features without leaking target/id/pd
    excluded = {"loan_id", "default_flag", "pd"}
    candidate_cols = [c for c in scored.columns if c not in excluded]
    num_features = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(scored[c])]
    cat_features = [
        c
        for c in candidate_cols
        if not pd.api.types.is_numeric_dtype(scored[c]) and scored[c].nunique(dropna=True) <= 25
    ]

    if not num_features and not cat_features:
        scored["pd"] = _heuristic_pd(scored)
        return scored, RiskModelMetrics(
            model_name="Heuristic Fallback",
            roc_auc=None,
            pr_auc=None,
            brier_score=None,
            train_size=0,
            test_size=len(scored),
            default_rate=float(scored["default_flag"].mean()),
            feature_importance=pd.DataFrame({"feature": [], "importance": []}),
            notes="No usable numeric/categorical features found for ML training.",
        )

    X = scored[num_features + cat_features]
    y = scored["default_flag"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    transformers = []
    if num_features:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_features,
            )
        )
    if cat_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_features,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    if model_type == "Gradient Boosting":
        estimator = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=160, random_state=42)
    elif model_type == "Random Forest":
        estimator = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=8, random_state=42, n_jobs=1)
    else:
        estimator = LogisticRegression(max_iter=1000, C=1.0, random_state=42)

    pipe = Pipeline([("prep", preprocessor), ("clf", estimator)])
    pipe.fit(X_train, y_train)

    test_probs = np.clip(pipe.predict_proba(X_test)[:, 1], 0.001, 0.999)
    all_probs = np.clip(pipe.predict_proba(X)[:, 1], 0.001, 0.999)
    scored["pd"] = all_probs.round(5)

    roc = float(roc_auc_score(y_test, test_probs))
    pr = float(average_precision_score(y_test, test_probs))
    brier = float(brier_score_loss(y_test, test_probs))

    # Compute permutation importance on test set across original columns
    perm = permutation_importance(
        pipe, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc"
    )
    fi_df = (
        pd.DataFrame({"feature": num_features + cat_features, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    metrics = RiskModelMetrics(
        model_name=model_type,
        roc_auc=roc,
        pr_auc=pr,
        brier_score=brier,
        train_size=len(X_train),
        test_size=len(X_test),
        default_rate=float(y.mean()),
        feature_importance=fi_df,
    )
    return scored, metrics


def apply_ecl_and_stress(
    df: pd.DataFrame,
    pd_threshold: float = 0.25,
    pd_shock_pct: float = 0.0,
    lgd_shock_pct: float = 0.0,
) -> pd.DataFrame:
    """Compute baseline ECL, stressed ECL, IFRS-9 staging, and risk flags."""
    out = df.copy()
    pd_mult = 1.0 + (pd_shock_pct / 100.0)
    lgd_mult = 1.0 + (lgd_shock_pct / 100.0)

    out["pd_stressed"] = np.clip(out["pd"] * pd_mult, 0.001, 0.999).round(5)
    out["lgd_stressed"] = np.clip(out["lgd"] * lgd_mult, 0.05, 1.0).round(4)

    out["ecl_baseline"] = (out["pd"] * out["lgd"] * out["ead"]).round(2)
    out["ecl_stressed"] = (out["pd_stressed"] * out["lgd_stressed"] * out["ead"]).round(2)

    # IFRS-9 inspired staging using stressed PD & past due days
    dpd = out["past_due_days"].fillna(0) if "past_due_days" in out.columns else pd.Series(0, index=out.index)
    conditions = [
        (dpd >= 90) | (out["pd_stressed"] >= max(0.50, pd_threshold * 1.6)),
        (dpd >= 30) | (out["pd_stressed"] >= pd_threshold),
    ]
    out["ifrs9_stage"] = np.select(conditions, ["Stage 3 (Impaired)", "Stage 2 (Watchlist)"], default="Stage 1 (Performing)")
    out["high_risk_flag"] = out["pd_stressed"] >= pd_threshold

    # Risk-based suggested minimum pricing floor: base funding (5%) + expected loss rate + capital charge (1.5%)
    el_rate_pct = out["pd_stressed"] * out["lgd_stressed"] * 100.0
    out["suggested_apr_pct"] = (5.0 + el_rate_pct + 1.5).round(2)
    return out


def summarize_portfolio(df: pd.DataFrame) -> PortfolioSummary:
    """Compute portfolio-wide KPIs and IFRS-9 stage breakdown."""
    total_loans = len(df)
    total_ead = float(df["ead"].sum())
    baseline_ecl = float(df["ecl_baseline"].sum())
    stressed_ecl = float(df["ecl_stressed"].sum())

    flagged = df[df["high_risk_flag"]]
    approved = df[~df["high_risk_flag"]]

    stage_breakdown = (
        df.groupby("ifrs9_stage", as_index=False)
        .agg(
            loans=("loan_id", "count"),
            total_ead=("ead", "sum"),
            baseline_ecl=("ecl_baseline", "sum"),
            stressed_ecl=("ecl_stressed", "sum"),
            avg_pd=("pd_stressed", "mean"),
        )
        .sort_values("ifrs9_stage")
    )

    return PortfolioSummary(
        total_loans=total_loans,
        total_ead=total_ead,
        avg_pd=float(df["pd_stressed"].mean()) if total_loans else 0.0,
        avg_lgd=float(df["lgd_stressed"].mean()) if total_loans else 0.0,
        baseline_ecl=baseline_ecl,
        stressed_ecl=stressed_ecl,
        ecl_coverage_pct=(baseline_ecl / total_ead * 100.0) if total_ead > 0 else 0.0,
        stressed_coverage_pct=(stressed_ecl / total_ead * 100.0) if total_ead > 0 else 0.0,
        flagged_count=int(len(flagged)),
        flagged_ead=float(flagged["ead"].sum()),
        ecl_prevented_by_cutoff=float(flagged["ecl_stressed"].sum()),
        approved_ead_pct=(float(approved["ead"].sum()) / total_ead * 100.0) if total_ead > 0 else 0.0,
        stage_breakdown=stage_breakdown,
    )


def compute_segment_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate credit risk metrics by portfolio segment."""
    seg = (
        df.groupby("segment", as_index=False)
        .agg(
            loans=("loan_id", "count"),
            total_ead=("ead", "sum"),
            avg_pd_pct=("pd_stressed", lambda s: float(s.mean() * 100.0)),
            avg_lgd_pct=("lgd_stressed", lambda s: float(s.mean() * 100.0)),
            baseline_ecl=("ecl_baseline", "sum"),
            stressed_ecl=("ecl_stressed", "sum"),
            high_risk_share_pct=("high_risk_flag", lambda s: float(s.mean() * 100.0)),
        )
        .sort_values("stressed_ecl", ascending=False)
    )
    seg["ecl_rate_pct"] = np.where(seg["total_ead"] > 0, seg["stressed_ecl"] / seg["total_ead"] * 100.0, 0.0)
    return seg


def compute_ecl_threshold_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Simulate residual ECL and approved EAD across PD cutoff thresholds."""
    thresholds = np.round(np.linspace(0.05, 0.65, 25), 3)
    total_ead = float(df["ead"].sum())
    rows = []
    for t in thresholds:
        approved = df[df["pd_stressed"] < t]
        flagged = df[df["pd_stressed"] >= t]
        approved_ead = float(approved["ead"].sum())
        rows.append(
            {
                "pd_cutoff": float(t),
                "pd_cutoff_pct": float(t * 100.0),
                "residual_ecl": float(approved["ecl_stressed"].sum()),
                "ecl_avoided": float(flagged["ecl_stressed"].sum()),
                "approved_ead_pct": (approved_ead / total_ead * 100.0) if total_ead > 0 else 0.0,
                "flagged_loans_pct": (len(flagged) / len(df) * 100.0) if len(df) > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)
