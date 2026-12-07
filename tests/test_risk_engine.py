"""Automated unit and integration tests for Credit Risk AI modules."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.auth import authenticate_user, create_user, list_report_snapshots, save_report_snapshot
from src.charts import (
    plot_ecl_threshold_curve,
    plot_feature_importance,
    plot_pd_distribution,
    plot_segment_ecl,
)
from src.data_loader import normalize_and_validate_dataframe
from src.llm_advisor import get_ai_recommendations
from src.risk_engine import (
    apply_ecl_and_stress,
    compute_ecl_threshold_curve,
    compute_segment_summary,
    summarize_portfolio,
    train_and_score_pd,
)
from src.sample_data import generate_sample_portfolio


class CreditRiskEngineTests(unittest.TestCase):
    def test_sample_portfolio_and_ml_pipeline(self) -> None:
        df = generate_sample_portfolio(n_loans=400, seed=42)
        self.assertEqual(len(df), 400)
        self.assertIn("segment", df.columns)
        self.assertIn("default_flag", df.columns)

        for model_name in ("Logistic Regression", "Gradient Boosting", "Random Forest"):
            scored, metrics = train_and_score_pd(df, model_type=model_name)
            self.assertIn("pd", scored.columns)
            self.assertIsNotNone(metrics.roc_auc)
            self.assertGreater(metrics.roc_auc, 0.60)
            self.assertFalse(metrics.feature_importance.empty)

    def test_missing_segment_and_alias_normalization_never_crashes(self) -> None:
        raw = pd.DataFrame(
            {
                "id": ["A1", "A2", "A3"],
                "exposure": [10000, 20000, 15000],
                "loss_given_default": [45, 50, 60],  # percentage scale
                "prob_default": [10, 30, 5],  # percentage scale
            }
        )
        res = normalize_and_validate_dataframe(raw, source_name="Custom CSV")
        self.assertIn("segment", res.df.columns)
        self.assertTrue((res.df["segment"] == "General Portfolio").all())
        self.assertAlmostEqual(float(res.df["lgd"].iloc[0]), 0.45, places=4)
        self.assertAlmostEqual(float(res.df["pd"].iloc[1]), 0.30, places=4)

        scored, metrics = train_and_score_pd(res.df, recompute_from_target=False)
        stressed = apply_ecl_and_stress(scored, pd_threshold=0.25, pd_shock_pct=20.0, lgd_shock_pct=10.0)
        self.assertAlmostEqual(float(stressed["ecl_baseline"].iloc[1]), 20000 * 0.50 * 0.30, places=2)
        self.assertGreater(float(stressed["ecl_stressed"].sum()), float(stressed["ecl_baseline"].sum()))

    def test_charts_and_advisor_outputs(self) -> None:
        df = generate_sample_portfolio(n_loans=300, seed=7)
        scored, metrics = train_and_score_pd(df, model_type="Logistic Regression")
        stressed = apply_ecl_and_stress(scored, pd_threshold=0.25, pd_shock_pct=15.0, lgd_shock_pct=5.0)
        summary = summarize_portfolio(stressed)
        seg_df = compute_segment_summary(stressed)
        curve_df = compute_ecl_threshold_curve(stressed)

        self.assertEqual(summary.total_loans, 300)
        self.assertFalse(seg_df.empty)
        self.assertFalse(curve_df.empty)

        self.assertIsNotNone(plot_ecl_threshold_curve(curve_df, 0.25))
        self.assertIsNotNone(plot_pd_distribution(stressed, 0.25))
        self.assertIsNotNone(plot_segment_ecl(seg_df))
        self.assertIsNotNone(plot_feature_importance(metrics.feature_importance))

        for role in ("Analyst", "CRO"):
            resp = get_ai_recommendations(
                summary=summary,
                seg_df=seg_df,
                role=role,
                pd_cutoff=0.25,
                pd_shock_pct=15.0,
                lgd_shock_pct=5.0,
                hf_token=None,
            )
            self.assertIn("Fallback", resp.engine_used)
            self.assertTrue(len(resp.content) > 50)

    def test_auth_and_snapshot_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_credit.db"
            ok, _ = create_user("analyst1", "secret123", "Analyst", db_path=db_path)
            self.assertTrue(ok)
            dup_ok, _ = create_user("analyst1", "secret123", "Analyst", db_path=db_path)
            self.assertFalse(dup_ok)

            authed = authenticate_user("analyst1", "secret123", db_path=db_path)
            self.assertIsNotNone(authed)
            self.assertEqual(authed["role"], "Analyst")
            self.assertIsNone(authenticate_user("analyst1", "wrongpass", db_path=db_path))

            snap_id = save_report_snapshot(
                username="analyst1",
                role="Analyst",
                source_name="Test Portfolio",
                summary_dict={"stressed_ecl": 12345.67},
                advice_markdown="Test advice",
                db_path=db_path,
            )
            self.assertGreater(snap_id, 0)
            snaps = list_report_snapshots(username="analyst1", db_path=db_path)
            self.assertEqual(len(snaps), 1)
            self.assertEqual(snaps[0]["summary"]["stressed_ecl"], 12345.67)


if __name__ == "__main__":
    unittest.main()
