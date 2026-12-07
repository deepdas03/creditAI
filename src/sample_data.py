"""Deterministic realistic credit portfolio generator for demo and testing."""

from __future__ import annotations

import numpy as np
import pandas as pd


SEGMENTS = [
    "Retail Mortgage",
    "Auto Loan",
    "SME Working Capital",
    "Personal Unsecured",
    "Credit Card",
]

SEGMENT_CONFIG = {
    "Retail Mortgage": {
        "weight": 0.25,
        "ead_mean": 185_000,
        "ead_std": 55_000,
        "lgd_base": 0.22,
        "rate_base": 6.8,
        "risk_shift": -0.65,
        "term_choices": [120, 180, 240, 360],
    },
    "Auto Loan": {
        "weight": 0.20,
        "ead_mean": 24_000,
        "ead_std": 8_500,
        "lgd_base": 0.38,
        "rate_base": 8.9,
        "risk_shift": -0.25,
        "term_choices": [36, 48, 60, 72],
    },
    "SME Working Capital": {
        "weight": 0.20,
        "ead_mean": 92_000,
        "ead_std": 35_000,
        "lgd_base": 0.48,
        "rate_base": 11.4,
        "risk_shift": 0.25,
        "term_choices": [12, 24, 36, 48],
    },
    "Personal Unsecured": {
        "weight": 0.20,
        "ead_mean": 16_500,
        "ead_std": 6_500,
        "lgd_base": 0.62,
        "rate_base": 14.2,
        "risk_shift": 0.45,
        "term_choices": [12, 24, 36, 48],
    },
    "Credit Card": {
        "weight": 0.15,
        "ead_mean": 7_200,
        "ead_std": 3_400,
        "lgd_base": 0.72,
        "rate_base": 18.8,
        "risk_shift": 0.60,
        "term_choices": [12, 24],
    },
}


def generate_sample_portfolio(n_loans: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic credit portfolio with latent default drivers.

    Parameters
    ----------
    n_loans : int
        Number of loan records to generate.
    seed : int
        Random seed for deterministic output.

    Returns
    -------
    pd.DataFrame
        Portfolio dataset with borrower, facility, LGD, EAD, and default_flag columns.
    """
    rng = np.random.default_rng(seed)

    weights = [SEGMENT_CONFIG[s]["weight"] for s in SEGMENTS]
    chosen_segments = rng.choice(SEGMENTS, size=n_loans, p=weights)

    credit_score = np.clip(rng.normal(685, 68, n_loans), 440, 850).round(0).astype(int)
    annual_income = np.clip(rng.lognormal(mean=10.85, sigma=0.52, size=n_loans), 18_000, 420_000).round(0)
    dti_ratio = np.clip(rng.normal(0.33, 0.12, n_loans), 0.05, 0.85).round(3)
    utilization_rate = np.clip(rng.beta(2.2, 3.3, n_loans), 0.02, 0.99).round(3)

    ead = np.zeros(n_loans)
    lgd = np.zeros(n_loans)
    interest_rate = np.zeros(n_loans)
    loan_term_months = np.zeros(n_loans, dtype=int)
    past_due_days = np.zeros(n_loans, dtype=int)
    logits = np.zeros(n_loans)

    for seg, cfg in SEGMENT_CONFIG.items():
        mask = chosen_segments == seg
        count = int(mask.sum())
        if count == 0:
            continue

        ead[mask] = np.clip(
            rng.normal(cfg["ead_mean"], cfg["ead_std"], count),
            1_500,
            600_000,
        ).round(2)

        lgd[mask] = np.clip(
            rng.normal(cfg["lgd_base"], 0.07, count),
            0.10,
            0.90,
        ).round(3)

        loan_term_months[mask] = rng.choice(cfg["term_choices"], size=count)

        # Higher risk borrowers get higher spreads
        score_adj = (700 - credit_score[mask]) * 0.022
        interest_rate[mask] = np.clip(
            cfg["rate_base"] + score_adj + rng.normal(0, 0.9, count),
            4.5,
            29.5,
        ).round(2)

        # Past due days correlated with lower score & higher utilization
        delinquency_propensity = np.clip(
            (680 - credit_score[mask]) / 240.0 + utilization_rate[mask] * 0.35 + rng.normal(0, 0.25, count),
            0.0,
            1.5,
        )
        raw_dpd = rng.exponential(scale=18.0, size=count) * (delinquency_propensity > 0.42)
        past_due_days[mask] = np.clip(raw_dpd, 0, 150).astype(int)

        logits[mask] = (
            -2.45
            + cfg["risk_shift"]
            + (675 - credit_score[mask]) / 68.0
            + (dti_ratio[mask] - 0.32) * 3.1
            + (utilization_rate[mask] - 0.40) * 2.2
            + (past_due_days[mask] / 35.0) * 0.95
            + rng.normal(0, 0.35, count)
        )

    true_prob = 1.0 / (1.0 + np.exp(-logits))
    default_flag = (rng.random(n_loans) < true_prob).astype(int)
    loan_amount = (ead * rng.uniform(1.0, 1.18, n_loans)).round(2)

    return pd.DataFrame(
        {
            "loan_id": [f"LN-{100001 + i}" for i in range(n_loans)],
            "segment": chosen_segments,
            "loan_amount": loan_amount,
            "ead": ead,
            "lgd": lgd,
            "credit_score": credit_score,
            "annual_income": annual_income,
            "dti_ratio": dti_ratio,
            "utilization_rate": utilization_rate,
            "loan_term_months": loan_term_months,
            "past_due_days": past_due_days,
            "interest_rate": interest_rate,
            "default_flag": default_flag,
        }
    )


def get_sample_csv_bytes(n_loans: int = 300) -> bytes:
    """Return sample portfolio CSV bytes for one-click user download."""
    return generate_sample_portfolio(n_loans=n_loans, seed=42).to_csv(index=False).encode("utf-8")
