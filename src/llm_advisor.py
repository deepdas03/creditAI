"""Hugging Face LLM advisor with automatic rule-based fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
import requests

from src.risk_engine import PortfolioSummary


DEFAULT_HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
HF_ROUTER_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen3.5-9B",
    "google/gemma-4-26B-A4B-it",
    "openai/gpt-oss-20b",
]
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"


@dataclass
class AdvisorResponse:
    content: str
    engine_used: str
    fallback_reason: str | None = None


def resolve_hf_token(secrets_obj: object | None = None) -> str | None:
    """Look up HF_TOKEN or HUGGINGFACEHUB_API_TOKEN from Streamlit secrets or env."""
    return _resolve_secret(("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HF_API_TOKEN"), secrets_obj)


def resolve_groq_token(secrets_obj: object | None = None) -> str | None:
    """Look up optional GROQ_API_KEY from Streamlit secrets or env."""
    return _resolve_secret(("GROQ_API_KEY",), secrets_obj)


def _resolve_secret(candidate_keys: tuple[str, ...], secrets_obj: object | None = None) -> str | None:
    if secrets_obj is not None:
        for key in candidate_keys:
            try:
                val = secrets_obj.get(key)  # type: ignore[attr-defined]
                if val and str(val).strip():
                    return str(val).strip()
            except Exception:
                pass
    for key in candidate_keys:
        val = os.environ.get(key)
        if val and val.strip():
            return val.strip()
    return None


def build_portfolio_context(
    summary: PortfolioSummary,
    seg_df: pd.DataFrame,
    role: str,
    pd_cutoff: float,
    pd_shock_pct: float,
    lgd_shock_pct: float,
) -> str:
    """Format concise portfolio telemetry for LLM or rule-based guidance."""
    top_seg = seg_df.iloc[0] if not seg_df.empty else None
    top_seg_line = (
        f"{top_seg['segment']} (Stressed ECL: ${top_seg['stressed_ecl']:,.0f}, "
        f"ECL Rate: {top_seg['ecl_rate_pct']:.2f}%, Avg PD: {top_seg['avg_pd_pct']:.2f}%)"
        if top_seg is not None
        else "N/A"
    )
    return (
        f"Role View: {role}\n"
        f"Loans: {summary.total_loans:,} | Total EAD: ${summary.total_ead:,.0f}\n"
        f"Baseline ECL: ${summary.baseline_ecl:,.0f} ({summary.ecl_coverage_pct:.2f}% of EAD)\n"
        f"Stressed ECL: ${summary.stressed_ecl:,.0f} ({summary.stressed_coverage_pct:.2f}% of EAD)\n"
        f"Active PD Cutoff: {pd_cutoff * 100:.1f}% | PD Shock: {pd_shock_pct:+.0f}% | LGD Shock: {lgd_shock_pct:+.0f}%\n"
        f"Flagged High-Risk Loans: {summary.flagged_count:,} (${summary.flagged_ead:,.0f} EAD, "
        f"${summary.ecl_prevented_by_cutoff:,.0f} ECL in flagged cohort)\n"
        f"Highest-Loss Segment: {top_seg_line}"
    )


def generate_rule_based_advice(
    summary: PortfolioSummary,
    seg_df: pd.DataFrame,
    role: str,
    pd_cutoff: float,
    user_question: str | None = None,
) -> str:
    """Produce deterministic, role-specific lending, pricing, and mitigation guidance."""
    top_seg = seg_df.iloc[0] if not seg_df.empty else None
    lowest_seg = seg_df.iloc[-1] if len(seg_df) > 1 else None

    lines: list[str] = []
    if user_question:
        lines.append(f"**Question Addressed:** _{user_question.strip()}_\n")

    if role == "CRO":
        lines.append("### Executive CRO Risk & Capital Assessment")
        lines.append(
            f"- **Capital & Provisioning Posture:** Stressed ECL stands at **\\${summary.stressed_ecl:,.0f}** "
            f"(**{summary.stressed_coverage_pct:.2f}%** coverage of \\${summary.total_ead:,.0f} total EAD), "
            f"up from **\\${summary.baseline_ecl:,.0f}** baseline."
        )
        if top_seg is not None:
            lines.append(
                f"- **Concentration Risk:** **{top_seg['segment']}** accounts for **\\${top_seg['stressed_ecl']:,.0f}** "
                f"in stressed ECL ({top_seg['ecl_rate_pct']:.2f}% loss rate, {top_seg['high_risk_share_pct']:.1f}% high-risk share). "
                "Recommend tightening concentration limits and requiring collateral/guarantees for new originations in this bucket."
            )
        lines.append(
            f"- **Underwriting Cutoff Impact:** Enforcing a **{pd_cutoff * 100:.0f}% PD cutoff** flags "
            f"**{summary.flagged_count:,} loans** (\\${summary.flagged_ead:,.0f} EAD), isolating "
            f"**\\${summary.ecl_prevented_by_cutoff:,.0f}** of projected credit loss while retaining **{summary.approved_ead_pct:.1f}%** of portfolio exposure."
        )
        lines.append("### Strategic Pricing & Risk Mitigation")
        lines.append("- **Risk-Adjusted Pricing Floor:** Enforce minimum risk premiums covering `PD × LGD + 1.5%` capital charge on Stage 2 accounts.")
        if lowest_seg is not None:
            lines.append(
                f"- **Growth Reallocation:** Shift marginal capital toward **{lowest_seg['segment']}** "
                f"(loss rate **{lowest_seg['ecl_rate_pct']:.2f}%**) to preserve risk-adjusted return on capital (RAROC)."
            )
    else:
        lines.append("### Credit Analyst Underwriting & Portfolio Triage")
        lines.append(
            f"- **Queue Prioritization:** Review the **{summary.flagged_count:,} flagged accounts** above the "
            f"**{pd_cutoff * 100:.0f}% PD threshold**; migrating high-PD Stage 2 borrowers into early collections/restructuring "
            f"addresses **\\${summary.ecl_prevented_by_cutoff:,.0f}** of stressed ECL."
        )
        if top_seg is not None:
            lines.append(
                f"- **Primary Segment Deep-Dive:** **{top_seg['segment']}** exhibits the highest loss density "
                f"(**{top_seg['avg_pd_pct']:.2f}%** avg PD, **{top_seg['avg_lgd_pct']:.1f}%** avg LGD). "
                "Audit DTI, utilization spikes, and 30+ DPD triggers for manual exception approvals."
            )
        lines.append("### Pricing & Mitigation Playbook")
        lines.append("- **Pricing Adjustments:** Apply tiered APR surcharges (+150–350 bps) or reduce credit lines on Stage 2 Watchlist exposures.")
        lines.append("- **LGD Reduction:** Require partial collateralization, co-signers, or shorter tenors for borderline approvals near the cutoff.")

    return "\n".join(lines)


def get_ai_recommendations(
    summary: PortfolioSummary,
    seg_df: pd.DataFrame,
    role: str,
    pd_cutoff: float,
    pd_shock_pct: float,
    lgd_shock_pct: float,
    hf_token: str | None = None,
    model_id: str = DEFAULT_HF_MODEL,
    user_question: str | None = None,
    groq_token: str | None = None,
) -> AdvisorResponse:
    """Query Groq or Hugging Face Router API if configured, else use rule-based fallback."""
    context = build_portfolio_context(summary, seg_df, role, pd_cutoff, pd_shock_pct, lgd_shock_pct)
    seg_table_md = seg_df.head(5).to_string(index=False) if not seg_df.empty else "No segments"

    if not hf_token and not groq_token:
        return AdvisorResponse(
            content=generate_rule_based_advice(summary, seg_df, role, pd_cutoff, user_question),
            engine_used="Rule-Based Risk Engine (Fallback)",
            fallback_reason="No HF_TOKEN or GROQ_API_KEY configured in Secrets/env.",
        )

    prompt = (
        f"You are a senior banking risk advisor preparing concise, actionable guidance for a {role}.\n"
        f"Use ONLY the verified portfolio numbers below:\n\n"
        f"{context}\n\n"
        f"Segment Breakdown:\n{seg_table_md}\n\n"
    )
    if user_question and user_question.strip():
        prompt += f"User Question: {user_question.strip()}\n\n"
    prompt += (
        "Provide 3 focused sections in clean Markdown: "
        "(1) Key Risk Findings, (2) Lending & Underwriting Actions, (3) Pricing & Mitigation Strategy. "
        "Keep it under 220 words."
    )

    last_error = "No compatible LLM inference provider responded."

    if groq_token:
        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={"Authorization": f"Bearer {groq_token}", "Content-Type": "application/json"},
                json={
                    "model": DEFAULT_GROQ_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 420,
                    "temperature": 0.25,
                },
                timeout=20,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
                if text and text.strip():
                    return AdvisorResponse(
                        content=text.strip(),
                        engine_used=f"Groq LLM ({DEFAULT_GROQ_MODEL})",
                    )
            last_error = f"Groq HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            last_error = f"Groq {type(exc).__name__}: {exc}"

    if hf_token:
        candidates = [model_id] + [m for m in HF_ROUTER_MODELS if m != model_id]
        for candidate in candidates:
            try:
                resp = requests.post(
                    HF_ROUTER_URL,
                    headers={
                        "Authorization": f"Bearer {hf_token}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": candidate,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 420,
                        "temperature": 0.25,
                    },
                    timeout=20,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    text = payload["choices"][0]["message"]["content"]
                    if text and text.strip():
                        return AdvisorResponse(
                            content=text.strip(),
                            engine_used=f"Hugging Face LLM ({candidate})",
                        )
                    last_error = f"Empty response from {candidate}."
                    continue

                err_detail = resp.text
                try:
                    err_json = resp.json()
                    err_obj = err_json.get("error", err_json)
                    if isinstance(err_obj, dict):
                        err_detail = err_obj.get("message") or str(err_obj)
                    else:
                        err_detail = str(err_obj)
                except Exception:
                    pass
                last_error = f"HTTP {resp.status_code} ({candidate}): {err_detail}"

                # Stop retrying other models if token auth or billing credits failed
                if resp.status_code in (401, 402, 403):
                    break
            except Exception as exc:
                last_error = f"{type(exc).__name__} ({candidate}): {exc}"

    return AdvisorResponse(
        content=generate_rule_based_advice(summary, seg_df, role, pd_cutoff, user_question),
        engine_used="Rule-Based Risk Engine (Fallback)",
        fallback_reason=last_error,
    )
