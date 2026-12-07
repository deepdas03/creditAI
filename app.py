"""Credit Risk AI & Expected Credit Loss (ECL) Dashboard."""

from __future__ import annotations

import io
import json
import streamlit as st
import pandas as pd

from src.auth import (
    authenticate_user,
    create_user,
    init_db,
    list_report_snapshots,
    save_report_snapshot,
)
from src.charts import (
    plot_ecl_threshold_curve,
    plot_feature_importance,
    plot_pd_distribution,
    plot_segment_ecl,
)
from src.data_loader import normalize_and_validate_dataframe, read_uploaded_file
from src.llm_advisor import DEFAULT_HF_MODEL, get_ai_recommendations, resolve_groq_token, resolve_hf_token
from src.risk_engine import (
    apply_ecl_and_stress,
    compute_ecl_threshold_curve,
    compute_segment_summary,
    summarize_portfolio,
    train_and_score_pd,
)
from src.sample_data import generate_sample_portfolio, get_sample_csv_bytes


st.set_page_config(
    page_title="Credit Risk AI — ECL Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    "<style>.stMainBlockContainer, .block-container { max-width: 100% !important; }</style>",
    unsafe_allow_html=True,
)

init_db()


def _init_session_state() -> None:
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = {"username": "Demo User", "role": "Analyst", "is_demo": True}
    if "active_role" not in st.session_state:
        st.session_state["active_role"] = "Analyst"
    if "ai_advice" not in st.session_state:
        st.session_state["ai_advice"] = None


@st.cache_data(show_spinner=False)
def _load_default_portfolio() -> pd.DataFrame:
    return generate_sample_portfolio(n_loans=1500, seed=42)


@st.cache_data(show_spinner=False)
def _score_cached(df_json: str, model_type: str, recompute_from_target: bool):
    df_in = pd.read_json(io.StringIO(df_json), orient="split")
    return train_and_score_pd(
        df_in,
        model_type=model_type,  # type: ignore[arg-type]
        recompute_from_target=recompute_from_target,
    )


def _render_sidebar() -> tuple[str, pd.DataFrame, str, float, float, float, str, bool]:
    user = st.session_state["auth_user"]

    with st.sidebar:
        st.title("Credit Risk AI")

        # Role switch always visible & instant for Analyst / CRO views
        role_options = ["Analyst", "CRO"]
        default_idx = 0 if st.session_state["active_role"] == "Analyst" else 1
        active_role = st.radio(
            "Dashboard Role View",
            options=role_options,
            index=default_idx,
            horizontal=True,
            help="Switch between Credit Analyst (loan-level underwriting) and CRO (executive capital & portfolio risk) views.",
        )
        st.session_state["active_role"] = active_role

        page = st.selectbox(
            "Navigation",
            options=["Dashboard", "Stress Simulator & Underwriting", "AI Risk Assistant", "Report History"],
        )

        st.divider()
        st.subheader("Portfolio Dataset")
        uploaded_file = st.file_uploader(
            "Upload CSV or Parquet (optional)",
            type=["csv", "parquet"],
            help="Leave empty to explore the built-in 1,500-loan portfolio.",
        )
        st.download_button(
            label="Download Sample CSV",
            data=get_sample_csv_bytes(300),
            file_name="sample_credit_portfolio.csv",
            mime="text/csv",
            width="stretch",
        )

        manual_mapping: dict[str, str] | None = None
        if uploaded_file is not None:
            raw_df = read_uploaded_file(uploaded_file)
            source_name = uploaded_file.name
            with st.expander("Column Mapping (Optional)", expanded=False):
                cols = ["(Auto / Default)"] + list(raw_df.columns)
                manual_mapping = {
                    "segment": st.selectbox("Segment Column", cols, index=0),
                    "ead": st.selectbox("EAD / Exposure Column", cols, index=0),
                    "lgd": st.selectbox("LGD Column", cols, index=0),
                    "pd": st.selectbox("PD Column (if pre-scored)", cols, index=0),
                    "default_flag": st.selectbox("Default Target (0/1)", cols, index=0),
                }
        else:
            raw_df = _load_default_portfolio()
            source_name = "Built-in Credit Portfolio (1,500 loans)"

        st.divider()
        st.subheader("Model & Stress Controls")
        model_type = st.selectbox(
            "PD Model",
            options=["Logistic Regression", "Gradient Boosting", "Random Forest"],
            index=0,
        )
        recompute_pd = st.checkbox(
            "Train/Score PD Model on Dataset",
            value=True,
            help="Uncheck if your uploaded file already contains a calibrated 'pd' column you want to preserve.",
        )
        pd_cutoff_pct = st.slider("PD Rejection Cutoff (%)", min_value=5, max_value=60, value=25, step=1)
        pd_shock_pct = st.slider("Macro PD Stress Shock (%)", min_value=-20, max_value=150, value=0, step=5)
        lgd_shock_pct = st.slider("LGD Severity Shock (%)", min_value=-10, max_value=60, value=0, step=5)

        st.divider()
        # Optional persistent login without blocking demo visitors
        if user.get("is_demo"):
            st.caption("Session: **Demo Mode** (instant access)")
            with st.expander("Sign In / Create Account (Optional)", expanded=False):
                auth_tab = st.radio("Account Action", ["Login", "Sign Up"], horizontal=True, label_visibility="collapsed")
                if auth_tab == "Login":
                    u_in = st.text_input("Username", key="login_user")
                    p_in = st.text_input("Password", type="password", key="login_pass")
                    if st.button("Sign In", width="stretch"):
                        authed = authenticate_user(u_in, p_in)
                        if authed:
                            st.session_state["auth_user"] = {**authed, "is_demo": False}
                            st.session_state["active_role"] = authed["role"]
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")
                else:
                    nu_in = st.text_input("Choose username", key="signup_user")
                    np_in = st.text_input("Choose password", type="password", key="signup_pass")
                    nr_in = st.selectbox("Account Role", ["Analyst", "CRO"], key="signup_role")
                    if st.button("Create Account", width="stretch"):
                        ok, msg = create_user(nu_in, np_in, nr_in)
                        if ok:
                            st.success(msg)
                            st.session_state["auth_user"] = {"username": nu_in.strip(), "role": nr_in, "is_demo": False}
                            st.session_state["active_role"] = nr_in
                            st.rerun()
                        else:
                            st.error(msg)
        else:
            st.success(f"Signed in: **{user['username']}** ({user['role']})")
            if st.button("Sign Out to Demo Mode", width="stretch"):
                st.session_state["auth_user"] = {"username": "Demo User", "role": "Analyst", "is_demo": True}
                st.rerun()

    load_res = normalize_and_validate_dataframe(raw_df, source_name=source_name, manual_mapping=manual_mapping)
    for w in load_res.warnings:
        st.sidebar.warning(w)

    return (
        page,
        load_res.df,
        load_res.source_name,
        pd_cutoff_pct / 100.0,
        float(pd_shock_pct),
        float(lgd_shock_pct),
        model_type,
        recompute_pd,
    )


def _fmt_currency(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"${val / 1_000_000:.2f}M"
    return f"${val:,.0f}"


def _render_kpis(summary, role: str) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Loans", f"{summary.total_loans:,}")
    c2.metric("Total Exposure (EAD)", _fmt_currency(summary.total_ead))
    c3.metric("Baseline ECL", _fmt_currency(summary.baseline_ecl), f"{summary.ecl_coverage_pct:.2f}% of EAD")
    delta_ecl = summary.stressed_ecl - summary.baseline_ecl
    c4.metric(
        "Stressed ECL",
        _fmt_currency(summary.stressed_ecl),
        f"{delta_ecl:+,.0f} vs base",
        delta_color="inverse",
    )
    if role == "CRO":
        c5.metric(
            "ECL Isolated by Cutoff",
            _fmt_currency(summary.ecl_prevented_by_cutoff),
            f"{summary.approved_ead_pct:.1f}% EAD retained",
        )
    else:
        c5.metric(
            "Flagged High-Risk",
            f"{summary.flagged_count:,}",
            f"{_fmt_currency(summary.flagged_ead)} EAD",
            delta_color="inverse",
        )


def _render_dashboard_page(
    df_stressed: pd.DataFrame,
    summary,
    seg_df: pd.DataFrame,
    model_metrics,
    pd_cutoff: float,
    role: str,
) -> None:
    _render_kpis(summary, role)

    if role == "CRO":
        st.info(
            f"**CRO Executive Brief:** Portfolio stressed ECL coverage is **{summary.stressed_coverage_pct:.2f}%** "
            f"(\\${summary.stressed_ecl:,.0f}). Enforcing the **{pd_cutoff * 100:.0f}% PD cutoff** flags "
            f"**{summary.flagged_count:,} facilities** and isolates **\\${summary.ecl_prevented_by_cutoff:,.0f}** in projected loss."
        )
    else:
        auc_txt = f"{model_metrics.roc_auc:.3f}" if model_metrics.roc_auc is not None else "N/A"
        st.info(
            f"**Analyst Scoring Brief:** Active PD Engine = **{model_metrics.model_name}** "
            f"(Holdout ROC-AUC: **{auc_txt}**, Observed/Mean PD: **{summary.avg_pd * 100:.2f}%**, Avg LGD: **{summary.avg_lgd * 100:.1f}%**)."
        )

    curve_df = compute_ecl_threshold_curve(df_stressed)
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(plot_ecl_threshold_curve(curve_df, pd_cutoff), width="stretch")
    with col_r:
        st.plotly_chart(plot_pd_distribution(df_stressed, pd_cutoff), width="stretch")

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.plotly_chart(plot_segment_ecl(seg_df), width="stretch")
    with col_b2:
        fi_fig = plot_feature_importance(model_metrics.feature_importance)
        if fi_fig is not None:
            st.plotly_chart(fi_fig, width="stretch")
        else:
            st.subheader("IFRS-9 Stage Exposure Breakdown")
            st.dataframe(summary.stage_breakdown, width="stretch", hide_index=True)

    st.subheader("Segment Risk & ECL Summary")
    display_seg = seg_df.copy()
    display_seg["total_ead"] = display_seg["total_ead"].map(lambda x: f"${x:,.0f}")
    display_seg["baseline_ecl"] = display_seg["baseline_ecl"].map(lambda x: f"${x:,.0f}")
    display_seg["stressed_ecl"] = display_seg["stressed_ecl"].map(lambda x: f"${x:,.0f}")
    display_seg["avg_pd_pct"] = display_seg["avg_pd_pct"].map(lambda x: f"{x:.2f}%")
    display_seg["avg_lgd_pct"] = display_seg["avg_lgd_pct"].map(lambda x: f"{x:.1f}%")
    display_seg["ecl_rate_pct"] = display_seg["ecl_rate_pct"].map(lambda x: f"{x:.2f}%")
    display_seg["high_risk_share_pct"] = display_seg["high_risk_share_pct"].map(lambda x: f"{x:.1f}%")
    st.dataframe(display_seg, width="stretch", hide_index=True)


def _render_simulator_page(
    df_stressed: pd.DataFrame,
    summary,
    model_metrics,
    pd_cutoff: float,
) -> None:
    st.subheader("Underwriting Cutoff & IFRS-9 Stress Breakdown")
    _render_kpis(summary, st.session_state["active_role"])

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("#### IFRS-9 Stage Migration Summary")
        stage_df = summary.stage_breakdown.copy()
        stage_df["total_ead"] = stage_df["total_ead"].map(lambda x: f"${x:,.0f}")
        stage_df["baseline_ecl"] = stage_df["baseline_ecl"].map(lambda x: f"${x:,.0f}")
        stage_df["stressed_ecl"] = stage_df["stressed_ecl"].map(lambda x: f"${x:,.0f}")
        stage_df["avg_pd"] = stage_df["avg_pd"].map(lambda x: f"{x * 100:.2f}%")
        st.dataframe(stage_df, width="stretch", hide_index=True)

    with col2:
        st.markdown("#### PD Model Evaluation Metrics")
        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC", f"{model_metrics.roc_auc:.3f}" if model_metrics.roc_auc is not None else "N/A")
        m2.metric("PR-AUC", f"{model_metrics.pr_auc:.3f}" if model_metrics.pr_auc is not None else "N/A")
        m3.metric("Brier Score", f"{model_metrics.brier_score:.4f}" if model_metrics.brier_score is not None else "N/A")
        if model_metrics.notes:
            st.caption(model_metrics.notes)
        else:
            st.caption(f"Stratified split — Train: {model_metrics.train_size:,} | Test: {model_metrics.test_size:,}")

    st.markdown(f"#### High-Risk & Watchlist Loans (Stressed PD >= {pd_cutoff * 100:.0f}%)")
    only_flagged = st.checkbox("Show only flagged high-risk loans", value=True)
    view_df = df_stressed[df_stressed["high_risk_flag"]] if only_flagged else df_stressed
    view_df = view_df.sort_values("ecl_stressed", ascending=False)

    preferred_cols = [
        "loan_id",
        "segment",
        "ead",
        "pd_stressed",
        "lgd_stressed",
        "ecl_stressed",
        "ifrs9_stage",
        "suggested_apr_pct",
        "credit_score",
        "dti_ratio",
        "past_due_days",
    ]
    show_cols = [c for c in preferred_cols if c in view_df.columns]
    st.dataframe(view_df[show_cols].head(250), width="stretch", hide_index=True)

    st.download_button(
        label="Download Scored Portfolio CSV",
        data=df_stressed.to_csv(index=False).encode("utf-8"),
        file_name="scored_credit_portfolio.csv",
        mime="text/csv",
    )


def _render_assistant_page(
    summary,
    seg_df: pd.DataFrame,
    source_name: str,
    pd_cutoff: float,
    pd_shock_pct: float,
    lgd_shock_pct: float,
    role: str,
) -> None:
    st.subheader(f"AI Risk & Pricing Assistant ({role} View)")
    hf_token = resolve_hf_token(st.secrets)
    groq_token = resolve_groq_token(st.secrets)
    if groq_token or hf_token:
        st.success("Live LLM API key detected — generating AI insights (with automatic rule-based fallback).")
    else:
        st.info("No `HF_TOKEN` or `GROQ_API_KEY` detected in Secrets/environment — running in deterministic **Rule-Based Risk Engine** mode.")

    user_question = st.text_input(
        "Optional question about the current portfolio",
        placeholder="e.g., Which segment needs immediate pricing adjustments under this stress scenario?",
    )
    model_id = st.text_input("Hugging Face Model ID", value=DEFAULT_HF_MODEL)

    col_btn1, col_btn2 = st.columns([1, 1])
    generate_clicked = col_btn1.button("Generate Recommendations", type="primary", width="stretch")

    if generate_clicked or st.session_state["ai_advice"] is None:
        with st.spinner("Analyzing portfolio ECL and generating guidance..."):
            resp = get_ai_recommendations(
                summary=summary,
                seg_df=seg_df,
                role=role,
                pd_cutoff=pd_cutoff,
                pd_shock_pct=pd_shock_pct,
                lgd_shock_pct=lgd_shock_pct,
                hf_token=hf_token,
                model_id=model_id.strip() or DEFAULT_HF_MODEL,
                user_question=user_question,
                groq_token=groq_token,
            )
            st.session_state["ai_advice"] = resp

    advice = st.session_state["ai_advice"]
    if advice is not None:
        st.caption(f"Engine: **{advice.engine_used}**")
        if advice.fallback_reason and (hf_token or groq_token):
            st.warning(f"Fell back to rule-based analytics: {advice.fallback_reason}")
        st.markdown(advice.content)

        if col_btn2.button("Save Snapshot to Report History", width="stretch"):
            user = st.session_state["auth_user"]
            snap_id = save_report_snapshot(
                username=user["username"],
                role=role,
                source_name=source_name,
                summary_dict={
                    "total_loans": summary.total_loans,
                    "total_ead": round(summary.total_ead, 2),
                    "baseline_ecl": round(summary.baseline_ecl, 2),
                    "stressed_ecl": round(summary.stressed_ecl, 2),
                    "ecl_coverage_pct": round(summary.stressed_coverage_pct, 2),
                    "pd_cutoff_pct": round(pd_cutoff * 100.0, 1),
                },
                advice_markdown=advice.content,
            )
            st.success(f"Saved snapshot #{snap_id} to Report History.")


def _render_history_page() -> None:
    st.subheader("Saved Risk Report History")
    user = st.session_state["auth_user"]
    snapshots = list_report_snapshots(username=None if user.get("is_demo") else user["username"])
    if not snapshots:
        st.info("No saved report snapshots yet. Visit **AI Risk Assistant** and click **Save Snapshot to Report History**.")
        return

    for snap in snapshots:
        s = snap["summary"]
        title = (
            f"#{snap['id']} | {snap['created_at']} | {snap['role']} | {snap['source_name']} "
            f"— Stressed ECL: ${s.get('stressed_ecl', 0):,.0f}"
        )
        with st.expander(title, expanded=False):
            st.json(s)
            st.markdown(snap["advice_markdown"])
            st.download_button(
                label=f"Download Snapshot #{snap['id']} JSON",
                data=json.dumps(snap, indent=2).encode("utf-8"),
                file_name=f"credit_risk_snapshot_{snap['id']}.json",
                mime="application/json",
                key=f"dl_snap_{snap['id']}",
            )


def main() -> None:
    _init_session_state()

    (
        page,
        df_norm,
        source_name,
        pd_cutoff,
        pd_shock_pct,
        lgd_shock_pct,
        model_type,
        recompute_pd,
    ) = _render_sidebar()

    role = st.session_state["active_role"]
    st.title("Credit Risk AI — Expected Credit Loss (ECL) Dashboard")
    st.caption(f"Dataset: **{source_name}** · Active Role: **{role}**")

    # Segment filter in main area for quick slicing
    all_segments = sorted(df_norm["segment"].unique().tolist())
    selected_segments = st.multiselect(
        "Filter Portfolio Segments",
        options=all_segments,
        default=all_segments,
    )
    if not selected_segments:
        st.warning("Please select at least one portfolio segment.")
        return

    df_filtered = df_norm[df_norm["segment"].isin(selected_segments)].reset_index(drop=True)

    df_scored, model_metrics = _score_cached(
        df_filtered.to_json(orient="split"),
        model_type,
        recompute_pd,
    )
    df_stressed = apply_ecl_and_stress(
        df_scored,
        pd_threshold=pd_cutoff,
        pd_shock_pct=pd_shock_pct,
        lgd_shock_pct=lgd_shock_pct,
    )
    summary = summarize_portfolio(df_stressed)
    seg_df = compute_segment_summary(df_stressed)

    if page == "Dashboard":
        _render_dashboard_page(df_stressed, summary, seg_df, model_metrics, pd_cutoff, role)
    elif page == "Stress Simulator & Underwriting":
        _render_simulator_page(df_stressed, summary, model_metrics, pd_cutoff)
    elif page == "AI Risk Assistant":
        _render_assistant_page(summary, seg_df, source_name, pd_cutoff, pd_shock_pct, lgd_shock_pct, role)
    else:
        _render_history_page()


if __name__ == "__main__":
    main()
