# Credit Risk AI — Expected Credit Loss (ECL) Dashboard

An interactive credit risk analytics platform that models **Probability of Default (PD)**, computes **Expected Credit Loss (`ECL = PD × LGD × EAD`)**, simulates macro stress scenarios & underwriting cutoffs, and generates role-tailored **Analyst / CRO** lending recommendations using **Hugging Face LLMs** (with automatic rule-based fallback).

## Key Features
- **Instant Demo Mode + Optional Persistent Accounts:** Visitors land directly on a working 1,500-loan credit portfolio with instant **Analyst / CRO** role switching; optional SQLite-backed login/sign-up saves report snapshots.
- **ML PD Modeling & Validation:** Supports **Logistic Regression**, **Gradient Boosting**, and **Random Forest** with stratified train/test evaluation (`ROC-AUC`, `PR-AUC`, `Brier Score`) and permutation feature importance.
- **Dynamic ECL & IFRS-9 Stress Simulator:** Real-time PD cutoff curves, PD distribution histograms by IFRS-9 stage, macro PD/LGD stress sliders, and risk-adjusted pricing floors (`suggested_apr_pct`).
- **Flexible CSV / Parquet Upload:** Automatic alias mapping, safe fallback defaults (never crashes on missing columns), and one-click sample CSV download.
- **AI Risk & Pricing Assistant:** Uses `huggingface_hub.InferenceClient` when `HF_TOKEN` is configured, and falls back seamlessly to deterministic risk-engine recommendations.

## Project Structure
```text
├── app.py                     # Streamlit entry point & UI
├── src/
│   ├── auth.py                # PBKDF2-hashed SQLite auth & report snapshot storage
│   ├── charts.py              # Plotly visualizations
│   ├── data_loader.py         # CSV/Parquet ingestion, alias mapping & validation
│   ├── llm_advisor.py         # Hugging Face LLM client + rule-based fallback
│   ├── risk_engine.py         # PD modeling, ECL math, stress testing & IFRS-9 staging
│   └── sample_data.py         # Deterministic synthetic loan portfolio generator
├── tests/
│   └── test_risk_engine.py    # Unit & integration tests
├── .streamlit/config.toml
└── requirements.txt
```

## Quickstart (Local)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Optional: Enable Live Hugging Face LLM Recommendations
Add your token locally to `.streamlit/secrets.toml` (or **Streamlit Cloud → Settings → Secrets**):
```toml
HF_TOKEN = "hf_your_token_here"
```

## Run Tests
```bash
python -m unittest discover -s tests -v
```
