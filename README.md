# Airtel Care & Retention Desk

**Live App:** [https://airtel-caredesk.streamlit.app/](https://airtel-caredesk.streamlit.app/)

An end-to-end telecom analytics, churn prediction, and AI customer-care dashboard built with **Python, SQLite, DuckDB, scikit-learn, Streamlit, and Gemini**.

---

## Overview

**Airtel Care & Retention Desk** combines an automated data-engineering and machine-learning pipeline with an interactive multi-page Streamlit web application. It analyzes synthetic telecom subscriber, usage, and support-ticket data (`2,388` subscribers, `3,568` tickets, `14,328` monthly usage records), predicts subscriber churn risk (`0.8783` CV ROC-AUC), prioritizes retention outreach (`4.39x` lift), and powers a guardrailed Care Virtual Assistant.

---

## Key Features

1. **Care Assistant (RAG + Gemini Fallback)**
   - Answers customer-care and workspace questions using deterministic knowledge-base retrieval (`article`, `k=3`, `threshold=0.30`) with input guardrails (`empty`, `too_long`, `repeated_chars`, `blocked_keyword`).
   - Automatically invokes **Gemini (`gemini-3.5-flash-lite`)** when `GEMINI_API_KEY` is configured to answer open-ended telecom, app, or general questions.
   - Includes quick-fill example prompts and a timestamped question history in the sidebar.

2. **Executive Dashboard**
   - Displays core KPIs (`2,388` subscribers, `3,568` tickets, `13.86%` base churn rate, `4.39x` retention lift).
   - Interactive Churn Risk Overview donut chart, Top Churn Risk Drivers, and 6-month Data Usage Trend.

3. **Churn Prediction**
   - Per-subscriber out-of-fold churn probability lookup, risk band (`High` / `Medium` / `Low`), service profile, recommended retention action, and session watchlist.

4. **Analytics & Priority Queue**
   - Ticket category breakdowns, diagnostic charts (`chart_city_bar`, `chart_resolution_hist`, `chart_corr_heatmap`), and a filterable Top-25 risk-aware retention queue with CSV export.

5. **Reports**
   - Summary tables for data ingestion/cleaning, SQL-vs-pandas/DuckDB reconciliation, statistical hypothesis tests, model comparison, threshold tuning, and RAG/guardrail evaluations.

---

## Tech Stack

- **Frontend / App:** Streamlit (`app.py`)
- **Data & SQL:** pandas, NumPy, SQLite, DuckDB
- **Machine Learning & Stats:** scikit-learn, SciPy, imbalanced-learn
- **Visualization:** Matplotlib, Seaborn
- **AI / RAG:** Custom hash-embedding retrieval (`rag.py`), input guards (`guards.py`), Google GenAI SDK (`google-genai`)
- **Testing:** pytest (`tests/test_app.py`, `tests/test_charts.py`)

---

## Project Structure

```text
├── app.py                  # Multi-view Streamlit web application
├── requirements.txt        # Python dependencies
├── generate_data.py        # Synthetic telecom dataset generator
├── part_a_ingest.py        # API ingestion with retry & rate-limit handling
├── part_a_clean.py         # Deduplication, normalization & imputation
├── schema_check.py         # Record schema validation
├── build_db.py             # SQLite relational database builder
├── run_queries.py          # SQL analytical queries (queries.sql)
├── part_b_reconcile.py     # SQLite vs pandas vs DuckDB reconciliation
├── part_c_stats.py         # Descriptive stats, CLT, hypothesis tests & CIs
├── charts.py               # Diagnostic chart builders
├── part_d_model.py         # Leakage scan, churn models & threshold tuning
├── part_e_extract.py       # Structured ticket extraction & validation
├── part_e_queue.py         # Risk-aware retention priority queue
├── rag.py                  # Knowledge-base chunking & retrieval
├── guards.py               # Prompt/input guardrails & rate limiter
├── data/                   # Raw & cleaned CSV/JSON datasets
├── outputs/                # Generated metrics, scores, and reports
└── tests/                  # Pytest unit & Streamlit AppTest suites
```

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/rashinirale/project2026.git
   cd project2026
   ```

2. **Install dependencies** (Python 3.12+)
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Configure Gemini API key**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   *(Without a key, the app still runs offline using deterministic knowledge-base retrieval.)*

4. **Launch the Streamlit app**
   ```bash
   streamlit run app.py
   ```

---

## Deploying on Streamlit Community Cloud

1. Connect `rashinirale/project2026` (`main` branch, main file `app.py`) on [share.streamlit.io](https://share.streamlit.io).
2. Add your API key in **Manage app → Settings → Secrets** using TOML format:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
