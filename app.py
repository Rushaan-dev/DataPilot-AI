from __future__ import annotations

import io
import os
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core.charts import build_chart
from core.code_preview import pandas_code_preview
from core.engine import execute_plan, result_summary
from core.planner import GeminiAPIError, generate_plan, offline_plan
from core.profiler import build_profile, data_quality_report
from core.sample_data import make_sample_sales_data
from core.security import PlanValidationError, validate_plan

load_dotenv()

st.set_page_config(
    page_title="Chat with Your CSV | AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# UI THEME
# ============================================================

PALETTES = {
    "light": {"bg": "#f7f8fc", "surface": "#ffffff", "side": "#eef1f8", "text": "#141b2d",
              "muted": "#5f6b83", "border": "#e1e6f0", "primary": "#4f46e5", "soft": "#eef0ff"},
    "dark": {"bg": "#0d111c", "surface": "#161c2b", "side": "#121726", "text": "#e9edf7",
             "muted": "#9aa5bd", "border": "#2a3348", "primary": "#7c74ff", "soft": "#222545"},
}

CSS = """
.block-container { max-width: 1240px; padding-top: 3.5rem; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
.hero { padding: 2.1rem 2.3rem; border-radius: 22px; margin-bottom: 1.6rem;
  background: linear-gradient(120deg, #312e81, #4f46e5 55%, #0e7490);
  box-shadow: 0 14px 34px rgba(20,27,45,.18); }
.hero h1 { color: #fff !important; font-size: 2.2rem; margin: 0; padding: 0 0 .4rem; }
.hero p { color: #e6e9ff !important; margin: 0; max-width: 760px; }
.chip { display: inline-block; margin: 1rem .45rem 0 0; padding: .25rem .8rem; color: #fff;
  border-radius: 99px; font-size: .78rem; background: rgba(255,255,255,.16); }
.card-grid { display: grid; gap: 1rem; margin: .6rem 0 1.4rem;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
  padding: 1.2rem; transition: transform .15s, border-color .15s; }
.card:hover { transform: translateY(-3px); border-color: var(--primary); }
.card .icon { display: inline-block; font-size: 1.35rem; padding: .35rem .6rem;
  border-radius: 12px; background: var(--soft); }
.card h4 { margin: .7rem 0 .3rem; padding: 0; font-size: 1rem; color: var(--text); }
.card p { margin: 0; font-size: .87rem; color: var(--muted); }
div[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--border);
  border-left: 4px solid var(--primary); border-radius: 14px; padding: .9rem 1.1rem; }
[data-testid="stTabs"] [role="tablist"] { gap: .35rem; background: var(--surface);
  padding: .35rem; border: 1px solid var(--border); border-radius: 14px; }
[data-testid="stTabs"] [role="tab"] { border-radius: 10px; padding: .4rem 1.1rem; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: var(--primary); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #fff; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
.stButton button, .stDownloadButton button { border-radius: 11px; min-height: 2.7rem; font-weight: 650; }
[data-testid="stExpander"] details, [data-testid="stChatMessage"] {
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px; }
[data-testid="stChatMessage"] { padding: 1rem; margin-bottom: .6rem; }
"""


def save_theme():
    st.session_state["dp_dark"] = st.session_state["dp_toggle"]


def apply_theme():
    st.session_state.setdefault("dp_dark", False)
    st.session_state["dp_toggle"] = st.session_state["dp_dark"]
    st.sidebar.toggle("🌙 Dark mode", key="dp_toggle", on_change=save_theme)

    mode = "dark" if st.session_state["dp_dark"] else "light"
    colors = PALETTES[mode]
    options = {
        "theme.base": mode,
        "theme.primaryColor": colors["primary"],
        "theme.backgroundColor": colors["bg"],
        "theme.secondaryBackgroundColor": colors["side"],
        "theme.textColor": colors["text"],
    }
    if any(st._config.get_option(k) != v for k, v in options.items()):
        for key, value in options.items():
            st._config.set_option(key, value)
        st.rerun()

    variables = "".join(f"--{name}: {value};" for name, value in colors.items())
    st.markdown(f"<style>:root {{{variables}}}{CSS}</style>", unsafe_allow_html=True)


def show_hero(title, subtitle, chips):
    tags = "".join(f'<span class="chip">{chip}</span>' for chip in chips)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{tags}</div>',
                unsafe_allow_html=True)


def show_cards(items):
    body = "".join(
        f'<div class="card"><span class="icon">{icon}</span><h4>{title}</h4><p>{text}</p></div>'
        for icon, title, text in items
    )
    st.markdown(f'<div class="card-grid">{body}</div>', unsafe_allow_html=True)


if "dataframe" not in st.session_state:
    st.session_state.dataframe = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = ""
if "history" not in st.session_state:
    st.session_state.history = []
if "upload_signature" not in st.session_state:
    st.session_state.upload_signature = None


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    raw = uploaded_file.getvalue()
    if len(raw) > 100 * 1024 * 1024:
        raise ValueError("Files larger than 100 MB are not supported in this demo.")
    if suffix == ".csv":
        try:
            return pd.read_csv(io.BytesIO(raw), low_memory=False)
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(raw), encoding="latin-1", low_memory=False)
    if suffix == ".xlsx":
        return pd.read_excel(io.BytesIO(raw))
    raise ValueError("Please upload a CSV or Excel file (.csv or .xlsx).")


def display_result(item: dict):
    st.markdown(item.get("answer", ""))
    if item.get("error"):
        st.error(item["error"])
        return
    if item.get("chart") is not None:
        st.plotly_chart(item["chart"], use_container_width=True, key=f"chart_{item['id']}")
    result = item.get("result")
    if isinstance(result, pd.DataFrame):
        st.dataframe(result, use_container_width=True, hide_index=True)
        csv_bytes = result.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download result as CSV",
            data=csv_bytes,
            file_name="analysis_result.csv",
            mime="text/csv",
            key=f"download_{item['id']}",
        )
    if item.get("code"):
        with st.expander("View equivalent Pandas code"):
            st.code(item["code"], language="python")
            st.caption(
                "This is a readable code preview. The application executes validated, "
                "predefined Pandas operations rather than running arbitrary AI-generated code."
            )
    if item.get("plan"):
        with st.expander("View validated analysis plan"):
            st.json(item["plan"])


with st.sidebar:
    st.title("📊 AI Data Analyst")
    st.caption("Ask questions. Explore your data. Understand the results.")

apply_theme()

with st.sidebar:
    st.divider()
    st.subheader("📁 1. Add your dataset")
    uploaded = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx"],
        help="The dataset is processed locally in this app session.",
    )

    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        signature = (uploaded.name, hashlib.sha256(upload_bytes).hexdigest())
        if signature != st.session_state.upload_signature:
            try:
                loaded = load_uploaded_file(uploaded)
                if loaded.empty:
                    st.error("The uploaded file contains no data rows.")
                elif len(loaded.columns) == 0:
                    st.error("No columns were found in the uploaded file.")
                else:
                    loaded.columns = [
                        str(c).strip() if str(c).strip() else f"column_{i+1}"
                        for i, c in enumerate(loaded.columns)
                    ]
                    if len(set(loaded.columns)) != len(loaded.columns):
                        loaded.columns = [
                            f"{c}_{i+1}" if list(loaded.columns).count(c) > 1 else c
                            for i, c in enumerate(loaded.columns)
                        ]
                    st.session_state.dataframe = loaded
                    st.session_state.dataset_name = uploaded.name
                    st.session_state.upload_signature = signature
                    st.session_state.history = []
                    st.success("Dataset loaded successfully.")
            except Exception as exc:
                st.error(f"Could not load file: {exc}")

    if st.button("✨ Load built-in demo dataset", use_container_width=True):
        st.session_state.dataframe = make_sample_sales_data()
        st.session_state.dataset_name = "sample_sales_data.csv (fictional demo)"
        st.session_state.upload_signature = None
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.subheader("🤖 2. AI configuration")
    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API key",
        value=env_key,
        type="password",
        help="You can also save GEMINI_API_KEY in a local .env file.",
    )
    model = st.text_input(
        "Gemini model",
        value=os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
        help="Default: gemini-4-hydrogen. Change this if your API account uses another model.",
    )
    allow_ai = st.checkbox(
        "Allow sending dataset schema, my question and recent chat context to Gemini",
        value=False,
        help=(
            "The full dataset and its rows are not sent. Only the schema/profile summary "
            "and your question are sent to Gemini when this box is checked."
        ),
    )
    if api_key and allow_ai:
        st.success("AI mode is enabled for this session.")
    else:
        st.info("Local demo mode is available. Enable consent and add a key for Gemini AI.")

    st.divider()
    st.caption("🔒 Privacy: uploaded data stays in this app session. Only schema metadata, your prompt and short recent chat context are sent to Gemini when you explicitly enable AI mode.")


show_hero(
    "Chat with Your CSV",
    "Ask questions in plain English and get calculated answers, interactive charts "
    "and transparent analysis steps.",
    ["Natural language", "Interactive charts", "Validated operations"],
)

df = st.session_state.dataframe

if df is None:
    st.subheader("Turn data into answers")
    st.write("Upload a CSV or Excel file from the sidebar, or load the fictional demo dataset.")
    show_cards([
        ("🔎", "Automatic profiling", "Data types, missing values and duplicate checks."),
        ("💬", "Plain-English questions", "For example: average sales by region."),
        ("📈", "Interactive charts", "Distributions, rankings and comparisons."),
        ("🧾", "Transparent results", "Analysis plan, Pandas code and downloadable tables."),
    ])
    st.info("For AI-powered questions, add your Gemini API key in the sidebar and enable the schema-sharing checkbox.")
    st.stop()

if df.shape[1] > 200:
    st.warning("This dataset has more than 200 columns. Some AI questions may be difficult to interpret.")
if len(df) > 1_000_000:
    st.warning("Large dataset detected. Analysis may use significant memory.")

profile = build_profile(df)

top = st.columns(4)
top[0].metric("Rows", f"{len(df):,}")
top[1].metric("Columns", f"{len(df.columns):,}")
top[2].metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
top[3].metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
st.caption(f"Current dataset: **{st.session_state.dataset_name}**")

overview_tab, preview_tab, quality_tab, chat_tab = st.tabs(
    ["📊 Overview", "🗂️ Data Preview", "🩺 Data Quality", "💬 Chat with Data"]
)

with overview_tab:
    c1, c2 = st.columns([1.1, 0.9])
    with c1:
        st.subheader("Column overview")
        schema_df = pd.DataFrame(profile["columns"])
        schema_df.columns = ["Column", "Data type", "Missing values", "Unique values"]
        st.dataframe(schema_df, use_container_width=True, hide_index=True)
    with c2:
        st.subheader("Numeric summary")
        numeric = df.select_dtypes(include="number")
        if numeric.empty:
            st.info("No numeric columns were detected.")
        else:
            st.dataframe(numeric.describe().T, use_container_width=True)

with preview_tab:
    st.subheader("First 100 rows")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download uploaded dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="dataset_export.csv",
        mime="text/csv",
    )

with quality_tab:
    st.subheader("Data quality report")
    st.dataframe(data_quality_report(df), use_container_width=True, hide_index=True)
    st.write(f"**Duplicate rows:** {int(df.duplicated().sum()):,}")
    st.caption("This report identifies common data-quality issues; it does not automatically modify your original dataset.")

with chat_tab:
    st.subheader("Ask a question about your data")
    st.caption("Try a calculation, comparison, filter, ranking, summary, correlation, or chart request.")

    for item in st.session_state.history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            display_result(item)

    question = st.chat_input("Ask something about your dataset...")
    if question:
        with st.spinner("Understanding your question and analyzing the data..."):
            try:
                if api_key and allow_ai:
                    raw_plan = generate_plan(
                        question=question,
                        profile=profile,
                        api_key=api_key,
                        model=model.strip() or "gemini-4-hydrogen",
                        conversation_context=[
                            {
                                "question": previous["question"],
                                "intent": (previous.get("plan") or {}).get("intent"),
                                "summary": (previous.get("plan") or {}).get("explanation", ""),
                            }
                            for previous in st.session_state.history[-4:]
                        ],
                    )
                    mode_label = "Gemini AI"
                else:
                    raw_plan = offline_plan(question, df)
                    mode_label = "Local demo mode"

                plan = validate_plan(raw_plan, [str(c) for c in df.columns])
                if plan["intent"] == "unknown":
                    answer = (
                        f"**{mode_label}:** {plan.get('explanation') or 'I could not map that question to a supported analysis.'}"
                    )
                    result = pd.DataFrame()
                    chart = None
                    code = ""
                else:
                    result = execute_plan(df, plan)
                    chart = build_chart(result, plan) if plan["intent"] == "chart" else None
                    answer = (
                        f"**{mode_label}:** {plan.get('explanation', 'Analysis completed.')}\n\n"
                        f"{result_summary(result) if plan['intent'] != 'chart' else 'Interactive chart generated successfully.'}"
                    )
                    code = pandas_code_preview(plan)

                item = {
                    "id": len(st.session_state.history) + 1,
                    "question": question,
                    "answer": answer,
                    "result": result,
                    "chart": chart,
                    "code": code,
                    "plan": plan,
                    "error": None,
                }
            except (GeminiAPIError, PlanValidationError, ValueError, KeyError, TypeError) as exc:
                item = {
                    "id": len(st.session_state.history) + 1,
                    "question": question,
                    "answer": "I could not complete that analysis.",
                    "result": None,
                    "chart": None,
                    "code": "",
                    "plan": None,
                    "error": str(exc),
                }
            except Exception as exc:
                item = {
                    "id": len(st.session_state.history) + 1,
                    "question": question,
                    "answer": "An unexpected error occurred while analyzing the dataset.",
                    "result": None,
                    "chart": None,
                    "code": "",
                    "plan": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        st.session_state.history.append(item)
        st.rerun()

    if st.session_state.history:
        if st.button("🗑️ Clear chat history"):
            st.session_state.history = []
            st.rerun()