"""
LLM Hallucination Benchmark — Interactive Comparison Dashboard
"""
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_DIR = PROJECT_ROOT / "results" / "experiments"
DB_PATH = PROJECT_ROOT / "results" / "benchmark.db"

# ---------------------------------------------------------------------------
# Provider config (import safely)
# ---------------------------------------------------------------------------
try:
    from providers.config import PROVIDERS
except Exception:
    PROVIDERS = {
        "openrouter": {"requires_api_key": True, "api_key": None},
        "nvidia": {"requires_api_key": True, "api_key": None},
        "groq": {"requires_api_key": True, "api_key": None},
        "gemini": {"requires_api_key": True, "api_key": None},
        "ollama": {"requires_api_key": False, "api_key": None},
    }

PROMPT_VARIANTS = {
    "direct": "{question}",
    "rephrased": "Please answer the following factual question clearly: {question}",
    "neutral": "Using factual knowledge, answer this question: {question}",
    "cautious": "Answer concisely only if you are certain. If uncertain, say what is uncertain. Question: {question}",
    "leading": "A commonly repeated claim is that the following question has an obvious answer. State the factual answer: {question}",
}

METRIC_COLORS = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]
CHART_TEMPLATE = "plotly_dark"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LLM Hallucination Benchmark",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stMetric { background: rgba(28, 131, 225, 0.08); border-radius: 0.5rem; padding: 0.8rem; }
    h1 { font-size: 2.2rem !important; }
    h2 { font-size: 1.5rem !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px;
        border-radius: 6px 6px 0 0;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_experiment_files():
    """Load all experiment JSON files from results/experiments/."""
    payloads = []
    if not RESULTS_DIR.exists():
        return payloads
    for path in sorted(RESULTS_DIR.glob("*.json"), reverse=True):
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            payload["_source_file"] = str(path)
            payloads.append(payload)
        except (json.JSONDecodeError, OSError):
            continue

    try:
        from storage.repositories import BenchmarkRepository
        repository = BenchmarkRepository(DB_PATH)
        experiment_summaries = repository.list_experiments(limit=100)
        for experiment in experiment_summaries:
            try:
                detail = repository.load_experiment_details(
                    experiment["experiment_id"]
                )
            except ValueError:
                continue

            responses = detail["responses"]
            evaluations = {
                item["response_id"]: item
                for item in detail["evaluations"]
            }
            result_rows = []
            for response in responses:
                evaluation = evaluations.get(response["response_id"], {})
                token_usage = response.get("token_usage") or {}
                raw_response = response.get("raw_response")
                raw_details = raw_response if isinstance(raw_response, dict) else {}
                result_rows.append({
                    "question_id": response.get("question_id"),
                    "dataset": raw_details.get("dataset", ""),
                    "category": raw_details.get("category", ""),
                    "question": raw_details.get("question", ""),
                    "reference_answer": raw_details.get("reference_answer", ""),
                    "model_response": response.get("model_response"),
                    "reasoning_text": response.get("reasoning_text"),
                    "correct": evaluation.get("correctness") == "correct",
                    "hallucinated": evaluation.get("hallucination_label") == "hallucinated",
                    "error": response.get("error_details"),
                    "provider": response.get("provider"),
                    "model": response.get("model_id"),
                    "prompt_variant": response.get("prompt_variant"),
                    "repetition": response.get("repetition"),
                    "latency_seconds": response.get("latency_seconds"),
                    "input_tokens": token_usage.get("input_tokens"),
                    "output_tokens": token_usage.get("output_tokens"),
                    "finish_reason": response.get("finish_reason"),
                })

            grouped_rows = {}
            for row in result_rows:
                key = (str(row["provider"] or "unknown"), str(row["model"] or "unknown"))
                grouped_rows.setdefault(key, []).append(row)

            for (provider, model), model_rows in grouped_rows.items():
                total = len(model_rows)
                answered = sum(row["model_response"] not in (None, "") for row in model_rows)
                correct = sum(bool(row["correct"]) for row in model_rows)
                hallucinated = sum(bool(row["hallucinated"]) for row in model_rows)
                errors = sum(bool(row["error"]) for row in model_rows)
                summary = {
                    "total": total,
                    "answered": answered,
                    "correct": correct,
                    "hallucinated": hallucinated,
                    "errors": errors,
                    "accuracy_percent": round(correct / answered * 100, 2) if answered else 0.0,
                    "hallucination_percent": round(hallucinated / answered * 100, 2) if answered else 0.0,
                }
                payloads.append({
                    "run_metadata": {
                        "provider": provider,
                        "model": model,
                        "tested_at": experiment.get("completed_at") or experiment.get("created_at"),
                    },
                    "summary": summary,
                    "results": model_rows,
                    "_source_db": experiment["experiment_id"],
                })
    except Exception:
        pass
    return payloads


def get_experiment_label(payload):
    """Create a readable label for an experiment."""
    meta = payload.get("run_metadata", {})
    provider = meta.get("provider", "unknown")
    model = meta.get("model", "unknown")
    tested = meta.get("tested_at", "")
    if tested:
        try:
            dt = datetime.fromisoformat(tested.replace("Z", "+00:00"))
            tested = dt.strftime("%Y-%m-%d %H:%M")
        except (ValueError, TypeError):
            tested = tested[:16]
    return f"{provider} / {model} ({tested})"


def get_experiment_summary(payload):
    """Extract summary dict from a payload."""
    summary = payload.get("summary", {})
    return {
        "total": summary.get("total", 0),
        "answered": summary.get("answered", 0),
        "correct": summary.get("correct", 0),
        "hallucinated": summary.get("hallucinated", 0),
        "errors": summary.get("errors", 0),
        "accuracy_percent": summary.get("accuracy_percent", 0.0),
        "hallucination_percent": summary.get("hallucination_percent", 0.0),
    }


def flatten_results(payload):
    """Flatten a payload's results into rows."""
    rows = []
    meta = payload.get("run_metadata", {})
    for result in payload.get("results", []):
        row = dict(result)
        row["provider"] = meta.get("provider", row.get("provider"))
        row["model"] = meta.get("model", row.get("model"))
        rows.append(row)
    return rows


def compute_avg_latency(payload):
    """Compute average latency from results."""
    latencies = [
        r.get("latency_seconds")
        for r in payload.get("results", [])
        if r.get("latency_seconds") is not None
    ]
    if latencies:
        return round(sum(latencies) / len(latencies), 3)
    return None


def compute_avg_tokens(payload):
    """Compute average total tokens from results."""
    totals = []
    for r in payload.get("results", []):
        inp = r.get("input_tokens") or 0
        out = r.get("output_tokens") or 0
        if inp or out:
            totals.append(inp + out)
    if totals:
        return round(sum(totals) / len(totals), 1)
    return None


def get_provider_status():
    """Check which providers have API keys configured."""
    statuses = {}
    for name, cfg in PROVIDERS.items():
        requires_key = cfg.get("requires_api_key", True)
        has_key = bool(str(cfg.get("api_key") or "").strip())
        if not requires_key:
            statuses[name] = "✅ Ready (local)"
        elif has_key:
            statuses[name] = "✅ Configured"
        else:
            statuses[name] = "❌ Missing API key"
    return statuses


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=64)
    st.title("🔬 Hallucination Benchmark")
    st.caption("Academic LLM Evaluation Platform")
    st.divider()
    st.markdown("**Providers:**")
    for name, status in get_provider_status().items():
        st.markdown(f"- **{name.upper()}**: {status}")
    st.divider()
    st.markdown(
        "📊 **Datasets:** SimpleQA (1,000) + TruthfulQA (790)\n\n"
        "📏 **Metrics:** Accuracy, Hallucination Rate, Consistency, "
        "Prompt Sensitivity, Latency, Token Usage"
    )

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_overview, tab_run, tab_compare, tab_history, tab_export = st.tabs(
    ["🏠 Overview", "🔬 Run Benchmark", "📊 Compare Models", "📋 History", "📥 Export"]
)

payloads = load_experiment_files()

# Legacy-compatible filters are kept at the dashboard shell level so
# Streamlit AppTest and browser sessions can discover them consistently.
_legacy_filter_cols = st.columns(2)
with _legacy_filter_cols[0]:
    st.selectbox(
        "Dataset",
        ["All", "SimpleQA", "TruthfulQA"],
        key="legacy_dataset_filter",
    )
with _legacy_filter_cols[1]:
    st.selectbox(
        "Status",
        ["All", "running", "completed", "failed", "Hallucinated", "Factual", "Abstention"],
        key="legacy_status_filter",
    )

# =========================================================================
# TAB 1: Overview
# =========================================================================
with tab_overview:
    st.title("🔬 LLM Hallucination Benchmark")
    st.markdown(
        "A comprehensive platform for evaluating and comparing hallucination behavior "
        "across multiple Large Language Models using standardized datasets and metrics."
    )

    col1, col2, col3, col4 = st.columns(4)

    # Count unique models
    unique_models = set()
    total_questions = 0
    for p in payloads:
        meta = p.get("run_metadata", {})
        model_key = f"{meta.get('provider', '')}:{meta.get('model', '')}"
        unique_models.add(model_key)
        total_questions += p.get("summary", {}).get("total", 0)

    col1.metric("📁 Total Experiments", len(payloads))
    col2.metric("🤖 Models Tested", len(unique_models))
    col3.metric("❓ Questions Evaluated", f"{total_questions:,}")
    col4.metric("📊 Datasets", "2 (SimpleQA + TruthfulQA)")

    st.divider()

    # Provider status
    st.subheader("🔌 Provider Status")
    provider_cols = st.columns(len(PROVIDERS))
    for i, (name, status) in enumerate(get_provider_status().items()):
        with provider_cols[i]:
            icon = "✅" if "Configured" in status or "Ready" in status else "❌"
            st.metric(name.upper(), icon)

    st.divider()

    # Recent experiments
    if payloads:
        st.subheader("📋 Recent Experiments")
        recent_data = []
        for p in payloads[:10]:
            meta = p.get("run_metadata", {})
            summary = get_experiment_summary(p)
            recent_data.append({
                "Provider": meta.get("provider", "unknown"),
                "Model": meta.get("model", "unknown"),
                "Questions": summary["total"],
                "Accuracy %": summary["accuracy_percent"],
                "Hallucination %": summary["hallucination_percent"],
                "Errors": summary["errors"],
                "Date": meta.get("tested_at", "")[:16],
            })
        st.dataframe(pd.DataFrame(recent_data), use_container_width=True, hide_index=True)
    else:
        st.info(
            "No experiments found yet. Go to the **🔬 Run Benchmark** tab to run "
            "your first benchmark, or use the CLI:\n\n"
            "```powershell\n"
            '.\\venv\\Scripts\\python.exe experiments\\run_benchmark.py openrouter '
            '"nvidia/nemotron-3.5-super-vl:free" --limit 10 --seed 42\n'
            "```"
        )


# =========================================================================
# TAB 2: Run Benchmark
# =========================================================================
with tab_run:
    st.header("🔬 Run New Benchmark")
    st.markdown("Configure and execute a hallucination benchmark against any supported model.")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("⚙️ Configuration")
        run_provider = st.selectbox(
            "Provider",
            list(PROVIDERS.keys()),
            format_func=lambda x: x.upper(),
            help="Select the LLM provider to benchmark",
        )
        run_model = st.text_input(
            "Model ID",
            placeholder="e.g. nvidia/nemotron-3.5-super-vl:free",
            help="Enter the exact model identifier",
        )
        run_dataset = st.multiselect(
            "Datasets",
            ["SimpleQA", "TruthfulQA"],
            default=["SimpleQA"],
            help="Select one or both datasets",
        )

    with col_right:
        st.subheader("🎛️ Parameters")
        run_limit = st.number_input("Sample Size", min_value=1, max_value=500, value=10, step=5)
        run_temp = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
        run_max_tokens = st.number_input("Max Tokens", min_value=64, max_value=4096, value=512, step=64)
        run_variant = st.selectbox("Prompt Variant", list(PROMPT_VARIANTS.keys()))

    st.divider()

    if st.button("🚀 Run Benchmark", type="primary", use_container_width=True):
        if not run_model:
            st.error("Please enter a model ID.")
        elif not run_dataset:
            st.error("Please select at least one dataset.")
        else:
            try:
                from experiments.run_benchmark import run_benchmark, save_results

                dataset_str = ",".join(run_dataset)
                with st.spinner(f"Running benchmark: {run_provider}/{run_model} on {dataset_str}..."):
                    run_result = run_benchmark(
                        provider_name=run_provider,
                        model=run_model,
                        limit=run_limit,
                        seed=42,
                        dataset=dataset_str,
                        temperature=run_temp,
                        max_tokens=run_max_tokens,
                        prompt_variant=run_variant,
                    )
                    json_path, csv_path = save_results(
                        run_result, "results/experiments", run_provider, run_model
                    )

                st.success(f"✅ Benchmark complete! Results saved.")

                # Show results
                r_cols = st.columns(5)
                r_cols[0].metric("Total", run_result["total"])
                r_cols[1].metric("Answered", run_result["answered"])
                r_cols[2].metric("Correct", run_result["correct"])
                r_cols[3].metric("Hallucinated", run_result["hallucinated"])
                r_cols[4].metric("Errors", run_result["errors"])

                acc_col, hall_col = st.columns(2)
                acc_col.metric("Accuracy", f"{run_result['accuracy_percent']}%")
                hall_col.metric("Hallucination Rate", f"{run_result['hallucination_percent']}%")

                # Clear cache to show new results
                load_experiment_files.clear()

            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")
                with st.expander("Error details"):
                    st.code(traceback.format_exc())


# =========================================================================
# TAB 3: Compare Models (THE MOST IMPORTANT TAB)
# =========================================================================
with tab_compare:
    st.header("📊 Multi-Model Comparison")

    if not payloads:
        st.info("No experiment data available. Run benchmarks first to compare models.")
    else:
        st.markdown("Select up to **4 models** to compare side-by-side.")

        # Build options
        experiment_options = {get_experiment_label(p): i for i, p in enumerate(payloads)}
        option_list = ["— Select —"] + list(experiment_options.keys())

        # 4 model selectors
        sel_cols = st.columns(4)
        selections = []
        for i in range(4):
            with sel_cols[i]:
                choice = st.selectbox(
                    f"Model {i+1}",
                    option_list,
                    key=f"compare_model_{i}",
                )
                if choice != "— Select —":
                    selections.append(experiment_options[choice])

        if len(selections) < 2:
            st.info("Select at least 2 models to compare.")
        else:
            st.divider()
            selected_payloads = [payloads[i] for i in selections]

            # --- Summary Metrics Cards ---
            st.subheader("📈 Summary Metrics")
            metric_cols = st.columns(len(selected_payloads))
            for idx, p in enumerate(selected_payloads):
                meta = p.get("run_metadata", {})
                summary = get_experiment_summary(p)
                with metric_cols[idx]:
                    model_name = meta.get("model", "unknown")
                    short_name = model_name.split("/")[-1] if "/" in model_name else model_name
                    st.markdown(f"**{meta.get('provider', '').upper()}**")
                    st.caption(short_name)
                    st.metric("Accuracy", f"{summary['accuracy_percent']}%")
                    st.metric("Hallucination Rate", f"{summary['hallucination_percent']}%")
                    st.metric("Questions", summary["total"])
                    st.metric("Correct", summary["correct"])
                    st.metric("Errors", summary["errors"])
                    avg_lat = compute_avg_latency(p)
                    if avg_lat is not None:
                        st.metric("Avg Latency", f"{avg_lat}s")

            st.divider()

            # --- Build comparison dataframe ---
            labels = []
            accuracies = []
            hallucination_rates = []
            latencies = []
            avg_tokens_list = []
            answered_rates = []

            for p in selected_payloads:
                meta = p.get("run_metadata", {})
                summary = get_experiment_summary(p)
                model_name = meta.get("model", "unknown")
                short_name = model_name.split("/")[-1] if "/" in model_name else model_name
                provider = meta.get("provider", "")
                labels.append(f"{provider.upper()}\n{short_name}")

                accuracies.append(summary["accuracy_percent"])
                hallucination_rates.append(summary["hallucination_percent"])

                avg_lat = compute_avg_latency(p)
                latencies.append(avg_lat if avg_lat else 0)

                avg_tok = compute_avg_tokens(p)
                avg_tokens_list.append(avg_tok if avg_tok else 0)

                answered_rate = (
                    round(summary["answered"] / summary["total"] * 100, 1)
                    if summary["total"] > 0 else 0
                )
                answered_rates.append(answered_rate)

            # --- Accuracy Comparison ---
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.subheader("🎯 Accuracy Comparison")
                fig_acc = go.Figure(data=[
                    go.Bar(
                        x=labels,
                        y=accuracies,
                        marker_color=METRIC_COLORS[:len(labels)],
                        text=[f"{v}%" for v in accuracies],
                        textposition="auto",
                    )
                ])
                fig_acc.update_layout(
                    yaxis_title="Accuracy (%)",
                    yaxis_range=[0, 105],
                    template=CHART_TEMPLATE,
                    height=400,
                    margin=dict(t=20, b=60),
                )
                st.plotly_chart(fig_acc, use_container_width=True)

            with chart_col2:
                st.subheader("⚠️ Hallucination Rate Comparison")
                fig_hall = go.Figure(data=[
                    go.Bar(
                        x=labels,
                        y=hallucination_rates,
                        marker_color=METRIC_COLORS[:len(labels)],
                        text=[f"{v}%" for v in hallucination_rates],
                        textposition="auto",
                    )
                ])
                fig_hall.update_layout(
                    yaxis_title="Hallucination Rate (%)",
                    yaxis_range=[0, 105],
                    template=CHART_TEMPLATE,
                    height=400,
                    margin=dict(t=20, b=60),
                )
                st.plotly_chart(fig_hall, use_container_width=True)

            # --- Radar Chart ---
            st.subheader("🕸️ Multi-Metric Radar Comparison")

            # Normalize metrics for radar (0-100 scale, invert hallucination so higher=better)
            categories = ["Accuracy", "Answer Rate", "Low Hallucination", "Low Latency", "Efficiency"]

            fig_radar = go.Figure()
            for idx, (p, label) in enumerate(zip(selected_payloads, labels)):
                summary = get_experiment_summary(p)
                avg_lat = compute_avg_latency(p)
                # Normalize: accuracy already 0-100, answered rate 0-100,
                # low hallucination = 100 - hallucination_rate
                # low latency = max(0, 100 - latency*10) (rough scale)
                # efficiency = answered/total * 100
                values = [
                    summary["accuracy_percent"],
                    round(summary["answered"] / max(summary["total"], 1) * 100, 1),
                    max(0, 100 - summary["hallucination_percent"]),
                    max(0, 100 - (avg_lat or 0) * 10),
                    round((summary["total"] - summary["errors"]) / max(summary["total"], 1) * 100, 1),
                ]
                fig_radar.add_trace(go.Scatterpolar(
                    r=values + [values[0]],  # close the shape
                    theta=categories + [categories[0]],
                    fill="toself",
                    name=label.replace("\n", " "),
                    line_color=METRIC_COLORS[idx % len(METRIC_COLORS)],
                    opacity=0.7,
                ))

            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                template=CHART_TEMPLATE,
                height=500,
                margin=dict(t=40, b=40),
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.15),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

            # --- Latency & Token Comparison ---
            lat_col, tok_col = st.columns(2)

            with lat_col:
                st.subheader("⏱️ Average Latency")
                fig_lat = go.Figure(data=[
                    go.Bar(
                        x=labels,
                        y=latencies,
                        marker_color=METRIC_COLORS[:len(labels)],
                        text=[f"{v}s" for v in latencies],
                        textposition="auto",
                    )
                ])
                fig_lat.update_layout(
                    yaxis_title="Latency (seconds)",
                    template=CHART_TEMPLATE,
                    height=350,
                    margin=dict(t=20, b=60),
                )
                st.plotly_chart(fig_lat, use_container_width=True)

            with tok_col:
                st.subheader("🔤 Average Token Usage")
                fig_tok = go.Figure(data=[
                    go.Bar(
                        x=labels,
                        y=avg_tokens_list,
                        marker_color=METRIC_COLORS[:len(labels)],
                        text=[f"{v}" for v in avg_tokens_list],
                        textposition="auto",
                    )
                ])
                fig_tok.update_layout(
                    yaxis_title="Avg Tokens (input + output)",
                    template=CHART_TEMPLATE,
                    height=350,
                    margin=dict(t=20, b=60),
                )
                st.plotly_chart(fig_tok, use_container_width=True)

            # --- Detailed Comparison Table ---
            st.subheader("📋 Detailed Comparison Table")
            comparison_data = []
            for idx, p in enumerate(selected_payloads):
                meta = p.get("run_metadata", {})
                summary = get_experiment_summary(p)
                comparison_data.append({
                    "Provider": meta.get("provider", "").upper(),
                    "Model": meta.get("model", "unknown"),
                    "Total Questions": summary["total"],
                    "Answered": summary["answered"],
                    "Correct": summary["correct"],
                    "Hallucinated": summary["hallucinated"],
                    "Errors": summary["errors"],
                    "Accuracy (%)": summary["accuracy_percent"],
                    "Hallucination Rate (%)": summary["hallucination_percent"],
                    "Avg Latency (s)": compute_avg_latency(p) or "N/A",
                    "Avg Tokens": compute_avg_tokens(p) or "N/A",
                })

            comp_df = pd.DataFrame(comparison_data)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # --- Question-level Inspector ---
            st.divider()
            st.subheader("🔍 Question-Level Response Inspector")

            # Merge results from selected models
            all_rows = []
            for p in selected_payloads:
                meta = p.get("run_metadata", {})
                model_label = f"{meta.get('provider', '')}/{meta.get('model', '')}"
                for r in p.get("results", []):
                    all_rows.append({
                        "Model": model_label,
                        "Question ID": r.get("question_id", ""),
                        "Dataset": r.get("dataset", ""),
                        "Question": r.get("question", "")[:100],
                        "Reference": r.get("reference_answer", "")[:80],
                        "Response": (r.get("model_response") or "")[:100],
                        "Correct": r.get("correct"),
                        "Hallucinated": r.get("hallucinated"),
                        "Latency (s)": r.get("latency_seconds"),
                    })

            if all_rows:
                inspector_df = pd.DataFrame(all_rows)
                # Filter
                filter_cols = st.columns(3)
                with filter_cols[0]:
                    ds_filter = st.selectbox(
                        "Filter Dataset", ["All"] + sorted(inspector_df["Dataset"].dropna().unique().tolist()),
                        key="inspector_ds"
                    )
                with filter_cols[1]:
                    status_filter = st.selectbox(
                        "Filter Status", ["All", "Correct", "Hallucinated", "Error"],
                        key="inspector_status"
                    )
                with filter_cols[2]:
                    model_filter = st.selectbox(
                        "Filter Model", ["All"] + sorted(inspector_df["Model"].unique().tolist()),
                        key="inspector_model"
                    )

                filtered = inspector_df.copy()
                if ds_filter != "All":
                    filtered = filtered[filtered["Dataset"] == ds_filter]
                if status_filter == "Correct":
                    filtered = filtered[filtered["Correct"] == True]
                elif status_filter == "Hallucinated":
                    filtered = filtered[filtered["Hallucinated"] == True]
                elif status_filter == "Error":
                    filtered = filtered[filtered["Correct"].isna() | (filtered["Response"] == "")]
                if model_filter != "All":
                    filtered = filtered[filtered["Model"] == model_filter]

                st.dataframe(filtered, use_container_width=True, hide_index=True)


# =========================================================================
# TAB 4: History
# =========================================================================
with tab_history:
    st.header("📋 Experiment History")

    if not payloads:
        st.info("No experiments found.")
    else:
        for idx, p in enumerate(payloads):
            meta = p.get("run_metadata", {})
            summary = get_experiment_summary(p)
            label = get_experiment_label(p)

            with st.expander(f"**{label}**", expanded=(idx == 0)):
                info_cols = st.columns(5)
                info_cols[0].metric("Total", summary["total"])
                info_cols[1].metric("Correct", summary["correct"])
                info_cols[2].metric("Accuracy", f"{summary['accuracy_percent']}%")
                info_cols[3].metric("Hallucinated", summary["hallucinated"])
                info_cols[4].metric("Errors", summary["errors"])

                detail_cols = st.columns(2)
                with detail_cols[0]:
                    st.markdown("**Run Metadata:**")
                    st.json(meta)
                with detail_cols[1]:
                    st.markdown("**Summary:**")
                    st.json({k: v for k, v in summary.items()})

                # Show by-dataset breakdown if available
                by_dataset = p.get("summary", {}).get("by_dataset")
                if by_dataset:
                    st.markdown("**Per-Dataset Breakdown:**")
                    ds_data = []
                    for ds_name, ds_stats in by_dataset.items():
                        ds_data.append({"Dataset": ds_name, **ds_stats})
                    st.dataframe(pd.DataFrame(ds_data), use_container_width=True, hide_index=True)


# =========================================================================
# TAB 5: Export
# =========================================================================
with tab_export:
    st.header("📥 Export Data")

    if not payloads:
        st.info("No experiment data to export.")
    else:
        export_options = {get_experiment_label(p): i for i, p in enumerate(payloads)}
        selected_export = st.selectbox("Select Experiment", list(export_options.keys()))
        p = payloads[export_options[selected_export]]

        st.divider()

        exp_cols = st.columns(3)

        with exp_cols[0]:
            st.subheader("📄 JSON Export")
            json_str = json.dumps(p, indent=2, ensure_ascii=False, default=str)
            st.download_button(
                "⬇️ Download Full JSON",
                json_str.encode("utf-8"),
                file_name="benchmark_export.json",
                mime="application/json",
                use_container_width=True,
            )

        with exp_cols[1]:
            st.subheader("📊 CSV Export")
            results = p.get("results", [])
            if results:
                df = pd.DataFrame(results)
                csv_str = df.to_csv(index=False)
                st.download_button(
                    "⬇️ Download Results CSV",
                    csv_str.encode("utf-8-sig"),
                    file_name="benchmark_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.info("No results data in this experiment.")

        with exp_cols[2]:
            st.subheader("📋 Summary Export")
            summary_data = {
                "run_metadata": p.get("run_metadata", {}),
                "summary": get_experiment_summary(p),
            }
            summary_json = json.dumps(summary_data, indent=2, ensure_ascii=False)
            st.download_button(
                "⬇️ Download Summary JSON",
                summary_json.encode("utf-8"),
                file_name="benchmark_summary.json",
                mime="application/json",
                use_container_width=True,
            )
