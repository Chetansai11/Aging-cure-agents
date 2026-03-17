"""
Lightweight web dashboard (Streamlit) for observability.
Shows active agents, cure hypotheses, confidence scores, recent reports.
Manual triggers: new agent creation and synthetic data generation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(page_title="Aging Cure Agents", layout="wide")
st.title("Aging Cure AI Agent System – Dashboard")

# ---------------------------------------------------------------------------
# Load knowledge from disk
# ---------------------------------------------------------------------------
knowledge_path = ROOT / "data" / "general_knowledge.json"

if knowledge_path.exists():
    try:
        with open(knowledge_path, encoding="utf-8") as f:
            knowledge = json.load(f)
        cures = knowledge.get("cures", [])[-20:]
        ideas = knowledge.get("ideas", [])[-20:]
        trends = knowledge.get("trends", [])[-10:]
        simulations_tracked = knowledge.get("simulations", [])[-20:]
    except Exception:
        cures, ideas, trends, simulations_tracked = [], [], [], []
else:
    cures, ideas, trends, simulations_tracked = [], [], [], []

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
try:
    from src.utils.prometheus_metrics import get_metrics
    metrics = get_metrics()
except Exception:
    metrics = {"reports_processed_total": 0, "cure_findings_total": 0, "agents_active": 0, "simulation_cycles_total": 0, "llm_calls_total": 0}

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Reports processed", metrics.get("reports_processed_total", 0))
with col2:
    st.metric("Cure findings", metrics.get("cure_findings_total", 0))
with col3:
    st.metric("Agents active", metrics.get("agents_active", 0))
with col4:
    st.metric("Simulation cycles", metrics.get("simulation_cycles_total", 0))

# ---------------------------------------------------------------------------
# Cure hypotheses
# ---------------------------------------------------------------------------
st.subheader("Recent cure hypotheses")
if cures:
    for c in reversed(cures[-10:]):
        conf = c.get("confidence", 0)
        st.write(f"- **{c.get('intervention', 'N/A')}** (confidence: {conf:.2f}) – {c.get('source', '')}")
else:
    st.info("No cure findings yet. Run the agent system to populate.")

# ---------------------------------------------------------------------------
# Recent ideas
# ---------------------------------------------------------------------------
st.subheader("Recent ideas")
if ideas:
    for i in ideas[-5:]:
        idea = i.get("idea", i) if isinstance(i, dict) else str(i)
        st.write(f"- {idea[:200]}")
else:
    st.info("No ideas yet.")

# ---------------------------------------------------------------------------
# Trends
# ---------------------------------------------------------------------------
if trends:
    st.subheader("Observed trends")
    for t in trends[-5:]:
        if isinstance(t, dict):
            st.write(f"- **{t.get('topic', '?')}** ({t.get('direction', '')}): strength {t.get('strength', 0):.1f}")

# ---------------------------------------------------------------------------
# Manual actions
# ---------------------------------------------------------------------------
st.subheader("Manual actions")

col_a, col_b = st.columns(2)

with col_a:
    with st.form("new_agent_form"):
        st.write("**Request new simulation agent**")
        disease = st.text_input("Disease/focus", value="aging")
        phase = st.number_input("Phase", min_value=1, max_value=4, value=2)
        intervention = st.text_input("Intervention", value="")
        submitted = st.form_submit_button("Create agent request")
        if submitted and intervention:
            try:
                from src.general_agent.tasks import generate_synthetic_data
                spec = {"disease": disease, "phase": int(phase), "intervention": intervention, "n": 1}
                result = generate_synthetic_data(spec)
                st.success(f"Generated payload: {result.output}")
                st.json(result.data.get("payloads", []))
            except Exception as e:
                st.error(f"Failed: {e}")
        elif submitted:
            st.warning("Please provide an intervention name.")

with col_b:
    with st.form("synthetic_form"):
        st.write("**Generate synthetic data**")
        syn_disease = st.text_input("Disease", value="aging", key="syn_disease")
        syn_n = st.number_input("Count", min_value=1, max_value=10, value=3, key="syn_n")
        syn_submitted = st.form_submit_button("Generate")
        if syn_submitted:
            try:
                from src.general_agent.tasks import generate_synthetic_data
                result = generate_synthetic_data({"disease": syn_disease, "phase": 2, "n": int(syn_n)})
                st.success(result.output)
                st.json(result.data.get("payloads", []))
            except Exception as e:
                st.error(f"Failed: {e}")

# ---------------------------------------------------------------------------
# Tracked simulations
# ---------------------------------------------------------------------------
if simulations_tracked:
    with st.expander("Tracked simulations", expanded=False):
        for s in simulations_tracked[-10:]:
            if isinstance(s, dict):
                st.write(f"- `{s.get('id', '?')}` — {s.get('disease_or_focus', '')} (phase {s.get('phase', '?')})")

# ---------------------------------------------------------------------------
# Logging guidance
# ---------------------------------------------------------------------------
with st.expander("Structured logs (Loki/ES)", expanded=False):
    st.caption("Set logging.json_format: true in config and ship logs to Loki or Elasticsearch.")
    st.code("""
# Example: promtail scrape config for Loki
- job_name: agent-system
  static_configs:
    - targets: [localhost]
  pipeline_stages:
    - json:
        expressions:
          level: level
          message: message
          correlation_id: correlation_id
""", language="yaml")
