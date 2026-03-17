"""
General Agent tasks: LLM aggregation, trend detection, clinical search, synthetic data, decide_new_agents, cure validation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

from ..utils.llm_json import strip_and_parse_llm_json

logger = logging.getLogger(__name__)


@dataclass
class GeneralTaskResult:
    name: str
    success: bool
    output: str
    data: dict[str, Any]


def _get_llm():
    from ..llm import LLMClient
    from ..llm.client import get_global_circuit_breaker_registry
    from ..settings import get_settings

    s = get_settings()
    cb_registry = get_global_circuit_breaker_registry()
    return LLMClient(
        provider=s.llm.provider,
        model=s.llm.model,
        api_key_env=s.llm.api_key_env,
        timeout_seconds=s.llm.timeout_seconds,
        max_retries=s.llm.max_retries,
        temperature=s.llm.temperature,
        cache_dir=s.llm.cache_dir,
        use_cache=s.llm.use_cache,
        circuit_breaker_registry=cb_registry,
        max_concurrent_calls=s.llm.max_concurrent_calls,
        max_calls_per_minute=s.llm.max_calls_per_minute,
    )


def _llm_json_call(system: str, prompt: str, task_name: str, max_tokens: int = 1024) -> dict[str, Any]:
    """Common helper: call the LLM expecting JSON and parse the result."""
    llm = _get_llm()
    resp = llm.complete(
        prompt=prompt,
        system=system,
        max_tokens=max_tokens,
        task_name=task_name,
        simulation_id="general",
        disease="aging",
        expect_json=True,
    )
    parsed = strip_and_parse_llm_json(resp)
    return parsed if isinstance(parsed, dict) else {}


def _collect_all(reports: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """Collect all cures, ideas, improvements from a list of report dicts."""
    cures: list[str] = []
    ideas: list[str] = []
    improvements: list[str] = []
    for r in reports:
        cures.extend(r.get("cure_solutions") or [])
        ideas.extend(r.get("new_ideas") or [])
        improvements.extend(r.get("improvements") or [])
    return cures, ideas, improvements


def _empty_aggregate_result(name: str) -> GeneralTaskResult:
    return GeneralTaskResult(
        name=name,
        success=True,
        output="No reports to aggregate",
        data={"summary": "", "cure_solutions": [], "new_ideas": [], "improvements": [], "top_progress": []},
    )


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

AGGREGATE_SYSTEM = """
You are a senior research director aggregating multiple simulation reports.

Return ONLY valid JSON:
{
  "summary": string,
  "recurring_issues": [string],
  "top_progress": [string],
  "cure_highlights": [string]
}

Rules:
- summary <= 900 characters
- recurring_issues: 0-6 items (<=160 chars each)
- top_progress: 0-6 items (<=160 chars each)
- cure_highlights: 0-4 items (<=200 chars each)
- no markdown, no extra keys
- no line breaks inside strings
"""

TIER1_AGGREGATE_SYSTEM = """
You are an expert scientific editor.

Return ONLY valid JSON:
{"summary": string}

Rules:
- summary <= 700 characters
- 3-6 sentences max
- no markdown, no extra keys
- no line breaks inside the string
"""

SYNTHETIC_SYSTEM = """
You are generating plausible synthetic clinical-trial outcomes.

Return one JSON object per line (JSONL). No markdown, no extra text.

Each line must be a JSON object with:
{
  "disease_or_focus": string,
  "phase": integer,
  "intervention": string,
  "outcome_measures": [string],
  "enrollment": integer,
  "results": string (optional)
}

Rules:
- 1 line per study
- keep strings concise (<=200 chars)
- no line breaks inside strings
"""

DECIDE_SYSTEM = """
You decide whether to spawn additional simulation agents.

Return ONLY valid JSON:
{
  "recommend_new": boolean,
  "reason": string,
  "description": {
    "disease_or_focus": string,
    "phase": integer,
    "intervention": string
  } (only if recommend_new is true)
}

Rules:
- reason <= 200 characters
- no markdown, no extra keys
- no line breaks inside strings
"""

CURE_CONFIDENCE_LLM_SYSTEM = """You score the plausibility of a cure/therapy hypothesis (0.0 to 1.0) based on:
- Retrieved literature context (if provided)
- For retrospective simulations: consistency with known outcomes
- Biological plausibility and evidence strength
Return JSON only: {"hypothesis": "...", "confidence": 0.85, "reason": "one sentence"}."""


# ---------------------------------------------------------------------------
# Tiered aggregation
# ---------------------------------------------------------------------------


def _summarise_chunk(llm: Any, reports_chunk: list[dict], task_name_prefix: str) -> str:
    """Summarise one chunk of reports into one short summary (tier-1)."""
    summaries = [
        {
            "agent": r.get("agent_id"),
            "findings": (r.get("findings") or "")[:200],
            "cures": r.get("cure_solutions", [])[:2],
            "ideas": r.get("new_ideas", [])[:2],
        }
        for r in reports_chunk[:15]
    ]
    try:
        prompt = f"Agent report chunk:\n{json.dumps(summaries, indent=2)}\nSynthesize into one short paragraph."
        resp = llm.complete(
            prompt=prompt,
            system=TIER1_AGGREGATE_SYSTEM,
            max_tokens=512,
            task_name=f"{task_name_prefix}_tier1",
            simulation_id="general",
            disease="aging",
            expect_json=True,
        )
        parsed = strip_and_parse_llm_json(resp)
        return str(parsed.get("summary", resp.strip()))[:800]
    except Exception as e:
        logger.warning("Tier-1 summarisation failed: %s", e)
        return f"Chunk of {len(reports_chunk)} reports; cures/ideas summarised elsewhere."


def aggregate_reports_tiered(reports: list[dict], group_size: int = 10) -> GeneralTaskResult:
    """Tiered summarisation: summarise in groups then meta-summarise to avoid context blow-up."""
    if not reports:
        return _empty_aggregate_result("aggregate_reports_tiered")

    all_cures, all_ideas, all_improvements = _collect_all(reports)
    chunks = [reports[i : i + group_size] for i in range(0, len(reports), group_size)]
    llm = _get_llm()
    tier1_summaries = [_summarise_chunk(llm, chunk, f"aggregate_tier1_{i}") for i, chunk in enumerate(chunks)]

    try:
        prompt = f"Tier-1 summaries (each from a group of agent reports):\n{json.dumps(tier1_summaries, indent=2)}\nSynthesize as instructed."
        parsed = _llm_json_call(AGGREGATE_SYSTEM, prompt, "aggregate_reports_tier2")
        summary = parsed.get("summary", "")
        top_progress = parsed.get("top_progress", [])
        cure_highlights = parsed.get("cure_highlights", [])
        recurring_issues = parsed.get("recurring_issues", [])
    except Exception as e:
        logger.warning("Tier-2 aggregate failed: %s", e)
        summary = f"Aggregated {len(reports)} reports (tiered); cures: {len(all_cures)}, ideas: {len(all_ideas)}"
        top_progress, cure_highlights, recurring_issues = [], all_cures[:5], []

    return GeneralTaskResult(
        name="aggregate_reports_tiered",
        success=True,
        output=summary,
        data={
            "summary": summary,
            "cure_solutions": all_cures,
            "new_ideas": all_ideas,
            "improvements": all_improvements,
            "top_progress": top_progress,
            "cure_highlights": cure_highlights,
            "recurring_issues": recurring_issues,
        },
    )


# ---------------------------------------------------------------------------
# Simple (non-tiered) aggregation
# ---------------------------------------------------------------------------


def aggregate_reports(reports: list[dict]) -> GeneralTaskResult:
    """Use LLM to summarise all agent reports; extract trends and cure highlights."""
    if not reports:
        return _empty_aggregate_result("aggregate_reports")

    all_cures, all_ideas, all_improvements = _collect_all(reports)
    summaries = [
        {
            "agent": r.get("agent_id"),
            "findings": (r.get("findings") or "")[:300],
            "cures": r.get("cure_solutions", [])[:3],
            "ideas": r.get("new_ideas", [])[:2],
        }
        for r in reports[:50]
    ]
    try:
        prompt = f"Agent report summaries:\n{json.dumps(summaries, indent=2)}\nSynthesize as instructed."
        parsed = _llm_json_call(AGGREGATE_SYSTEM, prompt, "aggregate_reports")
        summary = parsed.get("summary", "")
        top_progress = parsed.get("top_progress", [])
        cure_highlights = parsed.get("cure_highlights", [])
        recurring_issues = parsed.get("recurring_issues", [])
    except Exception as e:
        logger.warning("LLM aggregate failed: %s", e)
        summary = f"Aggregated {len(reports)} reports; cures: {len(all_cures)}, ideas: {len(all_ideas)}"
        top_progress, cure_highlights, recurring_issues = [], all_cures[:5], []

    return GeneralTaskResult(
        name="aggregate_reports",
        success=True,
        output=summary,
        data={
            "summary": summary,
            "cure_solutions": all_cures,
            "new_ideas": all_ideas,
            "improvements": all_improvements,
            "top_progress": top_progress,
            "cure_highlights": cure_highlights,
            "recurring_issues": recurring_issues,
        },
    )


# ---------------------------------------------------------------------------
# Clinical trial search
# ---------------------------------------------------------------------------


def search_clinical_trial_data(query: str) -> GeneralTaskResult:
    """Search ClinicalTrials.gov and PubMed for real data."""
    results: list[dict] = []
    try:
        from ..external_apis import ClinicalTrialsGovClient, PubMedClient
        from ..settings import get_settings

        s = get_settings()
        if s.external_apis.clinical_trials_gov.enabled:
            ct = ClinicalTrialsGovClient(
                base_url=s.external_apis.clinical_trials_gov.base_url,
                timeout_seconds=s.external_apis.clinical_trials_gov.timeout_seconds,
                max_retries=s.external_apis.clinical_trials_gov.max_retries,
            )
            results.extend(ct.search(condition=query, count=10))
        if s.external_apis.pubmed.enabled:
            pm = PubMedClient(
                base_url=s.external_apis.pubmed.base_url,
                timeout_seconds=s.external_apis.pubmed.timeout_seconds,
                max_retries=s.external_apis.pubmed.max_retries,
                api_key_env=s.external_apis.pubmed.api_key_env,
                tool=s.external_apis.pubmed.tool,
                email=s.external_apis.pubmed.email,
                requests_per_second=s.external_apis.pubmed.requests_per_second,
                backoff_min_seconds=s.external_apis.pubmed.backoff_min_seconds,
                backoff_max_seconds=s.external_apis.pubmed.backoff_max_seconds,
                cache_ttl_seconds=s.external_apis.pubmed.cache_ttl_seconds,
                cache_max_entries=s.external_apis.pubmed.cache_max_entries,
            )
            results.extend(pm.search(term=query, max_results=5))
    except Exception as e:
        logger.warning("Clinical search failed: %s", e)
    return GeneralTaskResult(
        name="search_clinical_trial_data",
        success=True,
        output=f"Searched '{query}': {len(results)} results",
        data={"query": query, "results": results},
    )


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------


def _parse_jsonl(text: str) -> list[dict]:
    """Parse JSONL or single-JSON from LLM response."""
    payloads: list[dict] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        try:
            payloads.append(json.loads(line))
        except json.JSONDecodeError:
            try:
                payloads.append(json.loads(text))
                break
            except json.JSONDecodeError:
                pass
    return payloads


def generate_synthetic_data(spec: dict[str, Any]) -> GeneralTaskResult:
    """Generate synthetic simulation payload using LLM when real data is insufficient."""
    disease = spec.get("disease", "aging")
    phase = spec.get("phase", 2)
    n = spec.get("n", 1)
    fallback = [{"phase": phase, "intervention": "synthetic", "outcome_measures": ["primary"], "enrollment": 100}]
    try:
        llm = _get_llm()
        prompt = f"Generate {n} plausible clinical trial simulation(s) for disease: {disease}, phase: {phase}. Return one JSON object per line (each line valid JSON)."
        resp = llm.complete(
            prompt=prompt,
            system=SYNTHETIC_SYSTEM,
            max_tokens=1500,
            task_name="generate_synthetic_data",
            simulation_id="general",
            disease=disease,
        )
        payloads = _parse_jsonl(resp.strip()) or fallback
    except Exception as e:
        logger.warning("Synthetic data generation failed: %s", e)
        payloads = fallback
    return GeneralTaskResult(
        name="generate_synthetic_data",
        success=True,
        output=f"Generated {len(payloads)} synthetic payload(s)",
        data={"spec": spec, "generated": True, "payloads": payloads},
    )


# ---------------------------------------------------------------------------
# Decide new agents
# ---------------------------------------------------------------------------


def decide_new_agents(
    reports: list[dict],
    current_count: int,
    max_cap: Optional[int] = None,
    knowledge: Optional[Any] = None,
) -> GeneralTaskResult:
    """Decide whether to add new agents; max_cap None = unlimited."""
    if max_cap is not None and current_count >= max_cap:
        return GeneralTaskResult(
            name="decide_new_agents",
            success=True,
            output=f"At cap ({current_count}); not adding agents",
            data={"current_count": current_count, "recommend_new": False},
        )
    summaries = [
        {"cures": r.get("cure_solutions"), "ideas": r.get("new_ideas"), "disease": r.get("raw", {}).get("disease")}
        for r in reports[:30]
    ]
    try:
        cap_str = str(max_cap) if max_cap is not None else "unlimited"
        prompt = (
            f"Current agent count: {current_count}, max cap: {cap_str}. "
            f"Recent report summaries: {json.dumps(summaries)}\n"
            f"Should we add a new simulation agent? If yes, provide description for the new simulation."
        )
        parsed = _llm_json_call(DECIDE_SYSTEM, prompt, "decide_new_agents", max_tokens=512)
        recommend = parsed.get("recommend_new", False)
        reason = parsed.get("reason", "")
        description = parsed.get("description") or {}
    except Exception as e:
        logger.warning("LLM decide_new_agents failed: %s", e)
        recommend, reason, description = False, "LLM unavailable", {}

    return GeneralTaskResult(
        name="decide_new_agents",
        success=True,
        output=f"Current: {current_count}. Recommend new: {recommend}. Reason: {reason}",
        data={"current_count": current_count, "recommend_new": recommend, "reason": reason, "description": description},
    )


# ---------------------------------------------------------------------------
# Cure confidence
# ---------------------------------------------------------------------------


def evaluate_cure_confidence(
    cure_solutions: list[str],
    reports: list[dict],
    retrospective_count: int,
    use_llm: bool = False,
    retrieved_context: str = "",
) -> list[tuple[str, float]]:
    """Assign confidence: heuristic (default) or LLM-based evaluation using retrieved literature."""
    if use_llm and cure_solutions:
        return _evaluate_cure_confidence_llm(cure_solutions, reports, retrieved_context)
    return _evaluate_cure_confidence_heuristic(cure_solutions, reports)


def _evaluate_cure_confidence_heuristic(
    cure_solutions: list[str],
    reports: list[dict],
) -> list[tuple[str, float]]:
    """Heuristic scoring: 0.5 base; +0.1 per supporting report; cap 0.95."""
    scored: list[tuple[str, float]] = []
    for c in cure_solutions:
        if not c or not c.strip():
            continue
        support = sum(1 for r in reports if c in (r.get("findings") or "") or c in (r.get("cure_solutions") or []))
        confidence = min(0.95, 0.5 + support * 0.1)
        scored.append((c, round(confidence, 2)))
    return scored


def _evaluate_cure_confidence_llm(
    cure_solutions: list[str],
    reports: list[dict],
    retrieved_context: str,
) -> list[tuple[str, float]]:
    """Use LLM to score each hypothesis plausibility given retrieved context."""
    scored: list[tuple[str, float]] = []
    try:
        llm = _get_llm()
        for c in cure_solutions[:10]:
            if not c or not c.strip():
                continue
            prompt = (
                f"Hypothesis: {c}\n"
                f"Retrieved literature:\n{retrieved_context[:3000]}\n"
                f"Retrospective reports count: {len(reports)}. Score plausibility 0.0-1.0."
            )
            resp = llm.complete(
                prompt=prompt,
                system=CURE_CONFIDENCE_LLM_SYSTEM,
                max_tokens=256,
                task_name="cure_confidence",
                simulation_id="general",
                disease="aging",
                expect_json=True,
            )
            parsed = strip_and_parse_llm_json(resp)
            conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
            scored.append((c, round(conf, 2)))
    except Exception as e:
        logger.warning("LLM cure confidence failed: %s; falling back to heuristic", e)
        return _evaluate_cure_confidence_heuristic(cure_solutions, reports)
    return scored


def should_emit_cure_finding(scored: list[tuple[str, float]], threshold: float) -> list[tuple[str, float]]:
    """Return list of (cure, confidence) that exceed threshold."""
    return [(c, conf) for c, conf in scored if conf >= threshold]
