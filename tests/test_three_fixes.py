"""
Integration tests for the three stability fixes:
1. LLM JSON 3-stage fallback + safe defaults + raw failure logging
2. Global rate limiter (concurrency, per-minute, priority)
3. Notebook error handling: FAILED status, exclusion from summaries
"""

import json
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_PROVIDER", "mock")


# ======================================================================
# FIX 1: LLM JSON fallback + safe defaults + raw failure logging
# ======================================================================


def test_normalize_valid_json():
    from src.llm.client import _normalize_json_text

    assert json.loads(_normalize_json_text('{"ok": true}')) == {"ok": True}


def test_normalize_strips_markdown_fences():
    from src.llm.client import _normalize_json_text

    fenced = '```json\n{"valid": true, "issues": []}\n```'
    assert json.loads(_normalize_json_text(fenced))["valid"] is True


def test_normalize_truncated_json_raises():
    from src.llm.client import LLMError, _normalize_json_text

    try:
        _normalize_json_text('{"recommend_new":')
        assert False, "Should have raised LLMError"
    except LLMError:
        pass


def test_safe_defaults_for_all_known_tasks():
    from src.llm.client import _safe_default_for_task

    tasks = [
        "verify_sim",
        "improve_current",
        "find_cure_solution",
        "propose_ideas",
        "decide_new_agents",
        "aggregate_reports",
        "tier1_chunk_0",
        "synthetic_design",
        "cure_confidence",
    ]
    for task in tasks:
        safe = _safe_default_for_task(task)
        assert safe is not None, f"No safe default for {task}"
        parsed = json.loads(safe)
        assert isinstance(parsed, dict), f"Safe default for {task} is not a dict"


def test_safe_default_decide_is_conservative():
    from src.llm.client import _safe_default_for_task

    parsed = json.loads(_safe_default_for_task("decide_new_agents"))
    assert parsed["recommend_new"] is False


def test_safe_default_cure_is_empty():
    from src.llm.client import _safe_default_for_task

    parsed = json.loads(_safe_default_for_task("find_cure_solution"))
    assert parsed["solutions"] == []


def test_raw_failure_logger_writes_file():
    from src.llm.client import _log_raw_failure

    _log_raw_failure("test_task", "sim_test", "broken garbage", "test error")
    assert Path("logs/llm_raw_failures.log").exists()


def test_mock_llm_verify_returns_valid_json():
    from src.llm.client import LLMClient

    client = LLMClient(provider="mock", use_cache=False)
    result = client.complete(
        prompt="Test with issues and valid",
        system="Return JSON with valid and issues",
        task_name="verify_simulation",
        simulation_id="test",
        disease="aging",
        expect_json=True,
    )
    parsed = json.loads(result)
    assert "valid" in parsed


def test_mock_llm_decide_returns_valid_json():
    from src.llm.client import LLMClient

    client = LLMClient(provider="mock", use_cache=False)
    result = client.complete(
        prompt="recommend_new description test",
        system="Return JSON",
        task_name="decide_new_agents",
        simulation_id="test",
        disease="aging",
        expect_json=True,
    )
    parsed = json.loads(result)
    assert "recommend_new" in parsed


# ======================================================================
# FIX 2: Rate limiter
# ======================================================================


def test_priority_mapping():
    from src.llm.client import LLMRateLimiter

    assert LLMRateLimiter.priority_for_task("verify_simulation") == LLMRateLimiter.PRIORITY_CORE
    assert LLMRateLimiter.priority_for_task("improve_current") == LLMRateLimiter.PRIORITY_CORE
    assert LLMRateLimiter.priority_for_task("find_cure_solution") == LLMRateLimiter.PRIORITY_CORE
    assert LLMRateLimiter.priority_for_task("propose_ideas") == LLMRateLimiter.PRIORITY_CORE
    assert LLMRateLimiter.priority_for_task("decide_new_agents") == LLMRateLimiter.PRIORITY_LOW
    assert LLMRateLimiter.priority_for_task("synthetic_design_run") == LLMRateLimiter.PRIORITY_LOW
    assert LLMRateLimiter.priority_for_task("aggregate_reports") == LLMRateLimiter.PRIORITY_NORMAL


def test_acquire_release():
    from src.llm.client import LLMRateLimiter

    rl = LLMRateLimiter(max_concurrent=2, max_per_minute=100)
    assert rl.acquire(timeout=5.0) is True
    assert rl.acquire(timeout=5.0) is True
    rl.release()
    rl.release()


def test_concurrency_cap_blocks():
    from src.llm.client import LLMRateLimiter

    rl = LLMRateLimiter(max_concurrent=1, max_per_minute=100)
    assert rl.acquire(timeout=2.0) is True
    result_holder = [None]

    def try_acquire():
        result_holder[0] = rl.acquire(timeout=1.5)

    t = threading.Thread(target=try_acquire)
    t.start()
    t.join(timeout=4.0)
    assert result_holder[0] is False, f"Expected False, got {result_holder[0]}"
    rl.release()


def test_per_minute_limit():
    from src.llm.client import LLMRateLimiter

    rl = LLMRateLimiter(max_concurrent=100, max_per_minute=3)
    for _ in range(3):
        assert rl.acquire(timeout=2.0) is True
        rl.release()
    # 4th within same minute should fail
    assert rl.acquire(timeout=2.0) is False


def test_global_singleton():
    from src.llm.client import get_global_rate_limiter

    g1 = get_global_rate_limiter()
    g2 = get_global_rate_limiter()
    assert g1 is g2


# ======================================================================
# FIX 3: Notebook error handling + FAILED status isolation
# ======================================================================


def test_report_status_enum():
    from src.data.schemas import ReportStatus

    assert ReportStatus.SUCCESS.value == "success"
    assert ReportStatus.FAILED.value == "failed"
    assert ReportStatus.PARTIAL.value == "partial"


def test_agent_report_failed_status():
    from src.data.schemas import AgentReport, ReportStatus

    report = AgentReport(
        agent_id="agent_001",
        simulation_id="sim_001",
        task="notebook_run",
        findings="[FAILED]",
        improvements=[],
        new_data_found=[],
        cure_solutions=[],
        new_ideas=[],
        timestamp="2026-03-01T00:00:00",
        status=ReportStatus.FAILED,
        error_traceback="NameError: name 'accuracy' is not defined",
    )
    assert report.is_failed is True
    d = report.to_dict()
    assert d["status"] == "failed"
    assert d["error_traceback"] is not None


def test_agent_report_default_success():
    from src.data.schemas import AgentReport

    report = AgentReport(
        agent_id="agent_002",
        simulation_id="sim_002",
        task="full_cycle",
        findings="Good",
        improvements=[],
        new_data_found=[],
        cure_solutions=["Cure X"],
        new_ideas=["Idea"],
        timestamp="now",
    )
    assert report.is_failed is False
    assert report.to_dict()["status"] == "success"


def test_report_filtering_logic():
    from src.data.schemas import AgentReport, ReportStatus

    good = AgentReport(
        agent_id="a1",
        simulation_id="s1",
        task="t",
        findings="ok",
        improvements=[],
        new_data_found=[],
        cure_solutions=["C"],
        new_ideas=["I"],
        timestamp="now",
    ).to_dict()
    bad = AgentReport(
        agent_id="a2",
        simulation_id="s2",
        task="t",
        findings="fail",
        improvements=[],
        new_data_found=[],
        cure_solutions=[],
        new_ideas=[],
        timestamp="now",
        status=ReportStatus.FAILED,
        error_traceback="err",
    ).to_dict()

    all_reports = [good, bad, good.copy()]
    good_reports = [r for r in all_reports if r.get("status", "success") != "failed"]
    failed_reports = [r for r in all_reports if r.get("status", "success") == "failed"]
    assert len(good_reports) == 2
    assert len(failed_reports) == 1
    assert failed_reports[0]["agent_id"] == "a2"


def test_failed_report_has_empty_cures():
    from src.data.schemas import AgentReport, ReportStatus

    report = AgentReport(
        agent_id="a",
        simulation_id="s",
        task="t",
        findings="fail",
        improvements=[],
        new_data_found=[],
        cure_solutions=[],
        new_ideas=[],
        timestamp="now",
        status=ReportStatus.FAILED,
    )
    d = report.to_dict()
    assert d["cure_solutions"] == []
    assert d["new_ideas"] == []
