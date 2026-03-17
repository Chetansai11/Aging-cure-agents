"""Tests for GeneralAgent: report filtering, cure confidence, agent stats."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_PROVIDER", "mock")

from src.general_agent.agent import GeneralAgent
from src.general_agent.tasks import (
    evaluate_cure_confidence,
    should_emit_cure_finding,
)
from src.orchestration.messaging import Message, MessageType


class TestEvaluateCureConfidence:
    def test_heuristic_base_confidence(self):
        scored = evaluate_cure_confidence(["senolytic therapy"], [], 0)
        assert len(scored) == 1
        assert scored[0][0] == "senolytic therapy"
        assert scored[0][1] == 0.5

    def test_heuristic_support_boost(self):
        reports = [
            {"findings": "senolytic therapy works", "cure_solutions": ["senolytic therapy"]},
            {"findings": "senolytic therapy confirmed", "cure_solutions": ["senolytic therapy"]},
        ]
        scored = evaluate_cure_confidence(["senolytic therapy"], reports, 2)
        assert scored[0][1] == 0.7

    def test_heuristic_cap_at_095(self):
        reports = [{"cure_solutions": ["x"]} for _ in range(20)]
        scored = evaluate_cure_confidence(["x"], reports, 20)
        assert scored[0][1] <= 0.95

    def test_empty_cure_filtered(self):
        scored = evaluate_cure_confidence(["", "  ", "real cure"], [], 0)
        assert len(scored) == 1
        assert scored[0][0] == "real cure"


class TestShouldEmitCureFinding:
    def test_above_threshold(self):
        scored = [("cure-A", 0.8), ("cure-B", 0.6)]
        emitted = should_emit_cure_finding(scored, 0.75)
        assert len(emitted) == 1
        assert emitted[0][0] == "cure-A"

    def test_none_above_threshold(self):
        scored = [("cure-A", 0.3)]
        emitted = should_emit_cure_finding(scored, 0.75)
        assert len(emitted) == 0

    def test_all_above_threshold(self):
        scored = [("a", 0.9), ("b", 0.85)]
        emitted = should_emit_cure_finding(scored, 0.8)
        assert len(emitted) == 2


class TestGeneralAgentReportFiltering:
    def _make_agent(self, tmp_path):
        agent = GeneralAgent(
            poll_interval_seconds=9999,
            cure_confidence_threshold=0.75,
            knowledge_path=tmp_path / "knowledge.json",
        )
        hub_mock = MagicMock()
        hub_mock.get_agent_count.return_value = 1
        hub_mock.message_hub = MagicMock()
        agent.set_hub(hub_mock)
        return agent

    def test_failed_reports_excluded_from_aggregation(self, tmp_path):
        agent = self._make_agent(tmp_path)
        good = Message(
            type=MessageType.AGENT_REPORT,
            source_id="sim-1",
            target_id=None,
            payload={
                "agent_id": "sim-1",
                "status": "success",
                "findings": "good data",
                "cure_solutions": [],
            },
        )
        bad = Message(
            type=MessageType.AGENT_REPORT,
            source_id="sim-2",
            target_id=None,
            payload={
                "agent_id": "sim-2",
                "status": "failed",
                "error_traceback": "some traceback",
                "findings": "",
                "cure_solutions": [],
            },
        )
        agent.receive_message(good)
        agent.receive_message(bad)
        agent._process_inbox()

        assert len(agent._aggregated_reports) == 2

        with patch("src.general_agent.agent.aggregate_reports") as mock_agg:
            mock_agg.return_value = MagicMock(
                output="aggregated",
                data={"top_progress": [], "new_ideas": [], "cure_solutions": []},
            )
            agent._run_general_cycle()
            args = mock_agg.call_args[0][0]
            statuses = [r.get("status") for r in args]
            assert "failed" not in statuses

    def test_all_failed_skips_aggregation(self, tmp_path):
        agent = self._make_agent(tmp_path)
        bad = Message(
            type=MessageType.AGENT_REPORT,
            source_id="sim-1",
            target_id=None,
            payload={"agent_id": "sim-1", "status": "failed"},
        )
        agent.receive_message(bad)
        agent._process_inbox()

        with patch("src.general_agent.agent.aggregate_reports") as mock_agg:
            agent._run_general_cycle()
            mock_agg.assert_not_called()

    def test_agent_stats_track_failures(self, tmp_path):
        agent = self._make_agent(tmp_path)
        agent.receive_message(
            Message(
                type=MessageType.AGENT_REPORT,
                source_id="sim-1",
                target_id=None,
                payload={"agent_id": "sim-1", "status": "failed"},
            )
        )
        agent.receive_message(
            Message(
                type=MessageType.AGENT_REPORT,
                source_id="sim-1",
                target_id=None,
                payload={
                    "agent_id": "sim-1",
                    "status": "success",
                    "findings": "ok",
                    "cure_solutions": ["c1"],
                },
            )
        )
        agent._process_inbox()

        with patch("src.general_agent.agent.aggregate_reports") as mock_agg:
            mock_agg.return_value = MagicMock(
                output="ok",
                data={"top_progress": [], "new_ideas": [], "cure_solutions": ["c1"]},
            )
            agent._run_general_cycle()

        stats = agent._agent_stats.get("sim-1", {})
        assert stats.get("total_cycles") == 2
        assert stats.get("failed_cycles") == 1
        assert stats.get("total_cure_hypotheses") == 1
