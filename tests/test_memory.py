"""Tests for memory: AgentMemory persistence, GeneralKnowledge add/save/load."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LLM_PROVIDER", "mock")

from src.memory.agent_memory import AgentMemory
from src.memory.general_knowledge import GeneralKnowledge


class TestAgentMemory:
    def test_add_report(self):
        mem = AgentMemory(agent_id="test-1")
        mem.add_report(
            {
                "findings": "found something",
                "cure_solutions": ["cure-A"],
                "new_ideas": ["idea-1"],
                "improvements": ["imp-1"],
            }
        )
        assert len(mem.get_recent_reports()) == 1
        assert "cure-A" in mem._cure_solutions
        assert "idea-1" in mem._new_ideas
        assert "imp-1" in mem._improvements

    def test_max_history_enforced(self):
        mem = AgentMemory(agent_id="test-2", max_history=3)
        for i in range(5):
            mem.add_report({"findings": f"report-{i}"})
        assert len(mem.get_recent_reports(10)) == 3

    def test_dedup_cure_solutions(self):
        mem = AgentMemory(agent_id="test-3")
        mem.add_report({"cure_solutions": ["A", "B"]})
        mem.add_report({"cure_solutions": ["B", "C"]})
        assert mem._cure_solutions == ["A", "B", "C"]

    def test_context_summary_empty(self):
        mem = AgentMemory(agent_id="test-4")
        assert mem.get_context_summary() == "No prior history."

    def test_context_summary_with_data(self):
        mem = AgentMemory(agent_id="test-5")
        mem.add_report({"cure_solutions": ["telomere extension"], "new_ideas": ["senolytics"]})
        summary = mem.get_context_summary()
        assert "telomere extension" in summary
        assert "senolytics" in summary

    def test_persistence_round_trip(self, tmp_path):
        path = tmp_path / "mem.json"
        mem = AgentMemory(agent_id="persist-test", persist_path=path)
        mem.add_report({"findings": "f1", "cure_solutions": ["c1"]})
        assert path.exists()

        mem2 = AgentMemory(agent_id="persist-test", persist_path=path)
        assert len(mem2.get_recent_reports()) == 1
        assert "c1" in mem2._cure_solutions

    def test_no_persist_if_path_none(self):
        mem = AgentMemory(agent_id="no-persist")
        mem.add_report({"findings": "x"})
        mem.save()


class TestGeneralKnowledge:
    def test_add_cure_finding(self):
        gk = GeneralKnowledge()
        gk.add_cure_finding("rapamycin", 0.82, "test-agent")
        assert len(gk.cures) == 1
        assert gk.cures[0]["intervention"] == "rapamycin"
        assert gk.cures[0]["confidence"] == 0.82

    def test_add_idea(self):
        gk = GeneralKnowledge()
        gk.add_idea("combine senolytics", "aging", "sim-1")
        assert len(gk.ideas) == 1
        assert gk.ideas[0]["idea"] == "combine senolytics"

    def test_record_simulation(self):
        gk = GeneralKnowledge()
        gk.record_simulation("sim-001", "aging", "agent-1")
        assert len(gk.simulations_index) == 1

    def test_add_trend(self):
        gk = GeneralKnowledge()
        gk.add_trend("telomere_length", "progress", 0.9)
        assert len(gk.trends) == 1
        assert gk.trends[0]["value"] == 0.9

    def test_persistence_round_trip(self, tmp_path):
        path = tmp_path / "knowledge.json"
        gk = GeneralKnowledge(path=path)
        gk.add_cure_finding("metformin", 0.7, "agent-2")
        gk.add_idea("idea-x", "aging", "agent-3")
        assert path.exists()

        gk2 = GeneralKnowledge(path=path)
        assert len(gk2.cures) == 1
        assert gk2.cures[0]["intervention"] == "metformin"
        assert len(gk2.ideas) == 1
