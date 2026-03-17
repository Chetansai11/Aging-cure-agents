"""
Tests for AgentSystem lifecycle: init_agents, start_system, shutdown.
Validates the refactored main.py entry point is testable.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.main import AgentSystem, _shutdown_event, create_placeholder_simulations
from src.settings import Settings


@pytest.fixture(autouse=True)
def reset_shutdown_event():
    """Ensure shutdown event is cleared between tests."""
    _shutdown_event.clear()
    yield
    _shutdown_event.set()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    return Settings(
        llm={"provider": "mock", "use_cache": False},
        memory={"path": str(mem_dir), "general_knowledge_path": str(tmp_path / "knowledge.json")},
        metrics={"enabled": False, "health_port": 0},
        deployment={"llm_startup_self_test": False, "graceful_shutdown_timeout_seconds": 1},
        general_agent={"poll_interval_seconds": 1, "cure_confidence_threshold": 0.9, "max_agents_cap": 5},
        simulation_agent={"poll_interval_seconds": 1},
        system={"max_simulations": 3},
    )


class TestCreatePlaceholderSimulations:
    def test_creates_correct_count(self):
        sims = create_placeholder_simulations(5)
        assert len(sims) == 5

    def test_ids_are_unique(self):
        sims = create_placeholder_simulations(10)
        ids = [s.id for s in sims]
        assert len(ids) == len(set(ids))

    def test_mixed_types(self):
        sims = create_placeholder_simulations(52)
        retro = [s for s in sims if s.results_known]
        blinded = [s for s in sims if not s.results_known]
        assert len(retro) == 29
        assert len(blinded) == 23


class TestAgentSystemInit:
    def test_init_agents_creates_agents(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path, use_placeholder_if_empty=True)
        system.init_agents()

        assert system.general_agent is not None
        assert system.hub is not None
        assert len(system.agents) == 3
        assert len(system.agent_registry) == 3

    def test_init_agents_respects_max_agents(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path, max_agents=2, use_placeholder_if_empty=True)
        system.init_agents()
        assert len(system.agents) == 2

    def test_init_agents_no_placeholder_no_sims_exits_early(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path, use_placeholder_if_empty=False)
        system.init_agents()
        assert system.general_agent is None
        assert len(system.agents) == 0


class TestAgentSystemLifecycle:
    def test_start_and_shutdown(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path, max_agents=1, use_placeholder_if_empty=True)
        system.init_agents()
        system.start_system()

        assert system.general_agent is not None
        time.sleep(0.5)

        system.shutdown()
        assert _shutdown_event.is_set()

    def test_shutdown_without_init_does_not_crash(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path)
        system.shutdown()

    def test_start_without_init_logs_error(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path)
        system.start_system()
        assert system.general_agent is None

    def test_setup_health_with_disabled_metrics(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path, max_agents=1, use_placeholder_if_empty=True)
        system.init_agents()
        system.setup_health()


class TestAgentSystemAgentManagement:
    def test_on_agent_retire(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path, max_agents=2, use_placeholder_if_empty=True)
        system.init_agents()

        initial_count = len(system.agents)
        agent_id = system.agents[0].agent_id
        system._on_agent_retire(agent_id)
        assert len(system.agents) == initial_count - 1
        assert agent_id not in system.agent_registry

    def test_on_agent_retire_nonexistent(self, test_settings: Settings, tmp_path: Path):
        system = AgentSystem(settings=test_settings, base_path=tmp_path, max_agents=1, use_placeholder_if_empty=True)
        system.init_agents()
        system._on_agent_retire("nonexistent_agent")
        assert len(system.agents) == 1
