"""
End-to-end integration test: full AgentSystem lifecycle with mock LLM.
Validates the refactored AgentSystem class from init through cycles to shutdown.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.main import AgentSystem, _shutdown_event
from src.settings import Settings


@pytest.fixture(autouse=True)
def reset_shutdown_event():
    _shutdown_event.clear()
    yield
    _shutdown_event.set()


@pytest.fixture
def e2e_settings(tmp_path: Path) -> Settings:
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir()
    return Settings(
        llm={"provider": "mock", "use_cache": False},
        memory={"path": str(mem_dir), "general_knowledge_path": str(tmp_path / "knowledge.json")},
        metrics={"enabled": False, "health_port": 0},
        deployment={"llm_startup_self_test": False, "graceful_shutdown_timeout_seconds": 1},
        general_agent={"poll_interval_seconds": 1, "cure_confidence_threshold": 0.5, "max_agents_cap": 10},
        simulation_agent={"poll_interval_seconds": 1},
        system={"max_simulations": 2},
    )


def test_e2e_agent_system_lifecycle(e2e_settings: Settings, tmp_path: Path):
    """Full lifecycle: init -> start -> run a few cycles -> shutdown."""
    system = AgentSystem(
        settings=e2e_settings,
        base_path=tmp_path,
        max_agents=2,
        use_placeholder_if_empty=True,
    )

    system.init_agents()
    assert system.general_agent is not None
    assert len(system.agents) == 2
    assert system.hub is not None
    assert system.hub.get_agent_count() == 2

    system.start_system()
    time.sleep(3)

    system.shutdown()
    assert _shutdown_event.is_set()


def test_e2e_agents_are_alive_during_run(e2e_settings: Settings, tmp_path: Path):
    """Verify agents are alive while system is running and stopped after shutdown."""
    system = AgentSystem(
        settings=e2e_settings,
        base_path=tmp_path,
        max_agents=2,
        use_placeholder_if_empty=True,
    )

    system.init_agents()
    system.start_system()
    time.sleep(1)

    alive = [a for a in system.agents if a.is_alive()]
    assert len(alive) >= 1, "At least one agent should be alive during run"

    system.shutdown()
    time.sleep(1)

    alive_after = [a for a in system.agents if a.is_alive()]
    assert len(alive_after) == 0, "All agents should be stopped after shutdown"


def test_e2e_system_does_not_crash_on_full_run(e2e_settings: Settings, tmp_path: Path):
    """Verify the system runs for several seconds without uncaught exceptions."""
    system = AgentSystem(
        settings=e2e_settings,
        base_path=tmp_path,
        max_agents=2,
        use_placeholder_if_empty=True,
    )

    system.init_agents()
    system.start_system()
    time.sleep(5)
    system.shutdown()

    assert system.general_agent is not None
    for agent in system.agents:
        assert not agent.is_alive()
