"""Shared pytest fixtures: mock LLM, settings, sample simulations, temp dirs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def mock_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force mock LLM in tests unless a real key is set."""
    if not os.environ.get("OPENAI_API_KEY"):
        monkeypatch.setenv("LLM_PROVIDER", "mock")


@pytest.fixture(autouse=True)
def reset_global_circuit_breaker() -> None:
    """Reset the global circuit breaker registry so tests don't poison each other."""
    import src.llm.client as llm_mod

    llm_mod._circuit_breaker_registry = None


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """A temporary data directory for memory, knowledge, etc."""
    d = tmp_path / "data"
    d.mkdir()
    return d


@pytest.fixture
def mock_settings(tmp_data_dir: Path) -> Any:
    """Return a Settings instance pointing at temporary paths."""
    from src.settings import Settings

    return Settings(
        llm={"provider": "mock", "use_cache": False},
        memory={"path": str(tmp_data_dir / "memory"), "general_knowledge_path": str(tmp_data_dir / "knowledge.json")},
        metrics={"enabled": False, "health_port": 0},
        deployment={"llm_startup_self_test": False},
        general_agent={"poll_interval_seconds": 1, "cure_confidence_threshold": 0.5},
        simulation_agent={"poll_interval_seconds": 1},
    )


@pytest.fixture
def sample_simulation() -> Any:
    """A reusable Simulation dataclass instance."""
    from src.data.schemas import Simulation, SimulationType

    return Simulation(
        id="test_sim_001",
        type=SimulationType.RETROSPECTIVE,
        disease_or_focus="aging",
        payload={
            "phase": 2,
            "intervention": "metformin",
            "outcome_measures": ["primary_endpoint", "secondary"],
            "enrollment": 100,
        },
        metadata={},
        results_known=True,
    )


@pytest.fixture
def sample_simulation_payload() -> dict[str, Any]:
    """Raw dict simulation payload for schema-level tests."""
    return {
        "id": "test_001",
        "type": "retrospective",
        "disease_or_focus": "aging",
        "payload": {
            "phase": 2,
            "intervention": "metformin",
            "outcome_measures": ["primary_endpoint", "secondary"],
            "enrollment": 100,
        },
        "metadata": {},
        "results_known": True,
    }


@pytest.fixture
def sample_reports() -> list[dict[str, Any]]:
    """A small list of mock agent-report dicts for aggregation tests."""
    return [
        {
            "agent_id": "agent_000",
            "simulation_id": "sim_000",
            "task": "full_cycle",
            "findings": "Found potential metformin benefit",
            "improvements": ["Add biomarker endpoint"],
            "new_data_found": [],
            "cure_solutions": ["Metformin + rapamycin combination"],
            "new_ideas": ["Biomarker-driven subpopulation"],
            "status": "success",
            "raw": {"disease": "aging", "results_known": True},
        },
        {
            "agent_id": "agent_001",
            "simulation_id": "sim_001",
            "task": "full_cycle",
            "findings": "Senolytic therapy shows promise",
            "improvements": ["Larger enrollment"],
            "new_data_found": [],
            "cure_solutions": ["Dasatinib + quercetin senolytic"],
            "new_ideas": ["Adaptive trial design"],
            "status": "success",
            "raw": {"disease": "aging", "results_known": False},
        },
    ]
