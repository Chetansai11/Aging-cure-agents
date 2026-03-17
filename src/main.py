"""
Entry point: build General Agent + N Simulation Agents, link via hub.
Supports dynamic agent creation, graceful shutdown, and full config from settings.
Run: python -m src.main
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from src.data import (
    Simulation,
    create_simulation_from_description,
    load_all_simulations,
)
from src.data.schemas import SimulationType
from src.general_agent import GeneralAgent
from src.orchestration import OrchestrationHub
from src.plugins.agent_loader import load_agent_class, load_agent_factory
from src.scaling import AgentCreationQueue, ResourceController
from src.settings import Settings, get_settings
from src.simulation_agent import SimulationAgent
from src.simulation_agent.notebook_agent import NotebookSimulationAgent
from src.utils import setup_logging

logger = logging.getLogger(__name__)

_shutdown_event = threading.Event()


def create_placeholder_simulations(count: int) -> list[Simulation]:
    """Create placeholder simulations until real 52 are provided."""
    sims = []
    for i in range(count):
        sim_type = SimulationType.RETROSPECTIVE if i < 29 else SimulationType.BLINDED
        sims.append(
            Simulation(
                id=f"sim_{i:03d}",
                type=sim_type,
                disease_or_focus="aging",
                payload={
                    "placeholder": True,
                    "index": i,
                    "phase": 2,
                    "intervention": "placeholder",
                    "outcome_measures": ["primary"],
                    "enrollment": 100,
                },
                metadata={"retrospective": i < 29, "blinded": i >= 29},
                results_known=i < 29,
            )
        )
    return sims


def _resolve_notebook_path(base_path: Path, notebook_path: str) -> Path:
    """Resolve a notebook path from a simulation payload to an absolute file."""
    path = Path(notebook_path)
    candidates: list[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.append(base_path / path)
        candidates.append(base_path / "simulations" / path)
        candidates.append(base_path / "agents" / path)
    extra: list[Path] = []
    for p in candidates:
        if p.suffix.lower() != ".ipynb":
            extra.append(p.with_suffix(".ipynb"))
    candidates.extend(extra)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return (base_path / path).resolve()


class AgentSystem:
    """Encapsulates the full agent system lifecycle for testability."""

    def __init__(
        self,
        settings: Settings,
        base_path: Path,
        max_agents: int | None = None,
        use_placeholder_if_empty: bool = True,
    ):
        self.settings = settings
        self.base_path = base_path
        self.max_agents = max_agents or settings.system.max_simulations
        self._use_placeholder = use_placeholder_if_empty

        self.agents: list[SimulationAgent] = []
        self.agents_lock = threading.Lock()
        self.agent_registry: dict[str, tuple[Simulation, Path]] = {}
        self.general_agent: Optional[GeneralAgent] = None
        self.hub: Optional[OrchestrationHub] = None
        self.resource_controller = ResourceController()
        self.creation_queue = AgentCreationQueue(
            max_rate=getattr(settings.general_agent, "creation_queue_max_rate", None),
        )

        self._memory_dir = base_path / settings.memory.path
        self._custom_agent_cls: type | None = None
        self._create_agent_fn: Any = None

    # ------------------------------------------------------------------
    # Phase 1: Initialise agents (load simulations, build hub)
    # ------------------------------------------------------------------

    def init_agents(self) -> None:
        """Load simulations, build GeneralAgent + hub, register simulation agents."""
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        general_knowledge_path = self.base_path / self.settings.memory.general_knowledge_path

        agent_dir = getattr(self.settings.plugins, "agent_dir", None) if hasattr(self.settings, "plugins") else None
        agent_dir_path = (self.base_path / agent_dir) if agent_dir else None
        self._custom_agent_cls = load_agent_class(agent_dir_path) if agent_dir_path else None
        self._create_agent_fn = load_agent_factory(agent_dir_path) if agent_dir_path else None
        if self._custom_agent_cls:
            logger.info("Using custom agent class from %s", agent_dir)
        elif self._create_agent_fn:
            logger.info("Using custom agent factory from %s", agent_dir)

        validate = getattr(self.settings.data, "validate_on_load", True)
        simulations = load_all_simulations(self.base_path, validate=validate)

        if not simulations and self._use_placeholder:
            logger.info("No simulation files in simulations/; using %d placeholders", self.max_agents)
            simulations = create_placeholder_simulations(self.max_agents)
        elif not simulations:
            logger.error("No simulations found. Add JSON files to simulations/ or set use_placeholder_if_empty=True")
            return

        simulations = simulations[: self.max_agents]
        logger.info("Running with %d simulations (max_agents=%d)", len(simulations), self.max_agents)

        self.general_agent = GeneralAgent(
            poll_interval_seconds=self.settings.general_agent.poll_interval_seconds,
            cure_confidence_threshold=self.settings.general_agent.cure_confidence_threshold,
            max_agents_cap=self.settings.general_agent.max_agents_cap,
            knowledge_path=general_knowledge_path,
        )

        self.hub = OrchestrationHub(self.general_agent)
        self.general_agent.set_hub(self.hub)
        self.hub.link_all_to_general()

        self.general_agent.set_on_new_agent_request(self._on_new_agent_request)
        self.general_agent.set_on_agent_retire(self._on_agent_retire)

        for i, sim in enumerate(simulations):
            agent_id = f"agent_{i:03d}"
            memory_path = self._memory_dir / f"{agent_id}_memory.json"
            agent = self._make_simulation_agent(agent_id, sim, memory_path)
            self.hub.register_simulation_agent(agent)
            self.agents.append(agent)
            self.agent_registry[agent_id] = (sim, memory_path)

    # ------------------------------------------------------------------
    # Phase 2: Start the system (agents, background threads)
    # ------------------------------------------------------------------

    def start_system(self) -> None:
        """Start all agents and background worker threads."""
        if not self.general_agent:
            logger.error("Cannot start: init_agents() has not been called")
            return

        queue_worker_thread = threading.Thread(target=self._queue_worker, daemon=True)
        queue_worker_thread.start()

        self.general_agent.start()
        for a in self.agents:
            a.start()

        supervisor_thread = threading.Thread(target=self._supervisor_loop, daemon=True)
        supervisor_thread.start()

        logger.info(
            "All agents started. General + %d simulation agents linked; supervisor running.",
            len(self.agents),
        )

    # ------------------------------------------------------------------
    # Phase 3: Set up health / metrics endpoints
    # ------------------------------------------------------------------

    def setup_health(self) -> None:
        """Start Prometheus metrics and health/readiness HTTP server."""
        st = self.settings
        if st.metrics.enabled:
            from src.utils.prometheus_metrics import expose_prometheus, set_agents_active

            expose_prometheus(st.metrics.port)
            set_agents_active(len(self.agents))

        health_port = getattr(st.metrics, "health_port", None) or getattr(st.deployment, "health_port", 0)
        if not health_port or health_port <= 0:
            return

        from src.utils.health_server import set_ready, start_health_server

        start_health_server(health_port)
        set_ready(False)

        def _ready_worker() -> None:
            if not getattr(st.deployment, "llm_startup_self_test", False):
                set_ready(True)
                return
            ok = self._llm_startup_self_test()
            if ok:
                set_ready(True)
                return
            if getattr(st.deployment, "llm_startup_fail_open", False):
                logger.warning("LLM self-test failed but llm_startup_fail_open=true; marking ready")
                set_ready(True)
            else:
                set_ready(False)

        threading.Thread(target=_ready_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Phase 4: Shutdown
    # ------------------------------------------------------------------

    def shutdown(self, signum: int | None = None, frame: object | None = None) -> None:
        """Gracefully stop all agents and background threads."""
        logger.info("Shutdown requested (signal=%s)...", signum)
        _shutdown_event.set()
        if self.general_agent:
            self.general_agent.stop()
        with self.agents_lock:
            for a in self.agents:
                a.stop()
        try:
            timeout = self.settings.deployment.graceful_shutdown_timeout_seconds
            time.sleep(min(5, timeout))
        except Exception as e:
            logger.debug("Shutdown grace period interrupted: %s", e)
        logger.info("Shutdown complete.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_simulation_agent(self, agent_id: str, sim: Simulation, memory_path: Path) -> Any:
        poll = self.settings.simulation_agent.poll_interval_seconds
        max_hist = self.settings.memory.max_history_per_agent
        notebook_path = sim.payload.get("notebook_path")
        if notebook_path:
            resolved = _resolve_notebook_path(self.base_path, str(notebook_path))
            if not resolved.is_file():
                logger.warning("Notebook path not found: %s (payload=%s)", resolved, notebook_path)
            return NotebookSimulationAgent(
                agent_id=agent_id,
                simulation=sim,
                notebook_path=resolved,
                poll_interval=poll,
                memory_path=memory_path,
                max_memory_history=max_hist,
                timeout_seconds=getattr(self.settings.deployment, "notebook_timeout_seconds", 300),
            )
        if self._create_agent_fn:
            return self._create_agent_fn(agent_id, sim, poll, memory_path, max_hist)
        if self._custom_agent_cls:
            return self._custom_agent_cls(
                agent_id=agent_id,
                simulation=sim,
                poll_interval=poll,
                memory_path=memory_path,
                max_memory_history=max_hist,
            )
        return SimulationAgent(
            agent_id=agent_id,
            simulation=sim,
            poll_interval=poll,
            memory_path=memory_path,
            max_memory_history=max_hist,
        )

    def _do_create_agent(self, payload: dict) -> None:
        with self.agents_lock:
            current = len(self.agents)
        cap = self.settings.general_agent.max_agents_cap
        if cap is not None and current >= cap:
            logger.warning("At max agents cap (%s); ignoring new agent request", cap)
            return
        if not self.resource_controller.can_create_agent():
            logger.warning("Insufficient resources; deferring agent creation")
            return
        try:
            sim = create_simulation_from_description(payload, use_synthetic_payload=True)
            with self.agents_lock:
                current = len(self.agents)
                agent_id = f"agent_dyn_{current:03d}"
            memory_path = self._memory_dir / f"{agent_id}_memory.json"
            agent = self._make_simulation_agent(agent_id, sim, memory_path)
            if self.hub:
                self.hub.register_simulation_agent(agent)
            agent.start()
            with self.agents_lock:
                self.agents.append(agent)
                self.agent_registry[agent_id] = (sim, memory_path)
            logger.info("Dynamic agent created: %s for sim %s", agent_id, sim.id)
        except Exception as e:
            logger.exception("Failed to create agent from request %s: %s", payload, e)

    def _on_new_agent_request(self, payload: dict) -> None:
        priority = 1.0
        self.creation_queue.push(priority, payload, callback=self._do_create_agent)

    def _on_agent_retire(self, agent_id: str) -> None:
        with self.agents_lock:
            agent = next((a for a in self.agents if a.agent_id == agent_id), None)
            if agent is None:
                return
            agent.stop()
            if self.hub:
                self.hub.unregister_simulation_agent(agent_id)
            self.agents.remove(agent)
            self.agent_registry.pop(agent_id, None)
        archive_dir = self._memory_dir / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        memory_path = self._memory_dir / f"{agent_id}_memory.json"
        if memory_path.exists():
            try:
                shutil.move(str(memory_path), str(archive_dir / f"{agent_id}_memory.json"))
            except Exception as e:
                logger.warning("Could not archive memory for %s: %s", agent_id, e)
        logger.info("Agent retired and memory archived: %s", agent_id)

    def _queue_worker(self) -> None:
        while not _shutdown_event.is_set():
            req = self.creation_queue.pop_ready()
            if req is not None and self.resource_controller.can_create_agent() and req.callback:
                req.callback(req.payload)
            time.sleep(5)

    def _supervisor_loop(self) -> None:
        interval = getattr(self.settings.deployment, "supervisor_interval_seconds", 30) or 30
        while not _shutdown_event.is_set():
            _shutdown_event.wait(timeout=interval)
            if _shutdown_event.is_set():
                break
            with self.agents_lock:
                for i, a in enumerate(self.agents):
                    if a.is_alive():
                        continue
                    reg = self.agent_registry.get(a.agent_id)
                    if not reg:
                        continue
                    sim, mem_path = reg
                    try:
                        if self.hub:
                            self.hub.unregister_simulation_agent(a.agent_id)
                        new_agent = self._make_simulation_agent(a.agent_id, sim, mem_path)
                        if self.hub:
                            self.hub.register_simulation_agent(new_agent)
                        new_agent.start()
                        self.agents[i] = new_agent
                        logger.info("Supervisor restarted agent %s from persisted memory", a.agent_id)
                    except Exception as e:
                        logger.exception("Supervisor failed to restart agent %s: %s", a.agent_id, e)

    def _llm_startup_self_test(self) -> bool:
        try:
            from src.llm import LLMClient
            from src.llm.client import get_global_circuit_breaker_registry

            llm = LLMClient(
                provider=self.settings.llm.provider,
                model=self.settings.llm.model,
                api_key_env=self.settings.llm.api_key_env,
                timeout_seconds=self.settings.llm.timeout_seconds,
                max_retries=self.settings.llm.max_retries,
                temperature=0.0,
                cache_dir=self.settings.llm.cache_dir,
                use_cache=self.settings.llm.use_cache,
                circuit_breaker_registry=get_global_circuit_breaker_registry(),
            )
            resp = llm.complete(
                prompt="Return the word OK.",
                system="Return plain text only. No JSON.",
                max_tokens=8,
                task_name="startup_self_test",
                simulation_id="system",
                disease="system",
                expect_json=False,
            )
            return bool(resp and resp.strip())
        except Exception as e:
            logger.warning("LLM startup self-test failed: %s", e)
            return False


def run(
    max_agents: int | None = None,
    use_placeholder_if_empty: bool = True,
    config_path: Path | None = None,
) -> None:
    """Top-level entry point: configure, build, and run the agent system."""
    settings = get_settings(config_path or _project_root / "config" / "settings.yaml")
    setup_logging(
        level=settings.logging.level,
        log_file=settings.logging.file,
        json_format=getattr(settings.logging, "json_format", False),
    )

    system = AgentSystem(
        settings=settings,
        base_path=_project_root,
        max_agents=max_agents,
        use_placeholder_if_empty=use_placeholder_if_empty,
    )

    system.init_agents()
    system.start_system()
    system.setup_health()

    signal.signal(signal.SIGINT, system.shutdown)
    with contextlib.suppress(AttributeError):
        signal.signal(signal.SIGTERM, system.shutdown)

    try:
        while not _shutdown_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    system.shutdown()


if __name__ == "__main__":
    run(use_placeholder_if_empty=True)
