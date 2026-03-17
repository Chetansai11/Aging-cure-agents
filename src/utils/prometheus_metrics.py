"""
Prometheus metrics: reports processed, cures found, LLM calls, cache hits, etc.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

_metrics_lock = threading.Lock()

_metrics: dict[str, Any] = {
    "reports_processed_total": 0,
    "cure_findings_total": 0,
    "llm_calls_total": 0,
    "llm_cache_hits_total": 0,
    "llm_cache_misses_total": 0,
    "api_calls_total": 0,
    "api_errors_total": 0,
    "agents_active": 0,
    "simulation_cycles_total": 0,
}


def _increment(key: str) -> None:
    with _metrics_lock:
        _metrics[key] += 1


def increment_reports_processed() -> None:
    _increment("reports_processed_total")


def increment_cure_findings() -> None:
    _increment("cure_findings_total")


def increment_llm_calls() -> None:
    _increment("llm_calls_total")


def increment_llm_cache_hit() -> None:
    _increment("llm_cache_hits_total")


def increment_llm_cache_miss() -> None:
    _increment("llm_cache_misses_total")


def increment_api_calls() -> None:
    _increment("api_calls_total")


def increment_api_errors() -> None:
    _increment("api_errors_total")


def set_agents_active(n: int) -> None:
    with _metrics_lock:
        _metrics["agents_active"] = n


def increment_simulation_cycles() -> None:
    _increment("simulation_cycles_total")


def get_metrics() -> dict[str, Any]:
    """Return a snapshot of all metrics."""
    with _metrics_lock:
        return dict(_metrics)


def expose_prometheus(port: int = 9090) -> Any:
    """Start Prometheus HTTP server (if prometheus_client installed)."""
    try:
        from prometheus_client import Counter, Gauge, start_http_server

        # Define Prometheus metrics
        reports_counter = Counter("reports_processed_total", "Total reports processed")
        cures_counter = Counter("cure_findings_total", "Total cure findings")
        llm_calls_counter = Counter("llm_calls_total", "Total LLM calls")
        llm_cache_hits_counter = Counter("llm_cache_hits_total", "LLM cache hits")
        llm_cache_misses_counter = Counter("llm_cache_misses_total", "LLM cache misses")
        api_calls_counter = Counter("api_calls_total", "Total API calls")
        api_errors_counter = Counter("api_errors_total", "Total API errors")
        agents_gauge = Gauge("agents_active", "Active agents")
        cycles_counter = Counter("simulation_cycles_total", "Total simulation cycles")

        # Sync from in-memory to Prometheus
        def sync_metrics():
            reports_counter._value._value = _metrics["reports_processed_total"]
            cures_counter._value._value = _metrics["cure_findings_total"]
            llm_calls_counter._value._value = _metrics["llm_calls_total"]
            llm_cache_hits_counter._value._value = _metrics["llm_cache_hits_total"]
            llm_cache_misses_counter._value._value = _metrics["llm_cache_misses_total"]
            api_calls_counter._value._value = _metrics["api_calls_total"]
            api_errors_counter._value._value = _metrics["api_errors_total"]
            agents_gauge.set(_metrics["agents_active"])
            cycles_counter._value._value = _metrics["simulation_cycles_total"]

        start_http_server(port)
        logger.info("Prometheus metrics server started on port %d", port)
        return sync_metrics
    except ImportError:
        logger.warning("prometheus_client not installed; metrics disabled")
        return None
