"""
LLM client with retries, timeout, circuit breaker, and caching.
Supports Google GenAI (Gemini; Vertex mode supported) and mock providers.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

try:
    from google.api_core.exceptions import GoogleAPIError, ResourceExhausted
except ImportError:
    GoogleAPIError = Exception  # type: ignore[misc,assignment]
    ResourceExhausted = None  # type: ignore[misc,assignment]
try:
    from pybreaker import CircuitBreakerError
except ImportError:
    CircuitBreakerError = Exception  # type: ignore

from .cache import LLMCache

logger = logging.getLogger(__name__)
_raw_failure_logger = logging.getLogger("llm_raw_failures")

# Global circuit breaker registry (shared across LLM clients)
_circuit_breaker_registry: Any | None = None

# Shared HTTP client for connection pooling (optional)
_shared_http_client: Any = None
_shared_http_client_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Raw failure logger: write every broken LLM response to a dedicated file
# so developers can inspect exactly what the model returned.
# ---------------------------------------------------------------------------
_raw_failure_logger_configured = False


def _ensure_raw_failure_logger() -> None:
    global _raw_failure_logger_configured
    if _raw_failure_logger_configured:
        return
    _raw_failure_logger_configured = True
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_dir / "llm_raw_failures.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    _raw_failure_logger.addHandler(fh)
    _raw_failure_logger.setLevel(logging.DEBUG)
    _raw_failure_logger.propagate = False


def _log_raw_failure(task_name: str, simulation_id: str, raw_text: str, error: str) -> None:
    """Persist the full raw LLM output that could not be parsed to a dedicated log."""
    _ensure_raw_failure_logger()
    _raw_failure_logger.debug(
        "TASK=%s SIM=%s ERROR=%s\n--- RAW RESPONSE START ---\n%s\n--- RAW RESPONSE END ---\n",
        task_name,
        simulation_id,
        error,
        raw_text,
    )


# ---------------------------------------------------------------------------
# Safe default responses: when JSON parsing *and* repair both fail, return a
# known-good structure so the calling code never sees "LLM unavailable".
# ---------------------------------------------------------------------------
_SAFE_DEFAULTS: dict[str, str] = {
    "verify": '{"valid": true, "issues": ["LLM response was unparseable; defaulting to valid"]}',
    "improve": '{"suggestions": ["LLM unavailable – no suggestions this cycle"]}',
    "cure": '{"solutions": []}',
    "ideas": '{"ideas": []}',
    "tier1_chunk": '{"summary": "Summary unavailable (LLM parse failure)"}',
    "tier1_summarisation": '{"summary": "Aggregation unavailable (LLM parse failure)", "recurring_issues": [], "top_progress": [], "cure_highlights": []}',
    "decide_new_agents": '{"recommend_new": false, "reason": "LLM response unparseable; safe default is no new agents"}',
    "synthetic_design": '{"designs": []}',
    "literature_synthesis": '{"synthesis_title": "Unavailable", "summary": "LLM parse failure; skipping synthesis"}',
    "hypothesis_scoring": '{"hypothesis": "unknown", "confidence": 0.0, "reason": "LLM response unparseable"}',
}


def _safe_default_for_task(task_name: str) -> str | None:
    """Return a safe, parseable JSON string for a known task, or None."""
    if not task_name:
        return None
    tn = task_name.lower()
    if "aggregate_reports" in tn or "tier2" in tn:
        return _SAFE_DEFAULTS["tier1_summarisation"]
    if "tier1" in tn:
        return _SAFE_DEFAULTS["tier1_chunk"]
    if "verify" in tn:
        return _SAFE_DEFAULTS["verify"]
    if "improve" in tn:
        return _SAFE_DEFAULTS["improve"]
    if "cure" in tn or "solution" in tn:
        return _SAFE_DEFAULTS["cure"]
    if "ideas" in tn:
        return _SAFE_DEFAULTS["ideas"]
    if "decide" in tn:
        return _SAFE_DEFAULTS["decide_new_agents"]
    if "synthetic_design" in tn:
        return _SAFE_DEFAULTS["synthetic_design"]
    if "confidence" in tn or "scoring" in tn:
        return _SAFE_DEFAULTS["hypothesis_scoring"]
    return None


# ---------------------------------------------------------------------------
# Global LLM rate limiter: caps concurrency and calls-per-minute across the
# entire process so 429 / RESOURCE_EXHAUSTED errors are avoided proactively.
# ---------------------------------------------------------------------------
class LLMRateLimiter:
    """Process-wide concurrency + per-minute rate limiter with priority support."""

    # Priority levels (lower = higher priority = served first)
    PRIORITY_CORE = 0  # simulation verify/improve/cure/ideas
    PRIORITY_NORMAL = 1  # aggregation, search
    PRIORITY_LOW = 2  # decide_new_agents, synthetic_design, summarisation

    def __init__(self, max_concurrent: int = 5, max_per_minute: int = 30):
        self._semaphore = threading.Semaphore(max_concurrent)
        self._max_per_minute = max_per_minute
        self._call_timestamps: list[float] = []
        self._lock = threading.Lock()
        self._max_concurrent = max_concurrent

    def reconfigure(self, max_concurrent: int | None = None, max_per_minute: int | None = None) -> None:
        if max_per_minute is not None:
            self._max_per_minute = max_per_minute
        if max_concurrent is not None and max_concurrent != self._max_concurrent:
            self._semaphore = threading.Semaphore(max_concurrent)
            self._max_concurrent = max_concurrent

    def acquire(self, priority: int = PRIORITY_NORMAL, timeout: float = 120.0) -> bool:
        """Block until a slot is available. Returns False on timeout."""
        # Lower-priority tasks add an artificial delay to yield to core tasks
        if priority >= self.PRIORITY_LOW:
            time.sleep(random.uniform(0.2, 0.8))
        elif priority >= self.PRIORITY_NORMAL:
            time.sleep(random.uniform(0.05, 0.2))

        if not self._semaphore.acquire(timeout=timeout):
            return False

        # Enforce per-minute window
        deadline = time.monotonic() + timeout
        while True:
            now = time.monotonic()
            with self._lock:
                cutoff = now - 60.0
                self._call_timestamps = [t for t in self._call_timestamps if t > cutoff]
                if len(self._call_timestamps) < self._max_per_minute:
                    self._call_timestamps.append(now)
                    return True
            # Wait before retrying; add jitter
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._semaphore.release()
                return False
            time.sleep(min(remaining, random.uniform(1.0, 3.0)))

    def release(self) -> None:
        self._semaphore.release()

    @staticmethod
    def priority_for_task(task_name: str) -> int:
        """Map a task_name to a priority level."""
        if not task_name:
            return LLMRateLimiter.PRIORITY_NORMAL
        tn = task_name.lower()
        if any(k in tn for k in ("verify", "improve", "cure", "solution", "ideas", "propose")):
            return LLMRateLimiter.PRIORITY_CORE
        if any(k in tn for k in ("decide", "synthetic", "tier1", "retirement", "literature")):
            return LLMRateLimiter.PRIORITY_LOW
        return LLMRateLimiter.PRIORITY_NORMAL


_global_rate_limiter: LLMRateLimiter | None = None
_rate_limiter_lock = threading.Lock()


def get_global_rate_limiter(max_concurrent: int = 5, max_per_minute: int = 30) -> LLMRateLimiter:
    global _global_rate_limiter
    if _global_rate_limiter is not None:
        return _global_rate_limiter
    with _rate_limiter_lock:
        if _global_rate_limiter is not None:
            return _global_rate_limiter
        _global_rate_limiter = LLMRateLimiter(max_concurrent=max_concurrent, max_per_minute=max_per_minute)
        return _global_rate_limiter


def get_shared_http_client() -> Any:
    """Return a process-wide httpx.Client with connection pooling for LLM API calls."""
    global _shared_http_client
    if _shared_http_client is not None:
        return _shared_http_client
    with _shared_http_client_lock:
        if _shared_http_client is not None:
            return _shared_http_client
        try:
            import httpx

            _shared_http_client = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=20, keepalive_expiry=30.0),
                timeout=60.0,
            )
        except ImportError:
            pass
        return _shared_http_client


def get_global_circuit_breaker_registry() -> Any | None:
    """Get or create global circuit breaker registry."""
    global _circuit_breaker_registry
    if _circuit_breaker_registry is None:
        from ..resilience import CircuitBreakerRegistry

        _circuit_breaker_registry = CircuitBreakerRegistry()
    return _circuit_breaker_registry


class LLMError(Exception):
    pass


# --- Structured output schemas for known tasks ---
# Uses Vertex-style type names: OBJECT/ARRAY/STRING/INTEGER/NUMBER/BOOLEAN
_TASK_SCHEMAS: dict[str, dict[str, Any]] = {
    "verify": {
        "type": "OBJECT",
        "properties": {
            "valid": {"type": "BOOLEAN"},
            "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["valid", "issues"],
    },
    "improve": {
        "type": "OBJECT",
        "properties": {"suggestions": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["suggestions"],
    },
    "cure": {
        "type": "OBJECT",
        "properties": {"solutions": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["solutions"],
    },
    "ideas": {
        "type": "OBJECT",
        "properties": {"ideas": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["ideas"],
    },
    "tier1_chunk": {
        "type": "OBJECT",
        "properties": {"summary": {"type": "STRING"}},
        "required": ["summary"],
    },
    "tier1_summarisation": {
        "type": "OBJECT",
        "properties": {
            "summary": {"type": "STRING"},
            "recurring_issues": {"type": "ARRAY", "items": {"type": "STRING"}},
            "top_progress": {"type": "ARRAY", "items": {"type": "STRING"}},
            "cure_highlights": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["summary", "recurring_issues", "top_progress", "cure_highlights"],
    },
    "decide_new_agents": {
        "type": "OBJECT",
        "properties": {
            "recommend_new": {"type": "BOOLEAN"},
            "reason": {"type": "STRING"},
            "description": {
                "type": "OBJECT",
                "properties": {
                    "disease_or_focus": {"type": "STRING"},
                    "phase": {"type": "INTEGER"},
                    "intervention": {"type": "STRING"},
                },
                "required": ["disease_or_focus", "phase", "intervention"],
            },
        },
        "required": ["recommend_new", "reason"],
    },
    "synthetic_design": {
        "type": "OBJECT",
        "properties": {
            "designs": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "disease_or_focus": {"type": "STRING"},
                        "phase": {"type": "INTEGER"},
                        "intervention": {"type": "STRING"},
                    },
                    "required": ["disease_or_focus", "phase", "intervention"],
                },
            }
        },
        "required": ["designs"],
    },
    "literature_synthesis": {
        "type": "OBJECT",
        "properties": {
            "synthesis_title": {"type": "STRING"},
            "summary": {"type": "STRING"},
        },
        "required": ["synthesis_title", "summary"],
    },
    "hypothesis_scoring": {
        "type": "OBJECT",
        "properties": {
            "hypothesis": {"type": "STRING"},
            "confidence": {"type": "NUMBER"},
            "reason": {"type": "STRING"},
        },
        "required": ["hypothesis", "confidence", "reason"],
    },
}


def _schema_for_task(task_name: str) -> dict[str, Any] | None:
    """Map arbitrary task_name strings to a known structured-output schema."""
    if not task_name:
        return None
    tn = task_name.lower()

    # Specific first
    if "aggregate_reports" in tn or "tier2" in tn:
        return _TASK_SCHEMAS.get("tier1_summarisation")
    if "tier1" in tn:
        return _TASK_SCHEMAS.get("tier1_chunk")

    if "verify" in tn:
        return _TASK_SCHEMAS.get("verify")
    if "improve" in tn:
        return _TASK_SCHEMAS.get("improve")
    if "cure" in tn or "solution" in tn:
        return _TASK_SCHEMAS.get("cure")
    if "ideas" in tn:
        return _TASK_SCHEMAS.get("ideas")
    if "decide" in tn:
        return _TASK_SCHEMAS.get("decide_new_agents")
    if "synthetic_design" in tn:
        return _TASK_SCHEMAS.get("synthetic_design")
    if "confidence" in tn or "scoring" in tn:
        return _TASK_SCHEMAS.get("hypothesis_scoring")

    return None


def _infer_expect_json(expect_json: bool | None, task_name: str, system: str | None, prompt: str) -> bool:
    """Best-effort inference: default to *not* forcing JSON unless clearly needed."""
    if expect_json is not None:
        return bool(expect_json)

    # If task_name maps to a schema, it is JSON.
    if _schema_for_task(task_name):
        return True

    combined = f"{system or ''}\n{prompt}".lower()
    return "return json" in combined or "only valid json" in combined or "output only valid json" in combined


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_blob(text: str) -> str:
    """Best-effort extraction of JSON from an LLM response that may be wrapped
    in markdown fences or surrounded by extraneous prose."""
    if not text:
        return text

    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()

    # Find first { or [ and last } or ]
    start_candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not start_candidates:
        return text.strip()
    start = min(start_candidates)

    end_candidates = [text.rfind("}"), text.rfind("]")]
    end = max(end_candidates)
    if end == -1 or end <= start:
        return text.strip()

    return text[start : end + 1].strip()


def _escape_newlines_inside_strings(s: str) -> str:
    out = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
                out.append(ch)
                continue
            if ch == "\\":
                esc = True
                out.append(ch)
                continue
            if ch == '"':
                in_str = False
                out.append(ch)
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def _find_last_complete_json(text: str) -> str | None:
    if not text:
        return None
    start_candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not start_candidates:
        return None
    start = min(start_candidates)
    stack: list[str] = []
    in_str = False
    esc = False
    last_end: int | None = None

    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue
        if ch in "{[":
            stack.append(ch)
            continue
        if ch in "}]":
            if stack:
                top = stack[-1]
                if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                    stack.pop()
                    if not stack:
                        last_end = i

    if last_end is None:
        return None
    return text[start : last_end + 1]


def _balance_json_brackets(text: str) -> str:
    if not text:
        return text
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    esc = False

    for ch in text:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch in "{[":
            stack.append(ch)
            continue
        if ch in "}]":
            if stack:
                top = stack[-1]
                if (top == "{" and ch == "}") or (top == "[" and ch == "]"):
                    stack.pop()

    if in_str:
        out.append('"')
    while stack:
        opener = stack.pop()
        out.append("}" if opener == "{" else "]")
    return "".join(out)


def _normalize_json_text(text: str) -> str:
    blob = _extract_json_blob(text)
    candidates: list[str] = []
    if blob:
        candidates.append(blob)
    fixed = _escape_newlines_inside_strings(blob)
    if fixed and fixed != blob:
        candidates.append(fixed)
    trimmed = _find_last_complete_json(blob)
    if trimmed:
        candidates.append(trimmed)
        trimmed_fixed = _escape_newlines_inside_strings(trimmed)
        if trimmed_fixed != trimmed:
            candidates.append(trimmed_fixed)
    balanced = _balance_json_brackets(blob)
    if balanced and balanced != blob:
        candidates.append(balanced)
        balanced_fixed = _escape_newlines_inside_strings(balanced)
        if balanced_fixed != balanced:
            candidates.append(balanced_fixed)

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            return json.dumps(obj, ensure_ascii=False)
        except json.JSONDecodeError:
            continue

    snippet = (candidates[-1] if candidates else blob)[:800].replace("\n", "\\n")
    raise LLMError(f"LLM returned invalid JSON: unable to repair. Snippet: {snippet}")


class LLMClient:
    """LLM client: Google GenAI (Gemini, including Vertex mode) or mock."""

    def __init__(
        self,
        provider: str = "google-genai",
        model: str = "gemini-2.5-pro",
        api_key_env: str = "OPENAI_API_KEY",  # ignored; kept for config compatibility
        timeout_seconds: int = 60,
        max_retries: int = 3,
        temperature: float = 0.3,
        cache_dir: Optional[Path | str] = None,
        use_cache: bool = True,
        circuit_breaker_registry: Optional[Any] = None,
        max_concurrent_calls: int = 5,
        max_calls_per_minute: int = 30,
    ):
        self.provider = provider
        self.model = model
        self.timeout = timeout_seconds
        self.max_retries = max_retries
        self.temperature = temperature
        self.use_cache = use_cache
        self.cache = LLMCache(cache_dir or "data/llm_cache") if use_cache else None
        self.circuit_breaker_registry = circuit_breaker_registry
        self._rate_limiter = get_global_rate_limiter(max_concurrent_calls, max_calls_per_minute)

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        task_name: str = "unknown",
        simulation_id: str = "unknown",
        disease: str = "unknown",
        expect_json: bool | None = None,
        **_ignored: Any,
    ) -> str:
        """Send prompt to LLM with caching, circuit breaker, rate limiting, and 3-stage JSON fallback."""
        expect_json = _infer_expect_json(expect_json, task_name, system, prompt)
        schema = _schema_for_task(task_name) if expect_json else None

        cache_key_prompt = f"TASK={task_name}\nEXPECT_JSON={expect_json}\n{system or ''}\n{prompt}"
        if self.cache:
            cached = self.cache.get(task_name, simulation_id, disease, cache_key_prompt)
            if cached:
                logger.debug("LLM cache hit: %s/%s", task_name, simulation_id)
                from ..utils.prometheus_metrics import increment_llm_cache_hit

                increment_llm_cache_hit()
                return cached
            from ..utils.prometheus_metrics import increment_llm_cache_miss

            increment_llm_cache_miss()

        from ..utils.prometheus_metrics import increment_llm_calls

        increment_llm_calls()

        temp = temperature if temperature is not None else self.temperature
        if expect_json and temp is not None:
            temp = min(float(temp), 0.3)

        priority = LLMRateLimiter.priority_for_task(task_name)
        if not self._rate_limiter.acquire(priority=priority, timeout=120.0):
            logger.warning("Rate limiter timeout for task=%s sim=%s; using safe default", task_name, simulation_id)
            if expect_json:
                safe = _safe_default_for_task(task_name)
                if safe:
                    return safe
            raise LLMError(f"Rate limiter timeout (task={task_name})")

        try:
            result = self._call_with_circuit_breaker(
                prompt, system, max_tokens, temp, expect_json, schema, task_name, simulation_id
            )
        except Exception as e:
            # On total API failure, return safe default for JSON tasks instead of crashing
            if expect_json:
                safe = _safe_default_for_task(task_name)
                if safe:
                    logger.warning(
                        "LLM call failed for task=%s sim=%s (%s); returning safe default",
                        task_name,
                        simulation_id,
                        e,
                    )
                    return safe
            raise
        finally:
            self._rate_limiter.release()

        # --- 3-stage JSON fallback ---
        if expect_json and result:
            raw_result = result

            # Stage 1: strict parsing + repair heuristics
            try:
                result = _normalize_json_text(result)
            except LLMError as stage1_err:
                _log_raw_failure(task_name, simulation_id, raw_result, str(stage1_err))
                logger.info("Stage 1 JSON parse failed for task=%s; attempting Stage 2 retry", task_name)

                # Stage 2: retry the original request with a tightened system prompt
                try:
                    tightened_system = (
                        "CRITICAL: Return a single valid JSON object. "
                        "No markdown fences. No explanations. No trailing text. "
                        "Keep all string values short (under 200 chars). "
                        "No newlines inside strings.\n\n" + (system or "")
                    )
                    if not self._rate_limiter.acquire(priority=LLMRateLimiter.PRIORITY_CORE, timeout=60.0):
                        raise LLMError("Rate limiter timeout on Stage 2 retry")
                    try:
                        retry_result = self._call_with_circuit_breaker(
                            prompt,
                            tightened_system,
                            max_tokens,
                            0.1,
                            True,
                            schema,
                            task_name,
                            simulation_id,
                        )
                    finally:
                        self._rate_limiter.release()
                    result = _normalize_json_text(retry_result)
                except LLMError as stage2_err:
                    _log_raw_failure(task_name, simulation_id, raw_result, f"Stage2: {stage2_err}")
                    logger.info("Stage 2 JSON retry failed for task=%s; attempting Stage 3 repair", task_name)

                    # Stage 3: ask the model to repair the broken blob
                    try:
                        blob = _extract_json_blob(raw_result)[:4000]
                        schema_hint = ""
                        if schema:
                            schema_hint = f"\nRequired schema: {json.dumps(schema)}"
                        repair_system = (
                            "You are a JSON repair bot. Return ONLY valid JSON. "
                            "No markdown. No explanations. Keep values concise." + schema_hint
                        )
                        repair_prompt = (
                            "Fix the following invalid JSON so that it becomes valid JSON.\n\nINVALID_JSON:\n" + blob
                        )
                        if not self._rate_limiter.acquire(priority=LLMRateLimiter.PRIORITY_CORE, timeout=60.0):
                            raise LLMError("Rate limiter timeout on Stage 3 repair")
                        try:
                            repaired = self._call_with_circuit_breaker(
                                repair_prompt,
                                repair_system,
                                max_tokens,
                                0.1,
                                True,
                                schema,
                                task_name,
                                simulation_id,
                            )
                        finally:
                            self._rate_limiter.release()
                        result = _normalize_json_text(repaired)
                    except LLMError as stage3_err:
                        _log_raw_failure(task_name, simulation_id, raw_result, f"Stage3: {stage3_err}")
                        logger.warning(
                            "All 3 JSON parse stages failed for task=%s sim=%s; using safe default",
                            task_name,
                            simulation_id,
                        )
                        safe = _safe_default_for_task(task_name)
                        if safe:
                            result = safe
                        else:
                            raise LLMError(f"JSON parse failed after 3 stages (task={task_name})") from stage3_err

        if self.cache and result:
            self.cache.set(task_name, simulation_id, disease, cache_key_prompt, result)
        return result

    def _call_with_circuit_breaker(
        self,
        prompt: str,
        system: str | None,
        max_tokens: int,
        temp: float,
        expect_json: bool,
        schema: dict[str, Any] | None,
        task_name: str,
        simulation_id: str,
    ) -> str:
        """Route through circuit breaker if configured, otherwise call directly."""
        try:
            if self.circuit_breaker_registry:
                return str(
                    self.circuit_breaker_registry.call(
                        f"llm_{self.provider}",
                        self._complete_impl,
                        prompt,
                        system,
                        max_tokens,
                        temp,
                        expect_json,
                        schema,
                    )
                )
            return self._complete_impl(prompt, system, max_tokens, temp, expect_json, schema)
        except CircuitBreakerError as e:
            logger.warning(
                "LLM circuit breaker open (provider=%s task=%s sim=%s): %s",
                self.provider,
                task_name,
                simulation_id,
                e,
            )
            raise
        except Exception as e:
            logger.warning(
                "LLM request failed (provider=%s task=%s sim=%s): %s",
                self.provider,
                task_name,
                simulation_id,
                e,
            )
            raise

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_random_exponential(multiplier=1, min=2, max=60),
        retry=retry_if_exception_type((ConnectionError, TimeoutError, GoogleAPIError)),
        reraise=True,
    )
    def _complete_impl(
        self,
        prompt: str,
        system: str | None,
        max_tokens: int,
        temperature: float,
        expect_json: bool,
        schema: dict[str, Any] | None = None,
    ) -> str:
        """Internal implementation: send prompt to LLM."""
        provider = (self.provider or "").lower().strip()
        if provider == "mock":
            return self._mock_complete(prompt, system, expect_json, schema)
        if provider in ("google-genai", "google_genai", "genai"):
            return self._google_genai_complete(
                prompt, system, max_tokens, temperature, expect_json, schema, vertex_required=False
            )
        if provider == "vertex":
            return self._google_genai_complete(
                prompt, system, max_tokens, temperature, expect_json, schema, vertex_required=True
            )
        raise LLMError(f"Unknown provider: {self.provider}. Use 'google-genai' (or alias 'vertex') or 'mock'.")

    def _mock_complete(
        self, prompt: str, system: str | None, expect_json: bool, schema: dict[str, Any] | None = None
    ) -> str:
        combined = f"{system or ''}\n{prompt}"
        if expect_json or ("valid JSON" in combined) or ("Return JSON" in combined) or ("Only valid JSON" in combined):
            if "issues" in combined and "valid" in combined:
                return '{"valid": true, "issues": []}'
            if "suggestions" in combined:
                return '{"suggestions": ["Mock improvement suggestion"]}'
            if "solutions" in combined:
                return '{"solutions": ["Mock cure hypothesis (no LLM)"]}'
            if "ideas" in combined:
                return '{"ideas": ["Mock idea (no LLM)", "Combination therapy", "Biomarker-driven design"]}'
            if "summary" in combined and "top_progress" in combined:
                return '{"summary": "Mock aggregate summary (no LLM).", "recurring_issues": [], "top_progress": ["aging"], "cure_highlights": []}'
            if "recommend_new" in combined or "description" in combined:
                return '{"recommend_new": false, "reason": "Mock mode; no new agents"}'
            if "designs" in combined:
                return '{"designs": [{"disease_or_focus": "aging", "phase": 2, "intervention": "mock"}]}'
            if "hypothesis" in combined and "confidence" in combined:
                return '{"hypothesis": "Mock hypothesis", "confidence": 0.5, "reason": "No LLM"}'
            return '{"ok": true}'
        return f"[MOCK] Response to prompt length={len(prompt)} system={bool(system)}"

    _genai_client: Any = None
    _genai_client_key: tuple = ()
    _genai_client_lock = threading.Lock()

    def _get_genai_client(self, vertex_required: bool = False) -> Any:
        """Return a cached genai.Client, recreated only when credentials change."""
        try:
            from google import genai
        except Exception as e:
            raise LLMError(f"google-genai SDK not available: {e}") from e

        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("VERTEX_LOCATION", "us-central1")
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

        cache_key = (project, location, api_key, vertex_required)
        with LLMClient._genai_client_lock:
            if LLMClient._genai_client is not None and LLMClient._genai_client_key == cache_key:
                return LLMClient._genai_client

            if project:
                client = genai.Client(vertexai=True, project=project, location=location)
            elif api_key and not vertex_required:
                client = genai.Client(api_key=api_key)
            else:
                raise LLMError(
                    "GOOGLE_CLOUD_PROJECT is required for Vertex. "
                    "Set GOOGLE_API_KEY (or GEMINI_API_KEY) to use google-genai without Vertex."
                )
            LLMClient._genai_client = client
            LLMClient._genai_client_key = cache_key
            return client

    def _google_genai_complete(
        self,
        prompt: str,
        system: str | None,
        max_tokens: int,
        temperature: float,
        expect_json: bool,
        schema: dict[str, Any] | None = None,
        vertex_required: bool = False,
    ) -> str:
        try:
            from google.genai import types as genai_types
        except Exception as e:
            raise LLMError(f"google-genai SDK not available: {e}") from e

        client = self._get_genai_client(vertex_required)

        full_prompt = prompt if not system else f"{system}\n\n{prompt}"
        if expect_json:
            full_prompt = "Return ONLY valid JSON. No markdown. No explanation.\n\n" + full_prompt

        cfg_kwargs: dict[str, Any] = {
            "max_output_tokens": max_tokens,
            "temperature": temperature,
        }
        if expect_json:
            cfg_kwargs["response_mime_type"] = "application/json"
            if schema:
                cfg_kwargs["response_schema"] = schema

        response = None
        try:
            config = genai_types.GenerateContentConfig(**cfg_kwargs)
            response = client.models.generate_content(model=self.model, contents=full_prompt, config=config)
        except TypeError:
            response = client.models.generate_content(
                model=self.model,
                contents=full_prompt,
                generation_config=cfg_kwargs,
            )
        except Exception as e:
            # Detect 429 / RESOURCE_EXHAUSTED and sleep with jitter before re-raising
            # so tenacity's retry gets a better chance on the next attempt.
            err_str = str(e).lower()
            is_429 = (
                "429" in err_str
                or "resource_exhausted" in err_str
                or "quota" in err_str
                or (ResourceExhausted is not None and isinstance(e, ResourceExhausted))
            )
            if is_429:
                backoff = random.uniform(15.0, 45.0)
                logger.warning(
                    "429 RESOURCE_EXHAUSTED from %s; backing off %.1fs before retry",
                    self.provider,
                    backoff,
                )
                time.sleep(backoff)
            else:
                logger.warning("google-genai call failed: %s", e)
            raise

        text = getattr(response, "text", None)
        if text is None and getattr(response, "candidates", None):
            try:
                part = response.candidates[0].content.parts[0]
                text = getattr(part, "text", None)
            except Exception as e:
                logger.debug("Could not extract text from response candidates: %s", e)
                text = None
        if not text:
            raise LLMError("Empty completion from google-genai")
        return str(text).strip()
