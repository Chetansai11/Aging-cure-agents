"""
Circuit breaker for external calls (APIs, LLM).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TypeVar

from pybreaker import CircuitBreaker

logger = logging.getLogger(__name__)

T = TypeVar("T")


def circuit_breaker_wrap(
    failure_threshold: int = 5,
    recovery_timeout: int = 60,
    name: str = "default",
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator that wraps a callable in a circuit breaker."""
    breaker = CircuitBreaker(
        fail_max=failure_threshold,
        reset_timeout=recovery_timeout,
        name=name,
    )

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        def wrapper(*args: object, **kwargs: object) -> T:
            return breaker.call(fn, *args, **kwargs)

        return wrapper

    return decorator


class CircuitBreakerRegistry:
    """Registry of named circuit breakers for different services."""

    def __init__(self):
        self._breakers: dict[str, CircuitBreaker] = {}

    def get_or_create(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
    ) -> CircuitBreaker:
        if name not in self._breakers:
            self._breakers[name] = CircuitBreaker(
                fail_max=failure_threshold,
                reset_timeout=recovery_timeout,
                name=name,
            )
        return self._breakers[name]

    def call(
        self,
        name: str,
        fn: Callable[..., T],
        *args: object,
        **kwargs: object,
    ) -> T:
        return self.get_or_create(name).call(fn, *args, **kwargs)
