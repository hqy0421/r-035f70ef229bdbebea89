"""Registry — centralized management of named resilience instances."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar

from pyresilience._lifecycle import _InstanceLifecycle

if TYPE_CHECKING:
    from pyresilience._parts import _Parts
    from pyresilience._types import ResilienceConfig

F = TypeVar("F", bound=Callable[..., Any])

# How often drain_async checks the progress of a drain, in seconds
_DRAIN_POLL = 0.005


@dataclass(frozen=True)
class DrainStatus:
    """Progress of one registry drain.

    Attributes:
        name: The registry name that was drained.
        drained: True when no admitted call is left. A drain that timed out
            returns False and keeps reporting the calls that are still running.
        in_flight: Calls of this name generation that have been admitted and
            have not left yet.
        draining: True once the generation stopped admitting calls.
    """

    name: str
    drained: bool
    in_flight: int
    draining: bool


class ResilienceRegistry:
    """Centralized registry for named resilience configurations.

    Allows sharing circuit breaker state, rate limiters, and other
    resilience components across multiple decorated functions. Sync and async
    functions registered under one name share the same circuit breaker, rate
    limits, retry budget and fallback cooldown state. Bulkhead slots and cached
    results stay separate per call style.

    Usage::

        registry = ResilienceRegistry()
        registry.register("payment-api", ResilienceConfig(
            retry=RetryConfig(max_attempts=3),
            circuit_breaker=CircuitBreakerConfig(failure_threshold=5),
        ))

        @registry.decorator("payment-api")
        async def charge_card(amount: float) -> dict: ...

        @registry.decorator("payment-api")
        async def refund_card(amount: float) -> dict: ...

        # Both functions share the same circuit breaker state
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._configs: dict[str, ResilienceConfig] = {}
        self._executors: dict[str, Any] = {}
        # Stateful parts per name, shared by the sync and the async executor
        self._parts: dict[str, _Parts] = {}
        # Admission gate of the current generation of each name
        self._lifecycles: dict[str, _InstanceLifecycle] = {}
        self._default_config: Optional[ResilienceConfig] = None

    def set_default(self, config: ResilienceConfig) -> None:
        """Set a default config used when a name is not registered."""
        with self._lock:
            self._default_config = config

    def register(self, name: str, config: ResilienceConfig) -> None:
        """Register a named resilience configuration."""
        with self._lock:
            self._configs[name] = config
            # Drop cached executors and state so they are rebuilt with the new config
            self._drop(name)

    def get(self, name: str) -> Optional[ResilienceConfig]:
        """Get a registered config by name. Returns None if not found."""
        with self._lock:
            return self._configs.get(name)

    def get_or_default(self, name: str) -> ResilienceConfig:
        """Get a registered config, falling back to default."""
        with self._lock:
            config = self._configs.get(name)
            if config is not None:
                return config
            if self._default_config is not None:
                return self._default_config
            raise KeyError(f"No config registered for '{name}' and no default set")

    def _drop(self, name: str) -> None:
        """Forget the executors and shared state of a name. Caller holds the lock.

        The admission gate of the generation is kept: re-registering a config must
        not silently resume a name that an operator drained.
        """
        self._executors.pop(f"{name}:async", None)
        self._executors.pop(f"{name}:sync", None)
        self._parts.pop(name, None)

    @staticmethod
    def _lifecycle_snapshot(lifecycle: _InstanceLifecycle, name: str) -> DrainStatus:
        """Read a lifecycle without holding the registry lock."""
        drained, in_flight, draining = lifecycle.snapshot()
        return DrainStatus(name=name, drained=drained, in_flight=in_flight, draining=draining)

    def drain(self, name: str, timeout: float = 30.0) -> DrainStatus:
        """Stop admitting calls for one registered name and wait for the rest.

        Every executor obtained from this registry for *name*, sync or async, and
        every decorated function that captured one, rejects new calls with
        ``DrainingError`` from now on. Calls that were already admitted run to
        completion. Other names are not affected.

        A timed-out drain returns ``drained=False`` with the remaining in-flight
        count. The generation stays closed and keeps counting until the last
        admitted call leaves, so a second ``drain(name, ...)`` reports the true
        progress. ``restore(name)`` is the way to serve the name again.

        Draining a name that no executor could be built for is a no-op and returns
        a drained result; a name covered by the default config can be drained. A
        registered name that has not been decorated yet is drained too: an
        executor built afterwards starts closed and rejects calls.

        Args:
            name: Registry name to drain.
            timeout: Maximum seconds to wait for admitted calls. Must be >= 0.

        Returns:
            A ``DrainStatus`` snapshot taken after the wait.
        """
        if timeout < 0:
            raise ValueError("timeout must be >= 0")
        lifecycle = self._close(name)
        if lifecycle is None:
            return DrainStatus(name=name, drained=True, in_flight=0, draining=False)
        lifecycle.wait_drained(timeout)
        return self._lifecycle_snapshot(lifecycle, name)

    def _close(self, name: str) -> Optional[_InstanceLifecycle]:
        """Close the admission gate of *name* and return it."""
        with self._lock:
            lifecycle = self._lifecycles.get(name)
            if lifecycle is None:
                # A name is served when it is registered or when a default config
                # covers it; only a name that no executor could be built for is unknown
                if name not in self._configs and self._default_config is None:
                    return None
                lifecycle = _InstanceLifecycle(name)
                self._lifecycles[name] = lifecycle
            # Close under the registry lock so no executor is built for the gate
            # after it was closed; the wait itself happens without the lock.
            # The cached executors stay in place: they are closed, they still
            # answer introspection such as health_check, and restore() replaces them.
            lifecycle.close()
            return lifecycle

    async def drain_async(self, name: str, timeout: float = 30.0) -> DrainStatus:
        """Async twin of :meth:`drain` that never blocks the event loop.

        Use it from a coroutine: :meth:`drain` waits on a thread condition and
        would freeze the loop that serves the calls being drained.
        """
        if timeout < 0:
            raise ValueError("timeout must be >= 0")
        lifecycle = self._close(name)
        if lifecycle is None:
            return DrainStatus(name=name, drained=True, in_flight=0, draining=False)
        deadline = time.monotonic() + timeout
        while True:
            drained, in_flight, draining = lifecycle.snapshot()
            if drained:
                return DrainStatus(name=name, drained=True, in_flight=in_flight, draining=draining)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return DrainStatus(name=name, drained=False, in_flight=in_flight, draining=draining)
            await asyncio.sleep(min(_DRAIN_POLL, remaining))

    def drain_status(self, name: str) -> DrainStatus:
        """Current drain progress of a name, without changing anything."""
        with self._lock:
            lifecycle = self._lifecycles.get(name)
        if lifecycle is None:
            return DrainStatus(name=name, drained=True, in_flight=0, draining=False)
        return self._lifecycle_snapshot(lifecycle, name)

    def restore(self, name: str) -> None:
        """Serve a drained name again from a fresh generation.

        The next ``decorator(name)`` call builds a new executor set with new state
        and a new admission gate. Executors and decorated functions that were
        obtained earlier stay attached to the drained generation: they keep
        rejecting calls and a late finish of their admitted work cannot touch the
        new generation.

        Restoring a name that is not draining is a no-op.
        """
        with self._lock:
            lifecycle = self._lifecycles.get(name)
            if lifecycle is None or not lifecycle.draining:
                return
            self._lifecycles[name] = _InstanceLifecycle(name)
            self._drop(name)

    def get_executor(self, name: str) -> Any:
        """Get a cached executor for a named config, if one exists.

        Checks both sync and async executors. Returns None if no executor
        has been created yet for this name.
        """
        with self._lock:
            return self._executors.get(f"{name}:sync") or self._executors.get(f"{name}:async")

    def _get_executor(self, name: str, is_async: bool) -> Any:
        """Get or create a cached executor for a named config."""
        key = f"{name}:{'async' if is_async else 'sync'}"
        with self._lock:
            if key in self._executors:
                return self._executors[key]

            config = self._configs.get(name)
            if config is None:
                config = self._default_config
            if config is None:
                raise KeyError(f"No config registered for '{name}' and no default set")

            parts = self._parts.get(name)
            if parts is None:
                from pyresilience._parts import _build_parts

                parts = _build_parts(config, name)
                self._parts[name] = parts

            lifecycle = self._lifecycles.get(name)
            if lifecycle is None:
                lifecycle = _InstanceLifecycle(name)
                self._lifecycles[name] = lifecycle

            if is_async:
                from pyresilience._executor import _AsyncExecutor

                result: Any = _AsyncExecutor(config, shared=parts, lifecycle=lifecycle)
            else:
                from pyresilience._executor import _SyncExecutor

                result = _SyncExecutor(config, shared=parts, lifecycle=lifecycle)

            self._executors[key] = result
            return result

    def decorator(self, name: str) -> Callable[[F], F]:
        """Create a decorator that applies the named resilience config.

        Multiple functions decorated with the same name share the same
        circuit breaker, rate limiter, and other stateful components.
        """
        import functools
        import inspect

        def wrapper(func: F) -> F:
            if inspect.iscoroutinefunction(func):
                executor = self._get_executor(name, is_async=True)

                fn_name = func.__name__

                @functools.wraps(func)
                async def async_wrapped(*args: Any, **kwargs: Any) -> Any:
                    return await executor.execute(func, fn_name, *args, **kwargs)

                async_wrapped._executor = executor  # type: ignore[attr-defined]
                return async_wrapped  # type: ignore[return-value]
            else:
                executor = self._get_executor(name, is_async=False)
                fn_name = func.__name__

                @functools.wraps(func)
                def sync_wrapped(*args: Any, **kwargs: Any) -> Any:
                    return executor.execute(func, fn_name, *args, **kwargs)

                sync_wrapped._executor = executor  # type: ignore[attr-defined]
                return sync_wrapped  # type: ignore[return-value]

        return wrapper

    @property
    def names(self) -> list[str]:
        """List all registered config names."""
        with self._lock:
            return list(self._configs.keys())

    def unregister(self, name: str) -> bool:
        """Remove a named config. Returns True if it existed."""
        with self._lock:
            existed = name in self._configs
            self._configs.pop(name, None)
            self._drop(name)
            # A removed name forgets its drain; registering it again serves it anew
            self._lifecycles.pop(name, None)
            return existed

    def clear(self) -> None:
        """Remove all registered configs and cached executors."""
        with self._lock:
            self._configs.clear()
            self._executors.clear()
            self._parts.clear()
            self._lifecycles.clear()
            self._default_config = None
