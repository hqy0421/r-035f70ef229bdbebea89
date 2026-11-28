"""Tests for per-name registry drains, progress reporting and restore."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from pyresilience import (
    CacheConfig,
    CircuitBreakerConfig,
    DrainingError,
    DrainStatus,
    EventType,
    ResilienceConfig,
    ResilienceEvent,
    ResilienceRegistry,
    ResilienceTimeoutError,
    RetryConfig,
    TimeoutConfig,
    health_check,
)


def _registry(config: ResilienceConfig | None = None) -> ResilienceRegistry:
    registry = ResilienceRegistry()
    registry.register("svc", config or ResilienceConfig(retry=RetryConfig(max_attempts=1)))
    return registry


class TestDrainStatus:
    def test_status_before_any_drain(self) -> None:
        registry = _registry()
        status = registry.drain_status("svc")
        assert isinstance(status, DrainStatus)
        assert status.name == "svc"
        assert status.drained is True
        assert status.in_flight == 0
        assert status.draining is False

    def test_status_of_unknown_name(self) -> None:
        registry = ResilienceRegistry()
        assert registry.drain_status("missing") == DrainStatus(
            name="missing", drained=True, in_flight=0, draining=False
        )


class TestDrainSync:
    def test_rejects_new_calls_after_drain(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        assert work() == "ok"
        result = registry.drain("svc", timeout=0.0)
        assert result.drained is True
        assert result.draining is True
        with pytest.raises(DrainingError, match="'svc' is draining"):
            work()

    def test_held_executor_also_rejects(self) -> None:
        """A caller that captured the executor before the drain cannot submit."""
        registry = _registry()

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        executor = work._executor  # type: ignore[attr-defined]
        registry.drain("svc", timeout=0.0)
        with pytest.raises(DrainingError):
            executor.execute(lambda: "late", "raw")

    def test_draining_emits_event(self) -> None:
        events: list[ResilienceEvent] = []
        registry = _registry(
            ResilienceConfig(retry=RetryConfig(max_attempts=1), listeners=[events.append])
        )

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        registry.drain("svc", timeout=0.0)
        with pytest.raises(DrainingError):
            work()
        assert [e.event_type for e in events] == [EventType.DRAINING]
        assert events[0].function_name == "work"

    def test_drain_waits_for_admitted_work(self) -> None:
        registry = _registry()
        started = threading.Event()
        release = threading.Event()

        @registry.decorator("svc")
        def work() -> str:
            started.set()
            release.wait(timeout=5.0)
            return "done"

        results: list[str] = []
        thread = threading.Thread(target=lambda: results.append(work()))
        thread.start()
        assert started.wait(timeout=5.0)

        drain_result: list[DrainStatus] = []
        drain_thread = threading.Thread(
            target=lambda: drain_result.append(registry.drain("svc", timeout=5.0))
        )
        drain_thread.start()

        # The drain must still be blocked while the call runs
        time.sleep(0.05)
        assert drain_thread.is_alive()
        with pytest.raises(DrainingError):
            work()

        release.set()
        thread.join(timeout=5.0)
        drain_thread.join(timeout=5.0)

        assert results == ["done"]
        assert drain_result[0].drained is True
        assert drain_result[0].in_flight == 0

    def test_timeout_keeps_counting_until_the_call_leaves(self) -> None:
        registry = _registry()
        started = threading.Event()
        release = threading.Event()

        @registry.decorator("svc")
        def work() -> str:
            started.set()
            release.wait(timeout=5.0)
            return "done"

        thread = threading.Thread(target=work)
        thread.start()
        assert started.wait(timeout=5.0)

        result = registry.drain("svc", timeout=0.02)
        assert result.drained is False
        assert result.in_flight == 1
        assert result.draining is True

        # The generation stays closed and keeps reporting the same call
        with pytest.raises(DrainingError):
            work()
        assert registry.drain_status("svc").in_flight == 1
        assert registry.drain("svc", timeout=0.01).drained is False

        release.set()
        thread.join(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while registry.drain_status("svc").in_flight and time.monotonic() < deadline:
            time.sleep(0.005)
        assert registry.drain_status("svc").drained is True

    def test_other_names_keep_working(self) -> None:
        registry = ResilienceRegistry()
        config = ResilienceConfig(retry=RetryConfig(max_attempts=1))
        registry.register("a", config)
        registry.register("b", config)

        @registry.decorator("a")
        def call_a() -> str:
            return "a"

        @registry.decorator("b")
        def call_b() -> str:
            return "b"

        registry.drain("a", timeout=0.0)
        with pytest.raises(DrainingError):
            call_a()
        assert call_b() == "b"
        assert registry.drain_status("b").draining is False

    def test_cached_result_is_not_served_while_draining(self) -> None:
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                cache=CacheConfig(max_size=10, ttl=60.0),
            )
        )

        @registry.decorator("svc")
        def work(x: int) -> int:
            return x * 2

        assert work(2) == 4
        registry.drain("svc", timeout=0.0)
        # The cache would answer, but a drained instance must not start work
        with pytest.raises(DrainingError):
            work(2)

    def test_drain_unknown_name_is_a_noop(self) -> None:
        registry = ResilienceRegistry()
        result = registry.drain("missing", timeout=0.0)
        assert result == DrainStatus(name="missing", drained=True, in_flight=0, draining=False)

    def test_drain_name_served_by_the_default_config(self) -> None:
        registry = ResilienceRegistry()
        registry.set_default(ResilienceConfig(retry=RetryConfig(max_attempts=1)))
        assert registry.drain("svc", timeout=0.0).draining is True

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        with pytest.raises(DrainingError):
            work()

    def test_negative_timeout_is_rejected(self) -> None:
        registry = _registry()
        with pytest.raises(ValueError, match="timeout must be >= 0"):
            registry.drain("svc", timeout=-1.0)

    def test_drain_before_decoration_starts_closed(self) -> None:
        registry = _registry()
        assert registry.drain("svc", timeout=0.0).draining is True

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        with pytest.raises(DrainingError):
            work()

    def test_register_does_not_silently_resume_a_drained_name(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        registry.drain("svc", timeout=0.0)
        registry.register("svc", ResilienceConfig(retry=RetryConfig(max_attempts=2)))
        with pytest.raises(DrainingError):
            work()

    def test_unregister_forgets_the_drain(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        def old() -> str:
            return "old"

        registry.drain("svc", timeout=0.0)
        assert registry.unregister("svc") is True
        assert registry.drain_status("svc").draining is False

        registry.register("svc", ResilienceConfig(retry=RetryConfig(max_attempts=1)))

        @registry.decorator("svc")
        def new() -> str:
            return "new"

        assert new() == "new"

    def test_health_check_reports_draining(self) -> None:
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                circuit_breaker=CircuitBreakerConfig(failure_threshold=2),
            )
        )

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        work()
        registry.drain("svc", timeout=0.0)
        status = health_check(registry)
        assert status["svc"]["draining"] == {"drained": True, "in_flight": 0}
        assert status["svc"]["circuit_breaker"]["state"] == "closed"

    def test_timed_out_sync_worker_is_counted_until_it_leaves(self) -> None:
        """A sync timeout releases the caller but the worker may still run."""
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                timeout=TimeoutConfig(seconds=0.05),
            )
        )
        release = threading.Event()

        @registry.decorator("svc")
        def blocking() -> str:
            release.wait(timeout=5.0)
            return "ok"

        with pytest.raises(ResilienceTimeoutError):
            blocking()

        result = registry.drain("svc", timeout=0.02)
        assert result.drained is False
        assert result.in_flight == 1

        release.set()
        deadline = time.monotonic() + 5.0
        while registry.drain_status("svc").in_flight and time.monotonic() < deadline:
            time.sleep(0.005)
        assert registry.drain_status("svc").drained is True

    def test_streamed_result_is_counted_until_consumed(self) -> None:
        """A streamed result outlives the call: the drain waits for the consumer."""
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                timeout=TimeoutConfig(seconds=5.0, stream_idle_seconds=5.0),
            )
        )

        @registry.decorator("svc")
        def stream() -> Any:
            return iter([1, 2, 3])

        result = stream()
        assert registry.drain_status("svc").in_flight == 1
        assert registry.drain("svc", timeout=0.02).drained is False

        assert list(result) == [1, 2, 3]
        deadline = time.monotonic() + 5.0
        while registry.drain_status("svc").in_flight and time.monotonic() < deadline:
            time.sleep(0.005)
        assert registry.drain_status("svc").drained is True

    def test_abandoned_stream_releases_its_hold(self) -> None:
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                timeout=TimeoutConfig(seconds=5.0, stream_idle_seconds=5.0),
            )
        )

        @registry.decorator("svc")
        def stream() -> Any:
            return iter([1, 2, 3])

        result = stream()
        assert registry.drain_status("svc").in_flight == 1
        del result
        deadline = time.monotonic() + 5.0
        while registry.drain_status("svc").in_flight and time.monotonic() < deadline:
            time.sleep(0.005)
        assert registry.drain_status("svc").drained is True

    def test_stream_that_raises_releases_its_hold(self) -> None:
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                timeout=TimeoutConfig(seconds=5.0, stream_idle_seconds=5.0),
            )
        )

        @registry.decorator("svc")
        def stream() -> Any:
            def items() -> Any:
                yield 1
                raise ValueError("broken stream")

            return items()

        result = stream()
        assert next(result) == 1
        with pytest.raises(ValueError, match="broken stream"):
            next(result)
        deadline = time.monotonic() + 5.0
        while registry.drain_status("svc").in_flight and time.monotonic() < deadline:
            time.sleep(0.005)
        assert registry.drain_status("svc").drained is True


class TestRestore:
    def test_restore_resumes_a_drained_name(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        def old() -> str:
            return "old"

        registry.drain("svc", timeout=0.0)
        registry.restore("svc")

        @registry.decorator("svc")
        def new() -> str:
            return "new"

        assert new() == "new"
        # The old decorated function stays attached to the drained generation
        with pytest.raises(DrainingError):
            old()
        assert registry.drain_status("svc").draining is False

    def test_restore_of_a_serving_name_is_a_noop(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        def work() -> str:
            return "ok"

        executor = work._executor  # type: ignore[attr-defined]
        registry.restore("svc")
        assert registry.get_executor("svc") is executor
        assert work() == "ok"

    def test_late_finish_does_not_rewrite_new_state(self) -> None:
        """A call admitted by the old generation cannot touch the new one."""
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                circuit_breaker=CircuitBreakerConfig(failure_threshold=1, recovery_timeout=60.0),
            )
        )
        started = threading.Event()
        release = threading.Event()

        @registry.decorator("svc")
        def old_call() -> str:
            started.set()
            release.wait(timeout=5.0)
            raise ValueError("late failure")

        errors: list[BaseException] = []

        def run_old() -> None:
            try:
                old_call()
            except BaseException as exc:
                errors.append(exc)

        thread = threading.Thread(target=run_old)
        thread.start()
        assert started.wait(timeout=5.0)

        assert registry.drain("svc", timeout=0.01).drained is False
        registry.restore("svc")

        @registry.decorator("svc")
        def new_call() -> str:
            return "ok"

        assert new_call() == "ok"

        # The old call fails now and would open the old circuit breaker
        release.set()
        thread.join(timeout=5.0)
        assert len(errors) == 1
        assert isinstance(errors[0], ValueError)

        # The new generation is untouched: its breaker is closed
        assert new_call() == "ok"
        executor = new_call._executor  # type: ignore[attr-defined]
        assert executor._circuit_breaker.state.value == "closed"
        assert registry.drain_status("svc").in_flight == 0

    def test_late_finish_after_restore_does_not_change_new_in_flight(self) -> None:
        registry = _registry()
        started = threading.Event()
        release = threading.Event()

        @registry.decorator("svc")
        def old_call() -> str:
            started.set()
            release.wait(timeout=5.0)
            return "old"

        thread = threading.Thread(target=old_call)
        thread.start()
        assert started.wait(timeout=5.0)
        registry.drain("svc", timeout=0.01)
        registry.restore("svc")

        @registry.decorator("svc")
        def new_call() -> str:
            return "new"

        assert new_call() == "new"
        assert registry.drain_status("svc").in_flight == 0

        release.set()
        thread.join(timeout=5.0)
        assert registry.drain_status("svc").in_flight == 0


class TestDrainAsync:
    async def test_rejects_new_calls_after_drain(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        async def work() -> str:
            return "ok"

        assert await work() == "ok"
        result = registry.drain("svc", timeout=0.0)
        assert result.drained is True
        with pytest.raises(DrainingError, match="'svc' is draining"):
            await work()

    async def test_held_executor_also_rejects(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        async def work() -> str:
            return "ok"

        executor = work._executor  # type: ignore[attr-defined]
        registry.drain("svc", timeout=0.0)

        async def raw() -> str:
            return "late"

        with pytest.raises(DrainingError):
            await executor.execute(raw, "raw")

    async def test_drain_waits_for_admitted_work(self) -> None:
        registry = _registry()
        started = asyncio.Event()
        release = asyncio.Event()

        @registry.decorator("svc")
        async def work() -> str:
            started.set()
            await release.wait()
            return "done"

        task = asyncio.create_task(work())
        await started.wait()

        drain_task = asyncio.create_task(registry.drain_async("svc", 5.0))
        await asyncio.sleep(0.05)
        assert not drain_task.done()
        with pytest.raises(DrainingError):
            await work()

        release.set()
        assert await task == "done"
        assert (await drain_task).drained is True

    async def test_drain_async_does_not_block_the_loop(self) -> None:
        """The async drain must leave the loop free to finish the drained call."""
        registry = _registry()
        started = asyncio.Event()
        release = asyncio.Event()

        @registry.decorator("svc")
        async def work() -> str:
            started.set()
            await release.wait()
            return "done"

        task = asyncio.create_task(work())
        await started.wait()
        drain_task = asyncio.create_task(registry.drain_async("svc", 5.0))
        await asyncio.sleep(0.01)
        assert not drain_task.done()
        release.set()
        assert await task == "done"
        assert (await drain_task).drained is True

    async def test_drain_async_timeout(self) -> None:
        registry = _registry()
        started = asyncio.Event()
        release = asyncio.Event()

        @registry.decorator("svc")
        async def work() -> str:
            started.set()
            await release.wait()
            return "done"

        task = asyncio.create_task(work())
        await started.wait()
        result = await registry.drain_async("svc", 0.02)
        assert result.drained is False
        assert result.in_flight == 1

        release.set()
        assert await task == "done"

    async def test_drain_async_unknown_and_negative(self) -> None:
        registry = ResilienceRegistry()
        assert (await registry.drain_async("missing", 0.0)).drained is True
        with pytest.raises(ValueError, match="timeout must be >= 0"):
            await registry.drain_async("missing", -1.0)

    async def test_timeout_keeps_counting_until_the_call_leaves(self) -> None:
        registry = _registry()
        started = asyncio.Event()
        release = asyncio.Event()

        @registry.decorator("svc")
        async def work() -> str:
            started.set()
            await release.wait()
            return "done"

        task = asyncio.create_task(work())
        await started.wait()

        result = await asyncio.to_thread(registry.drain, "svc", 0.02)
        assert result.drained is False
        assert result.in_flight == 1

        release.set()
        assert await task == "done"
        deadline = time.monotonic() + 5.0
        while registry.drain_status("svc").in_flight and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert registry.drain_status("svc").drained is True

    async def test_shared_sync_and_async_gate(self) -> None:
        """The sync and the async executor of one name share the gate."""
        registry = _registry()

        @registry.decorator("svc")
        def sync_call() -> str:
            return "sync"

        @registry.decorator("svc")
        async def async_call() -> str:
            return "async"

        registry.drain("svc", timeout=0.0)
        with pytest.raises(DrainingError):
            sync_call()
        with pytest.raises(DrainingError):
            await async_call()

    async def test_streamed_result_is_counted_until_consumed(self) -> None:
        registry = _registry(
            ResilienceConfig(
                retry=RetryConfig(max_attempts=1),
                timeout=TimeoutConfig(seconds=5.0, stream_idle_seconds=5.0),
            )
        )

        @registry.decorator("svc")
        async def stream() -> Any:
            async def items() -> Any:
                for item in (1, 2, 3):
                    yield item

            return items()

        result = await stream()
        assert registry.drain_status("svc").in_flight == 1
        assert (await registry.drain_async("svc", 0.02)).drained is False

        collected = [item async for item in result]
        assert collected == [1, 2, 3]
        deadline = time.monotonic() + 5.0
        while registry.drain_status("svc").in_flight and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        assert registry.drain_status("svc").drained is True

    async def test_restore_resumes_async_calls(self) -> None:
        registry = _registry()

        @registry.decorator("svc")
        async def old() -> str:
            return "old"

        registry.drain("svc", timeout=0.0)
        registry.restore("svc")

        @registry.decorator("svc")
        async def new() -> str:
            return "new"

        assert await new() == "new"
        with pytest.raises(DrainingError):
            await old()
