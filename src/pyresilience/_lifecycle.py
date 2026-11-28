"""Per-instance admission control and in-flight tracking for registry drains.

One ``_InstanceLifecycle`` belongs to one generation of a registry name. Every
executor built for that generation (the sync and the async one) shares it. A call
enters before the pipeline runs and leaves when it is really over, so a registry
can stop new work for one name and wait for the work that is already running.

"Really over" is wider than "the call returned": a sync call that timed out may
leave a worker thread running a blocking function, and a streamed result keeps
counting until the consumer stops iterating. Both take an extra hold on the
generation, so a drain never reports empty while that work is still going.

Closing a lifecycle is permanent: a drained generation never admits calls again,
even after the name was resumed with a fresh generation. That is what lets a late
finish of an old call touch only the old state.
"""

from __future__ import annotations

import threading
import time

_monotonic = time.monotonic


class _Hold:
    """One extra count on a lifecycle that can be released exactly once."""

    __slots__ = ("_lifecycle", "_lock", "_released")

    def __init__(self, lifecycle: _InstanceLifecycle) -> None:
        self._lifecycle = lifecycle
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        """Give the count back. Safe to call more than once, from any thread."""
        with self._lock:
            if self._released:
                return
            self._released = True
        self._lifecycle.exit()


class _InstanceLifecycle:
    """Admission gate and in-flight counter of one registry instance generation."""

    __slots__ = ("__weakref__", "_condition", "_count", "_draining", "name")

    def __init__(self, name: str = "", draining: bool = False) -> None:
        self.name = name
        self._condition = threading.Condition()
        self._count = 0
        self._draining = draining

    @property
    def draining(self) -> bool:
        """True once the generation stopped admitting calls."""
        with self._condition:
            return self._draining

    def snapshot(self) -> tuple[bool, int, bool]:
        """Return ``(drained, in_flight, draining)`` in one consistent read."""
        with self._condition:
            return not self._count, self._count, self._draining

    def enter(self) -> bool:
        """Admit one call, or return False when the generation is draining."""
        with self._condition:
            if self._draining:
                return False
            self._count += 1
            return True

    def hold(self) -> _Hold:
        """Count work that outlives the call that started it.

        Used for a sync call that timed out (its worker thread may still run the
        real function) and for a streamed result (still consumed after the call
        returned). The generation stays counted until the returned hold is released.
        """
        with self._condition:
            self._count += 1
        return _Hold(self)

    def exit(self) -> None:
        """Report one admitted call or held worker as finished."""
        with self._condition:
            self._count -= 1
            if not self._count:
                self._condition.notify_all()

    def close(self) -> None:
        """Stop admitting calls. Calls already admitted keep running."""
        with self._condition:
            self._draining = True
            if not self._count:
                self._condition.notify_all()

    def wait_drained(self, timeout: float) -> bool:
        """Wait up to *timeout* seconds for the in-flight count to reach zero."""
        with self._condition:
            if not self._count:
                return True
            deadline = _monotonic() + timeout
            while self._count:
                remaining = deadline - _monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True
