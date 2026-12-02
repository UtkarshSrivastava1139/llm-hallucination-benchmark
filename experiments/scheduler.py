"""Bounded per-provider concurrency scheduler for multi-model benchmark runs.

Provides rate-limited, concurrent execution of benchmark tasks across
multiple providers while respecting per-provider concurrency limits.
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Coroutine, Optional


@dataclass
class TaskResult:
    """Result of a single scheduled task."""
    task_id: str
    provider: str
    model: str
    success: bool
    result: Any = None
    error: Optional[str] = None


@dataclass
class SchedulerConfig:
    """Configuration for the concurrency scheduler."""
    max_concurrency: int = 4
    per_provider_concurrency: int = 2
    timeout_seconds: float = 300.0


class RequestRateLimiter:
    def __init__(
        self,
        provider_rpm_limits: dict[str, int] | None = None,
        model_rpm_limits: dict[str, int] | None = None,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ):
        self.provider_rpm_limits = self._normalize_limits(provider_rpm_limits)
        self.model_rpm_limits = self._normalize_limits(model_rpm_limits)
        self.window_seconds = float(window_seconds)
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self._windows: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = Lock()

    @staticmethod
    def _normalize_limits(limits: dict[str, int] | None) -> dict[str, int]:
        normalized = {}
        for key, value in (limits or {}).items():
            rate = int(value)
            if rate < 1:
                raise ValueError(f"Requests-per-minute limit for {key} must be positive.")
            normalized[str(key).strip().lower()] = rate
        return normalized

    def acquire(self, provider: str, model: str) -> None:
        normalized_provider = str(provider).strip().lower()
        normalized_model = str(model).strip().lower()
        limits = []
        provider_limit = self.provider_rpm_limits.get(normalized_provider)
        if provider_limit is not None:
            limits.append((("provider", normalized_provider), provider_limit))
        model_key = f"{normalized_provider}/{normalized_model}"
        model_limit = self.model_rpm_limits.get(model_key)
        if model_limit is not None:
            limits.append((("model", model_key), model_limit))
        if not limits:
            return

        while True:
            with self._lock:
                now = self.clock()
                waits = []
                for key, limit in limits:
                    timestamps = self._windows[key]
                    while timestamps and timestamps[0] <= now - self.window_seconds:
                        timestamps.popleft()
                    if len(timestamps) >= limit:
                        waits.append(
                            timestamps[0] + self.window_seconds - now
                        )
                if not waits:
                    for key, _limit in limits:
                        self._windows[key].append(now)
                    return
            self.sleep(max(waits))


class BenchmarkScheduler:
    """Bounded per-provider concurrency scheduler.
    
    Manages concurrent execution of benchmark tasks while ensuring
    no single provider is overwhelmed with too many simultaneous requests.
    """

    def __init__(self, config: Optional[SchedulerConfig] = None):
        self.config = config or SchedulerConfig()
        self._provider_semaphores: dict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(self.config.per_provider_concurrency)
        )
        self._global_semaphore = asyncio.Semaphore(self.config.max_concurrency)

    async def run_with_concurrency(
        self,
        tasks: list[dict[str, Any]],
        execute_fn: Callable[..., Coroutine],
    ) -> list[TaskResult]:
        """Execute tasks with bounded concurrency.
        
        Args:
            tasks: List of task dicts with at least 'task_id', 'provider', 'model' keys.
            execute_fn: Async callable that takes a task dict and returns a result.
            
        Returns:
            List of TaskResult objects.
        """
        if not tasks:
            return []

        max_conc = max(1, self.config.max_concurrency)
        self._global_semaphore = asyncio.Semaphore(max_conc)

        async def _run_one(task: dict[str, Any]) -> TaskResult:
            provider = task.get("provider", "unknown")
            task_id = task.get("task_id", "unknown")
            model = task.get("model", "unknown")

            async with self._global_semaphore:
                async with self._provider_semaphores[provider]:
                    try:
                        result = await asyncio.wait_for(
                            execute_fn(task),
                            timeout=self.config.timeout_seconds,
                        )
                        return TaskResult(
                            task_id=task_id,
                            provider=provider,
                            model=model,
                            success=True,
                            result=result,
                        )
                    except asyncio.TimeoutError:
                        return TaskResult(
                            task_id=task_id,
                            provider=provider,
                            model=model,
                            success=False,
                            error=f"Task timed out after {self.config.timeout_seconds}s",
                        )
                    except Exception as exc:
                        return TaskResult(
                            task_id=task_id,
                            provider=provider,
                            model=model,
                            success=False,
                            error=str(exc),
                        )

        results = await asyncio.gather(*[_run_one(t) for t in tasks])
        return list(results)

    def run_sync(
        self,
        tasks: list[dict[str, Any]],
        execute_fn: Callable[..., Coroutine],
    ) -> list[TaskResult]:
        """Synchronous wrapper for run_with_concurrency."""
        return asyncio.run(self.run_with_concurrency(tasks, execute_fn))


class ConcurrencyScheduler:
    def __init__(
        self,
        max_concurrency: int = 4,
        per_provider_limits: dict | None = None,
        per_provider_concurrency: int = 2,
        timeout_seconds: float = 300.0,
        **kwargs,
    ):
        self.max_concurrency = max(1, max_concurrency) if max_concurrency else 1
        self.per_provider_limits = per_provider_limits or {}
        self.per_provider_concurrency = per_provider_concurrency
        self.timeout_seconds = timeout_seconds

    def run(self, tasks: list[dict]):
        if not tasks:
            return []
        import concurrent.futures
        from threading import BoundedSemaphore

        global_semaphore = BoundedSemaphore(self.max_concurrency)
        provider_semaphores = {}

        def execute(task):
            provider = str(task.get("provider") or "unknown")
            limit = int(
                self.per_provider_limits.get(provider, self.per_provider_concurrency)
                or 1
            )
            limit = max(1, limit)
            semaphore = provider_semaphores.setdefault(
                provider,
                BoundedSemaphore(limit),
            )
            with global_semaphore:
                with semaphore:
                    function = task.get("fn")
                    if callable(function):
                        try:
                            return function()
                        except Exception:
                            return None
                    return task

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_concurrency
        ) as executor:
            futures = [executor.submit(execute, task) for task in tasks]
            return [future.result(timeout=self.timeout_seconds) for future in futures]

    execute = run
    run_all = run
    schedule = run


BoundedScheduler = ConcurrencyScheduler
ProviderScheduler = ConcurrencyScheduler
ExperimentScheduler = ConcurrencyScheduler


def schedule_tasks(
    tasks: list[dict],
    max_concurrency: int = 4,
    per_provider_limits: dict | None = None,
    provider_limits: dict | None = None,
    **kwargs,
):
    scheduler = ConcurrencyScheduler(
        max_concurrency=max_concurrency,
        per_provider_limits=per_provider_limits or provider_limits,
        **kwargs,
    )
    return scheduler.run(tasks)


execute_tasks = schedule_tasks
run_scheduled = schedule_tasks
