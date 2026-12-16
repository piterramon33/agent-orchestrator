"""Prometheus metrics, served by the API at GET /metrics.

Runs execute in Celery worker processes, so counters kept in memory there would never reach
the API. Run metrics are therefore read from Postgres on each scrape (`RunMetrics`): they are
right however many workers there are, and survive restarts. Only the HTTP metrics live in
memory, in the API process (one uvicorn process; with several, use one scrape target each).

Labels are only ever statuses, nodes, models and routes - never run ids or user names - so
the number of series stays small.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime

from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import (
    CounterMetricFamily,
    GaugeMetricFamily,
    HistogramMetricFamily,
    Metric,
)
from sqlalchemy import case, func, select

from orchestrator.db import USAGE_FIELDS, Approval, Run, RunStore, Step

# Seconds. Approvals wait for people, so the buckets run from a minute to a day.
APPROVAL_WAIT_BUCKETS = (60, 300, 900, 3600, 4 * 3600, 24 * 3600)
# Milliseconds, as the step log stores them.
STEP_DURATION_BUCKETS_MS = (100, 500, 1000, 5000, 15000, 60000, 300000)


def _aware(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


class RunMetrics:
    """A Prometheus collector over the run store. Pass it to generate_latest()."""

    def __init__(self, store: RunStore) -> None:
        self.store = store

    def collect(self) -> Iterator[Metric]:
        with self.store.Session() as s:
            yield from self._runs(s)
            yield from self._approvals(s)
            yield from self._steps(s)
            yield from self._tokens(s)

    def _runs(self, s) -> Iterator[Metric]:
        runs = GaugeMetricFamily("orchestrator_runs", "Runs by current status.", labels=["status"])
        for status, count in s.execute(select(Run.status, func.count()).group_by(Run.status)):
            runs.add_metric([status], count)
        yield runs

    def _approvals(self, s) -> Iterator[Metric]:
        pending, oldest = s.execute(
            select(func.count(), func.min(Run.approval_requested_at)).where(
                Run.status == "awaiting_approval"
            )
        ).one()
        yield GaugeMetricFamily(
            "orchestrator_approvals_pending", "Runs waiting for a reviewer.", value=pending
        )
        age = (datetime.now(UTC) - _aware(oldest)).total_seconds() if oldest else 0.0
        yield GaugeMetricFamily(
            "orchestrator_approval_oldest_pending_seconds",
            "How long the longest-waiting approval has waited (0 when none is pending).",
            value=max(0.0, age),
        )

        decided = CounterMetricFamily(
            "orchestrator_approvals", "Approval decisions recorded.", labels=["decision"]
        )
        waits: list[float] = []
        counts = {"approved": 0, "rejected": 0}
        for approved, requested_at, decided_at in s.execute(
            select(Approval.approved, Approval.requested_at, Approval.decided_at)
        ):
            counts["approved" if approved else "rejected"] += 1
            if requested_at and decided_at:
                waits.append((_aware(decided_at) - _aware(requested_at)).total_seconds())
        for decision, count in counts.items():
            decided.add_metric([decision], count)
        yield decided
        yield _histogram(
            "orchestrator_approval_wait_seconds",
            "Time from an approval request to the reviewer's decision.",
            waits,
            APPROVAL_WAIT_BUCKETS,
        )

    def _steps(self, s) -> Iterator[Metric]:
        bucket_columns = [
            func.sum(case((Step.duration_ms <= b, 1), else_=0)) for b in STEP_DURATION_BUCKETS_MS
        ]
        query = (
            select(
                Step.node,
                func.count(),
                func.coalesce(func.sum(Step.duration_ms), 0),
                func.sum(case((Step.status == "error", 1), else_=0)),
                *bucket_columns,
            )
            .where(Step.duration_ms.is_not(None))
            .group_by(Step.node)
        )
        durations = HistogramMetricFamily(
            "orchestrator_step_duration_seconds",
            "Time each graph node took, from the step log.",
            labels=["node"],
        )
        errors = CounterMetricFamily(
            "orchestrator_step_errors", "Graph node executions that raised.", labels=["node"]
        )
        for node, count, total_ms, failed, *in_bucket in s.execute(query):
            buckets = [
                (str(b / 1000), int(n or 0))
                for b, n in zip(STEP_DURATION_BUCKETS_MS, in_bucket, strict=True)
            ]
            buckets.append(("+Inf", count))
            durations.add_metric([node], buckets, sum_value=(total_ms or 0) / 1000)
            errors.add_metric([node], int(failed or 0))
        yield durations
        yield errors

    def _tokens(self, s) -> Iterator[Metric]:
        totals: dict[tuple[str, str], int] = defaultdict(int)
        for (usage,) in s.execute(select(Run.usage).where(Run.usage.is_not(None))):
            for model, counts in (usage or {}).items():
                for field in USAGE_FIELDS:
                    totals[(model, field.removesuffix("_tokens"))] += int(counts.get(field) or 0)
        tokens = CounterMetricFamily(
            "orchestrator_claude_tokens",
            "Claude tokens used by all runs, by model and kind.",
            labels=["model", "kind"],
        )
        for (model, kind), count in sorted(totals.items()):
            tokens.add_metric([model, kind], count)
        yield tokens


def _histogram(
    name: str, doc: str, values: list[float], bounds: tuple[float, ...]
) -> HistogramMetricFamily:
    buckets = [(str(float(b)), sum(1 for v in values if v <= b)) for b in bounds]
    buckets.append(("+Inf", len(values)))
    return HistogramMetricFamily(name, doc, buckets=buckets, sum_value=sum(values))


class HttpMetrics:
    """Request counts and latency, kept in the API process."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)
        self.requests = Counter(
            "orchestrator_http_requests",
            "HTTP requests handled, by route and status code.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "orchestrator_http_request_duration_seconds",
            "HTTP request latency, by route.",
            ["method", "route"],
            registry=self.registry,
        )

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        self.requests.labels(method, route, str(status)).inc()
        self.latency.labels(method, route).observe(seconds)
