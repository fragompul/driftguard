"""Alerting: turns drift results into notifications.

Channels are a small interface (``NotificationChannel``) so a real
deployment can add a Slack/PagerDuty/webhook channel without touching
``DriftMonitor`` -- it only ever depends on the interface, not a
concrete channel.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

Severity = str  # "info" | "warning" | "critical"


@dataclass
class Alert:
    title: str
    severity: Severity
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class NotificationChannel(ABC):
    @abstractmethod
    def send(self, alert: Alert) -> None:
        raise NotImplementedError


class ConsoleChannel(NotificationChannel):
    """Prints alerts to stdout -- the default channel, and a reasonable
    one for a service already shipping logs to a log aggregator."""

    def send(self, alert: Alert) -> None:
        print(f"[{alert.severity.upper()}] {alert.title} :: {alert.details}")


class InMemoryChannel(NotificationChannel):
    """Collects alerts in a list instead of sending them anywhere --
    useful for tests and for a UI that polls recent alerts."""

    def __init__(self) -> None:
        self.sent: list[Alert] = []

    def send(self, alert: Alert) -> None:
        self.sent.append(alert)


class AlertManager:
    def __init__(self, channels: list[NotificationChannel] | None = None) -> None:
        self.channels = channels if channels is not None else [ConsoleChannel()]

    def dispatch(self, alert: Alert) -> None:
        for channel in self.channels:
            channel.send(alert)
