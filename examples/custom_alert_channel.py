"""Implementing a custom notification channel: `DriftMonitor` only depends
on the `NotificationChannel` interface, so wiring in Slack, PagerDuty, or
an internal incident system is a matter of implementing `.send()` -- no
changes to the monitoring pipeline itself.

Run with: python examples/custom_alert_channel.py
"""

from driftguard.alerts import Alert, AlertManager, NotificationChannel
from driftguard.dataset import generate_credit_dataset
from driftguard.monitor import DriftMonitor


class SlackStyleChannel(NotificationChannel):
    """Formats alerts the way a Slack webhook payload would look, without
    making a real network call -- swap the `print` for an HTTP POST in a
    real deployment.
    """

    def __init__(self) -> None:
        self.messages: list[str] = []

    def send(self, alert: Alert) -> None:
        emoji = {
            "info": ":information_source:",
            "warning": ":warning:",
            "critical": ":rotating_light:",
        }
        message = f"{emoji.get(alert.severity, '')} *{alert.title}* -- {alert.details}"
        self.messages.append(message)
        print(message)


def main() -> SlackStyleChannel:
    reference, _ = generate_credit_dataset(1000, seed=1, drift=False)
    current, _ = generate_credit_dataset(1000, seed=2, drift=True)

    slack_channel = SlackStyleChannel()
    monitor = DriftMonitor(alert_manager=AlertManager([slack_channel]))
    monitor.run(reference, current)

    return slack_channel


if __name__ == "__main__":
    main()
