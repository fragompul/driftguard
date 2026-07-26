from driftguard.alerts import Alert, AlertManager, InMemoryChannel


def test_alert_manager_dispatches_to_all_channels():
    channel1 = InMemoryChannel()
    channel2 = InMemoryChannel()
    manager = AlertManager([channel1, channel2])

    alert = Alert(title="test alert", severity="warning", details={"key": "value"})
    manager.dispatch(alert)

    assert channel1.sent == [alert]
    assert channel2.sent == [alert]


def test_alert_manager_defaults_to_console_channel():
    manager = AlertManager()
    assert len(manager.channels) == 1


def test_in_memory_channel_accumulates_multiple_alerts():
    channel = InMemoryChannel()
    manager = AlertManager([channel])

    manager.dispatch(Alert(title="a", severity="info"))
    manager.dispatch(Alert(title="b", severity="critical"))

    assert [a.title for a in channel.sent] == ["a", "b"]
