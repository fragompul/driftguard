"""Runs the example scripts as integration tests so they can't silently rot."""

import importlib
import sys
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
sys.path.insert(0, str(EXAMPLES_DIR))


def _load(module_name: str):
    return importlib.import_module(module_name)


def test_basic_monitoring_example_detects_drift_and_alerts():
    module = _load("basic_monitoring")
    report = module.main()
    assert report.has_drift is True


def test_custom_alert_channel_example_formats_messages():
    module = _load("custom_alert_channel")
    channel = module.main()
    assert len(channel.messages) > 0
    assert all(
        msg.startswith((":warning:", ":rotating_light:", ":information_source:"))
        for msg in channel.messages
    )


def test_csv_drift_check_example_flags_drifted_features():
    module = _load("csv_drift_check")
    results = module.main()
    assert len(results) == 4
    assert any(r.drifted for r in results)
