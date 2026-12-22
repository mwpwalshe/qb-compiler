# SPDX-License-Identifier: Apache-2.0
"""Calibration freshness reads the same age from a provider as from the snapshot it wraps.

What was wrong before: ``calibration_freshness`` read a provider's ``timestamp`` first. For a
snapshot with no timestamp, or one marked synthetic, the static provider fills that property with
a stand-in datetime, so an unknown age was reported as a measured one (zero minutes, or about two
thousand years).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from qb_compiler.calibration.models.backend_properties import BackendProperties
from qb_compiler.calibration.static_provider import StaticCalibrationProvider
from qb_compiler.passes.mapping import calibration_freshness, selection_receipt


def _snapshot(timestamp: str) -> BackendProperties:
    return BackendProperties(
        backend="test_device",
        provider="test",
        n_qubits=1,
        basis_gates=("cz",),
        coupling_map=[],
        qubit_properties=[],
        gate_properties=[],
        timestamp=timestamp,
    )


@pytest.mark.parametrize("timestamp", ["", "synthetic", "not a time"])
def test_unknown_age_is_not_reported_as_measured_through_a_provider(timestamp):
    freshness = calibration_freshness(StaticCalibrationProvider(_snapshot(timestamp)))
    assert freshness["age_minutes"] is None
    assert freshness["exceeds_default_tolerance"] is None
    assert freshness["timestamp_status"] != "measured"


@pytest.mark.parametrize("timestamp", ["", "synthetic", "not a time", "2026-01-01T00:00:00Z"])
def test_provider_and_snapshot_report_the_same_freshness(timestamp):
    now = datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc)
    snapshot = _snapshot(timestamp)
    assert calibration_freshness(
        StaticCalibrationProvider(snapshot), now=now
    ) == calibration_freshness(snapshot, now=now)


def test_synthetic_snapshot_is_labelled_synthetic_through_a_provider():
    freshness = calibration_freshness(StaticCalibrationProvider(_snapshot("synthetic")))
    assert freshness["timestamp_status"] == "synthetic"


def test_real_timestamp_is_still_measured_through_a_provider():
    now = datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc)
    freshness = calibration_freshness(
        StaticCalibrationProvider(_snapshot("2026-01-01T00:00:00")), now=now
    )
    assert freshness["timestamp_status"] == "measured"
    assert freshness["age_minutes"] == pytest.approx(10.0)
    assert freshness["exceeds_default_tolerance"] is False


def test_receipt_carries_the_unknown_age_for_a_provider():
    receipt = selection_receipt(
        {"initial_layout": {0: 0}},
        calibration=StaticCalibrationProvider(_snapshot("synthetic")),
    )
    assert receipt["calibration_freshness"]["age_minutes"] is None
