"""Temporal correlation must compare readings taken at the same time.

Before 0.14.1 readings were appended to one list per qubit, so a qubit with a
reading missing from one snapshot had every later reading shifted one place
earlier and a perfectly correlated pair could read as anti-correlated. Gate
errors were pooled per undirected edge, so the two directions of one gate
within a single snapshot were read as two points of a time series.
"""

from __future__ import annotations

import pytest

from qb_compiler.calibration.models import BackendProperties, GateProperties, QubitProperties
from qb_compiler.passes.mapping import TemporalCorrelationAnalyzer

Q0_READOUT = [0.010, 0.020, 0.012, 0.024, 0.011, 0.030]


def _readout_snapshots(missing: dict[int, set[int]]) -> list[BackendProperties]:
    """Qubit 1 always reads qubit 0 + 0.001. ``missing[q]`` lists days with no reading."""
    snaps = []
    for day, value in enumerate(Q0_READOUT):
        readings = {0: value, 1: value + 0.001}
        qubits = [
            QubitProperties(q, 100.0, 80.0, None if day in missing.get(q, set()) else readings[q])
            for q in (0, 1)
        ]
        snaps.append(
            BackendProperties(
                "d", "ibm", 2, ("cz",), [(0, 1)], qubits, [], f"2026-01-0{day + 1}T00:00:00"
            )
        )
    return snaps


def _gate_snapshot(day: int, errors: dict[tuple[str, tuple[int, int]], float]) -> BackendProperties:
    return BackendProperties(
        "d",
        "ibm",
        2,
        ("ecr",),
        [(0, 1)],
        [QubitProperties(q, 100.0, 80.0, 0.01) for q in (0, 1)],
        [GateProperties(name, qubits, err) for (name, qubits), err in errors.items()],
        f"2026-01-0{day}T00:00:00",
    )


@pytest.mark.parametrize(
    "missing",
    [
        {},
        {0: {0}},
        {0: {2}},
        {1: {3}},
        {0: {1}, 1: {4}},
        {0: {5}},
    ],
)
def test_correlated_pair_stays_correlated_when_readings_are_missing(
    missing: dict[int, set[int]],
) -> None:
    analyzer = TemporalCorrelationAnalyzer(_readout_snapshots(missing))

    assert analyzer.edge_correlation(0, 1) == pytest.approx(1.0)


def test_volatility_and_drift_use_the_readings_that_exist() -> None:
    analyzer = TemporalCorrelationAnalyzer(_readout_snapshots({0: {0}}))

    # Qubit 0 lost its first reading: drift runs from day 2 to day 6.
    assert analyzer.qubit_drift(0) == pytest.approx(Q0_READOUT[-1] - Q0_READOUT[1])
    assert analyzer.qubit_drift(1) == pytest.approx(Q0_READOUT[-1] - Q0_READOUT[0])
    assert analyzer.qubit_volatility(0) > 0


def test_two_directions_of_a_constant_gate_are_not_a_time_series() -> None:
    errors = {("cx", (0, 1)): 0.001, ("cx", (1, 0)): 0.015}
    analyzer = TemporalCorrelationAnalyzer([_gate_snapshot(day, errors) for day in (1, 2, 3)])

    assert analyzer.edge_correlation(0, 1) == 0


def test_two_gate_types_on_a_constant_edge_are_not_a_time_series() -> None:
    errors = {("cz", (0, 1)): 0.002, ("rzz", (0, 1)): 0.02}
    analyzer = TemporalCorrelationAnalyzer([_gate_snapshot(day, errors) for day in (1, 2, 3)])

    assert analyzer.edge_correlation(0, 1) == 0


def test_gate_that_changes_over_time_still_scores_the_edge() -> None:
    snaps = [
        _gate_snapshot(1, {("cx", (0, 1)): 0.001, ("cx", (1, 0)): 0.015}),
        _gate_snapshot(2, {("cx", (0, 1)): 0.001, ("cx", (1, 0)): 0.045}),
    ]
    analyzer = TemporalCorrelationAnalyzer(snaps)

    # Coefficient of variation of the direction that moved: std 0.015 / mean 0.030.
    assert analyzer.edge_correlation(0, 1) == pytest.approx(0.5)
