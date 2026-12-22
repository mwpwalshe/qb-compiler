"""An ideal-simulator verify run must not count as hardware accuracy.

The 0.9 changelog said ideal-simulator runs were tagged and left out of the
accuracy summary. The summary did filter on a ``runner`` field, but
``verify_viability`` never wrote one, so every simulator run was counted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from qiskit import QuantumCircuit

from qb_compiler import verify

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def bell() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


@pytest.fixture(autouse=True)
def _records_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QBC_DATA_DIR", str(tmp_path))
    # Stand in for qiskit-aer so the test does not need it installed.
    monkeypatch.setattr(verify, "_counts_via_aer", lambda mirror, shots: {"00": shots})


def test_an_ideal_simulator_run_is_left_out_of_the_summary(bell: QuantumCircuit) -> None:
    verify.verify_viability(bell, "aer", backend="ibm_fez")

    summary = verify.accuracy_summary()

    assert summary["n"] == 0
    assert summary["n_excluded_ideal_sim"] == 1


def test_an_ideal_simulator_run_is_counted_when_asked_for(bell: QuantumCircuit) -> None:
    verify.verify_viability(bell, "aer", backend="ibm_fez")

    assert verify.accuracy_summary(include_ideal_sim=True)["n"] == 1


def test_a_run_through_a_callable_is_counted(bell: QuantumCircuit) -> None:
    verify.verify_viability(bell, lambda mirror, shots: {"00": shots}, backend="ibm_fez")
    verify.verify_viability(bell, "aer", backend="ibm_fez")

    summary = verify.accuracy_summary()

    assert summary["n"] == 1
    assert summary["n_excluded_ideal_sim"] == 1
