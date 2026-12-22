"""Idle qubits through the Cirq and PennyLane readers.

Both readers keep only the qubits something acts on and number them from
zero, so a four-qubit circuit with a gate on qubits 1 and 3 came back as a
two-qubit circuit with the gate on 0 and 1, and nothing said so. The default
is unchanged and now documented; an explicit order keeps the numbering.
"""

from __future__ import annotations

import pytest

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBGate

cirq = pytest.importorskip("cirq")
qml = pytest.importorskip("pennylane")

from qb_compiler.ir.converters.cirq_converter import from_cirq, to_cirq  # noqa: E402
from qb_compiler.ir.converters.pennylane_converter import (  # noqa: E402
    from_pennylane,
    to_pennylane,
)


def _sparse() -> QBCircuit:
    circ = QBCircuit(n_qubits=4)
    circ.add_gate(QBGate("cx", (1, 3)))
    return circ


def test_cirq_round_trip_keeps_idle_qubits_with_a_qubit_order() -> None:
    back = from_cirq(to_cirq(_sparse()), qubit_order=cirq.LineQubit.range(4))

    assert back.n_qubits == 4
    assert [(g.name, g.qubits) for g in back.gates] == [("cx", (1, 3))]


def test_cirq_default_still_compacts() -> None:
    back = from_cirq(to_cirq(_sparse()))

    assert back.n_qubits == 2
    assert [(g.name, g.qubits) for g in back.gates] == [("cx", (0, 1))]


def test_cirq_qubit_order_must_cover_the_circuit() -> None:
    with pytest.raises(ValueError, match="qubit_order"):
        from_cirq(to_cirq(_sparse()), qubit_order=cirq.LineQubit.range(2))


def test_pennylane_round_trip_keeps_idle_wires_with_a_wire_order() -> None:
    back = from_pennylane(to_pennylane(_sparse()), wire_order=range(4))

    assert back.n_qubits == 4
    assert [(g.name, g.qubits) for g in back.gates] == [("cx", (1, 3))]


def test_pennylane_default_still_compacts() -> None:
    back = from_pennylane(to_pennylane(_sparse()))

    assert back.n_qubits == 2
    assert [(g.name, g.qubits) for g in back.gates] == [("cx", (0, 1))]


def test_pennylane_wire_order_must_cover_the_circuit() -> None:
    with pytest.raises(ValueError, match="wire_order"):
        from_pennylane(to_pennylane(_sparse()), wire_order=[0, 1])
