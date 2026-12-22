"""ConnectivityCheck must look at every qubit of a multi-qubit gate.

Before 0.14.1 only the first two qubits of a gate were checked, so
``ccx(0, 1, 5)`` on a 0-1-2 line was reported as connected.
"""

from __future__ import annotations

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBGate
from qb_compiler.passes.analysis import ConnectivityCheck

LINE = [(0, 1), (1, 2)]
TRIANGLE = [(0, 1), (1, 2), (0, 2)]


def _check(coupling: list[tuple[int, int]], n_qubits: int, gates: list[QBGate]) -> dict:
    circ = QBCircuit(n_qubits=n_qubits)
    for gate in gates:
        circ.add_gate(gate)
    ctx: dict = {}
    ConnectivityCheck(coupling).run(circ, ctx)
    return ctx


def test_three_qubit_gate_with_third_qubit_off_the_map_is_a_violation() -> None:
    ctx = _check(LINE, 6, [QBGate("ccx", (0, 1, 5))])

    assert ctx["connectivity_satisfied"] is False
    assert ctx["violating_gates"] == [0]


def test_three_qubit_gate_on_a_line_is_a_violation() -> None:
    # The end qubits of the line are not coupled.
    ctx = _check(LINE, 3, [QBGate("ccx", (0, 1, 2))])

    assert ctx["connectivity_satisfied"] is False
    assert ctx["violating_gates"] == [0]


def test_three_qubit_gate_on_a_triangle_is_connected() -> None:
    ctx = _check(TRIANGLE, 3, [QBGate("ccx", (2, 0, 1))])

    assert ctx["connectivity_satisfied"] is True
    assert ctx["violating_gates"] == []


def test_violation_index_counts_every_gate() -> None:
    gates = [QBGate("h", (0,)), QBGate("cx", (0, 1)), QBGate("cswap", (0, 1, 2))]
    ctx = _check(LINE, 3, gates)

    assert ctx["violating_gates"] == [2]
