"""Circuit rewrites must leave the unitary unchanged.

Before 0.14.1 ``CircuitSimplifier`` rewrote H(t) CX(c,t) H(t) as CX(t,c) (the
correct identity gives CZ(c,t)), emitted the replacement ahead of gates on the
control that came before the CX, and ``CommutationOptimizer`` deleted a pair
of controlled rotations whose angles summed to 2*pi (their period is 4*pi).
Every test here compares unitaries, not gate names.
"""

from __future__ import annotations

import math
import random

import pytest
from qiskit.quantum_info import Operator

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.converters.qiskit_converter import to_qiskit
from qb_compiler.ir.operations import QBGate
from qb_compiler.passes.transformation import CircuitSimplifier, CommutationOptimizer


def _circuit(n_qubits: int, gates: list[QBGate]) -> QBCircuit:
    circ = QBCircuit(n_qubits=n_qubits)
    for gate in gates:
        circ.add_gate(gate)
    return circ


def _same_unitary(a: QBCircuit, b: QBCircuit) -> bool:
    return bool(Operator(to_qiskit(a)).equiv(Operator(to_qiskit(b))))


H1 = QBGate("h", (1,))
CX01 = QBGate("cx", (0, 1))


class TestSimplifierPreservesUnitary:
    def test_h_cx_h_on_target_becomes_cz(self) -> None:
        circ = _circuit(2, [H1, CX01, H1])
        result = CircuitSimplifier().run(circ, {})

        assert result.modified is True
        assert result.circuit.gates == [QBGate("cz", (0, 1))]
        assert _same_unitary(circ, result.circuit)

    @pytest.mark.parametrize("between", ["x", "y", "h", "s", "t"])
    def test_gate_on_control_before_cx_stays_before_the_cz(self, between: str) -> None:
        circ = _circuit(2, [H1, QBGate(between, (0,)), CX01, H1])
        result = CircuitSimplifier().run(circ, {})

        assert result.circuit.gate_count == 2
        assert _same_unitary(circ, result.circuit)

    @pytest.mark.parametrize("between", ["x", "y", "h", "s", "t"])
    def test_gate_on_control_after_cx_stays_after_the_cz(self, between: str) -> None:
        circ = _circuit(2, [H1, CX01, QBGate(between, (0,)), H1])
        result = CircuitSimplifier().run(circ, {})

        assert result.circuit.gate_count == 2
        assert _same_unitary(circ, result.circuit)

    def test_x_pair_on_control_is_not_cancelled_across_the_template(self) -> None:
        x0 = QBGate("x", (0,))
        circ = _circuit(2, [H1, x0, CX01, x0, H1])
        result = CircuitSimplifier().run(circ, {})

        assert _same_unitary(circ, result.circuit)

    def test_h_on_control_is_not_matched(self) -> None:
        h0 = QBGate("h", (0,))
        circ = _circuit(2, [h0, CX01, h0])
        result = CircuitSimplifier().run(circ, {})

        assert result.modified is False

    def test_template_then_cz_cancels_to_identity(self) -> None:
        circ = _circuit(2, [H1, CX01, H1, QBGate("cz", (0, 1))])
        result = CircuitSimplifier().run(circ, {})

        assert result.circuit.gate_count == 0
        assert _same_unitary(circ, result.circuit)

    @pytest.mark.parametrize(
        ("name", "qubits"),
        [
            ("x", (0,)),
            ("y", (0,)),
            ("z", (0,)),
            ("h", (0,)),
            ("cx", (0, 1)),
            ("cz", (0, 1)),
            ("cy", (0, 1)),
            ("swap", (0, 1)),
        ],
    )
    def test_each_self_inverse_pair_cancels_to_identity(
        self, name: str, qubits: tuple[int, ...]
    ) -> None:
        gate = QBGate(name, qubits)
        circ = _circuit(2, [gate, gate])
        result = CircuitSimplifier().run(circ, {})

        assert result.circuit.gate_count == 0
        assert _same_unitary(circ, QBCircuit(n_qubits=2))

    @pytest.mark.parametrize("name", ["cx", "cy"])
    def test_reversed_pair_is_not_cancelled(self, name: str) -> None:
        circ = _circuit(2, [QBGate(name, (0, 1)), QBGate(name, (1, 0))])
        result = CircuitSimplifier().run(circ, {})

        assert result.modified is False

    def test_random_circuits_keep_their_unitary(self) -> None:
        rng = random.Random(20261222)
        one_qubit = ["h", "x", "y", "z", "s", "t"]
        two_qubit = ["cx", "cz", "cy", "swap"]
        modified = 0
        for _ in range(400):
            gates: list[QBGate] = []
            for _ in range(rng.randint(3, 14)):
                if rng.random() < 0.55:
                    gates.append(QBGate(rng.choice(one_qubit), (rng.randrange(3),)))
                else:
                    gates.append(QBGate(rng.choice(two_qubit), tuple(rng.sample(range(3), 2))))
            circ = _circuit(3, gates)
            result = CircuitSimplifier().run(circ, {})
            modified += result.modified
            assert _same_unitary(circ, result.circuit), gates
        # The comparison means nothing if the pass never fired.
        assert modified > 50


class TestCommutationOptimizerPreservesUnitary:
    @pytest.mark.parametrize("name", ["crx", "cry", "crz"])
    def test_controlled_rotations_summing_to_two_pi_are_kept(self, name: str) -> None:
        circ = _circuit(2, [QBGate(name, (0, 1), (math.pi,)), QBGate(name, (0, 1), (math.pi,))])
        result = CommutationOptimizer().run(circ, {})

        assert result.circuit.gate_count == 1
        assert result.metadata["rotations_eliminated"] == 0
        assert _same_unitary(circ, result.circuit)

    @pytest.mark.parametrize("name", ["crx", "cry", "crz"])
    @pytest.mark.parametrize("total", [4 * math.pi, -4 * math.pi, 0.0, 8 * math.pi])
    def test_controlled_rotations_summing_to_a_multiple_of_four_pi_are_removed(
        self, name: str, total: float
    ) -> None:
        first = 1.3
        circ = _circuit(2, [QBGate(name, (0, 1), (first,)), QBGate(name, (0, 1), (total - first,))])
        result = CommutationOptimizer().run(circ, {})

        assert result.circuit.gate_count == 0
        assert _same_unitary(circ, result.circuit)

    @pytest.mark.parametrize(
        "name", ["rz", "rx", "ry", "p", "u1", "rzz", "rxx", "ryy", "crz", "crx", "cry", "cp"]
    )
    @pytest.mark.parametrize(
        ("a", "b"),
        [
            (math.pi, math.pi),
            (2 * math.pi, 2 * math.pi),
            (0.3, 0.4),
            (-1.1, 1.1),
            (5.0, 4.0),
            (3 * math.pi, 3 * math.pi),
            (-math.pi, -math.pi),
        ],
    )
    def test_every_mergeable_rotation_keeps_its_unitary(
        self, name: str, a: float, b: float
    ) -> None:
        qubits = (0,) if name in {"rz", "rx", "ry", "p", "u1"} else (0, 1)
        circ = _circuit(2, [QBGate(name, qubits, (a,)), QBGate(name, qubits, (b,))])
        result = CommutationOptimizer().run(circ, {})

        assert result.modified is True
        assert _same_unitary(circ, result.circuit)

    def test_random_circuits_keep_their_unitary(self) -> None:
        rng = random.Random(20261222)
        one_qubit = ["rz", "rx", "ry", "p", "u1"]
        two_qubit = ["rzz", "rxx", "ryy", "crz", "crx", "cry", "cp"]
        angles = [math.pi, -math.pi, 2 * math.pi, math.pi / 2, 3 * math.pi, 0.37, -1.9]
        modified = 0
        for _ in range(400):
            gates: list[QBGate] = []
            for _ in range(rng.randint(3, 12)):
                roll = rng.random()
                if roll < 0.4:
                    gates.append(
                        QBGate(rng.choice(one_qubit), (rng.randrange(3),), (rng.choice(angles),))
                    )
                elif roll < 0.85:
                    # Sorted qubits so that repeats on the same pair are common.
                    pair = tuple(sorted(rng.sample(range(3), 2)))
                    gates.append(QBGate(rng.choice(two_qubit), pair, (rng.choice(angles),)))
                else:
                    gates.append(QBGate("h", (rng.randrange(3),)))
            circ = _circuit(3, gates)
            result = CommutationOptimizer().run(circ, {})
            modified += result.modified
            assert _same_unitary(circ, result.circuit), gates
        assert modified > 50
