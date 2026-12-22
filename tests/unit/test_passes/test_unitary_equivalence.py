"""Every rewrite rule must preserve the circuit's unitary, up to global phase.

The earlier tests for these passes checked gate names and counts. A rule can
emit the expected names and still implement a different operation, which is
how the defects reported in issues #41 and #42 shipped. These tests compare
operators instead.
"""

from __future__ import annotations

import random

import pytest
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator

from qb_compiler.compiler import GateOp, QBCompiler, _BasisTranslationPass
from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBGate
from qb_compiler.passes.transformation.gate_decomposition import GateDecompositionPass
from qb_compiler.qiskit_plugin.transformation_passes import QBGateCancellation

IBM_CX = ("cx", "rz", "sx", "x", "id")
IBM_ECR = ("ecr", "rz", "sx", "x", "id")
ECR_NO_X = ("ecr", "rz", "sx")
RIGETTI = ("cz", "rx", "rz")
IBM_CZ = ("cz", "rz", "sx", "x", "id")


def _to_qiskit(gates: list, n_qubits: int) -> QuantumCircuit:
    """Build a Qiskit circuit from objects carrying name, qubits and params."""
    qc = QuantumCircuit(n_qubits)
    for g in gates:
        getattr(qc, g.name)(*g.params, *g.qubits)
    return qc


def _reference(name: str, qubits: tuple[int, ...], n_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits)
    getattr(qc, name)(*qubits)
    return qc


def _equiv(a: QuantumCircuit, b: QuantumCircuit) -> bool:
    return bool(Operator(a).equiv(Operator(b)))


# ── GateDecompositionPass (issue #41) ───────────────────────────────────


@pytest.mark.parametrize(
    ("gate", "qubits", "basis"),
    [
        ("h", (0,), IBM_CX),
        ("h", (0,), IBM_ECR),
        ("h", (0,), RIGETTI),
        ("cx", (0, 1), IBM_ECR),
        ("cx", (1, 0), IBM_ECR),
        ("cx", (0, 1), ECR_NO_X),
        ("cx", (1, 0), ECR_NO_X),
        ("swap", (0, 1), IBM_CX),
        ("swap", (0, 1), IBM_ECR),
        ("ccx", (0, 1, 2), IBM_CX),
        ("ccx", (2, 0, 1), IBM_CX),
        ("ccx", (0, 1, 2), IBM_ECR),
        ("ccx", (0, 1, 2), ("cx", "h", "rz")),
    ],
)
def test_gate_decomposition_pass_preserves_unitary(
    gate: str, qubits: tuple[int, ...], basis: tuple[str, ...]
) -> None:
    n = len(qubits)
    circ = QBCircuit(n)
    circ.add_gate(QBGate(name=gate, qubits=qubits))

    result = GateDecompositionPass(target_basis=basis).run(circ, {})
    out = result.circuit.gates

    assert all(g.name in basis for g in out), [g.name for g in out]
    assert _equiv(_to_qiskit(out, n), _reference(gate, qubits, n))


def test_ibm_h_rule_is_self_inverse() -> None:
    """Applying the decomposed H twice is the identity, as H is.

    The pre-0.14.1 rule used rz(pi) and gave X when applied twice.
    """
    rule = GateDecompositionPass(target_basis=IBM_CX)._decompose_h((0,))
    twice = _to_qiskit([*rule, *rule], 1)
    assert _equiv(twice, QuantumCircuit(1))


def test_cx_to_ecr_needs_single_qubit_gates_in_basis() -> None:
    """A basis with ecr but no sx/rz cannot express CX: refuse, do not guess."""
    with pytest.raises(ValueError, match="Cannot decompose 'cx'"):
        GateDecompositionPass(target_basis=("ecr",))._decompose_cx((0, 1))


# ── QBCompiler's basis translation (default compile path) ───────────────


@pytest.mark.parametrize(
    ("gate", "qubits", "basis"),
    [
        ("h", (0,), IBM_CX),
        ("h", (0,), RIGETTI),
        ("cx", (0, 1), RIGETTI),
        ("cx", (1, 0), RIGETTI),
        ("cx", (0, 1), IBM_CZ),
        ("cx", (0, 1), ("cz", "h")),
        ("cz", (0, 1), IBM_CX),
        ("cz", (0, 1), ("cx", "rx", "rz")),
        ("x", (0,), RIGETTI),
        ("x", (0,), ("cz", "rz", "sx")),
        ("sx", (0,), RIGETTI),
    ],
)
def test_basis_translation_rule_preserves_unitary(
    gate: str, qubits: tuple[int, ...], basis: tuple[str, ...]
) -> None:
    n = len(qubits)
    out = _BasisTranslationPass._decompose(GateOp(gate, qubits), set(basis))

    assert all(op.name in basis for op in out), [op.name for op in out]
    assert _equiv(_to_qiskit(out, n), _reference(gate, qubits, n))


@pytest.mark.parametrize("backend", ["rigetti_ankaa", "ibm_fez"])
def test_compile_bell_preserves_unitary_on_backend(backend: str) -> None:
    """End to end through QBCompiler: H then CX, compared on the mapped qubits."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)

    result = QBCompiler.from_backend(backend).compile(qc)
    ops = [op for op in result.compiled_circuit.ops if op.name not in ("measure", "barrier")]
    used = sorted({q for op in ops for q in op.qubits})
    assert len(used) == 2
    index = {q: i for i, q in enumerate(used)}
    layout = result.initial_layout
    assert layout is not None

    compiled = QuantumCircuit(2)
    for op in ops:
        getattr(compiled, op.name)(*op.params, *(index[q] for q in op.qubits))

    expected = QuantumCircuit(2)
    expected.h(index[layout[0]])
    expected.cx(index[layout[0]], index[layout[1]])
    assert _equiv(compiled, expected)


# ── QBGateCancellation (issue #42) ──────────────────────────────────────


def _cancel(qc: QuantumCircuit, **kwargs: int) -> QuantumCircuit:
    return dag_to_circuit(QBGateCancellation(**kwargs).run(circuit_to_dag(qc)))


@pytest.mark.parametrize(("run_length", "expected"), [(1, 1), (2, 0), (3, 1), (4, 0), (5, 1)])
def test_cancellation_run_of_h_keeps_parity(run_length: int, expected: int) -> None:
    """H-H-H used to raise DAGCircuitError; an odd run leaves one H."""
    qc = QuantumCircuit(1)
    for _ in range(run_length):
        qc.h(0)

    out = _cancel(qc)

    assert out.count_ops().get("h", 0) == expected
    assert _equiv(out, qc)


def test_cancellation_leaves_cx_separated_on_one_qubit() -> None:
    """CX(0,1) - H(1) - CX(0,1): adjacent on qubit 0 only, so nothing cancels."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.h(1)
    qc.cx(0, 1)

    out = _cancel(qc)

    assert dict(out.count_ops()) == {"cx": 2, "h": 1}
    assert _equiv(out, qc)


def test_cancellation_leaves_cx_separated_on_control() -> None:
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.x(0)
    qc.cx(0, 1)

    out = _cancel(qc)

    assert out.count_ops()["cx"] == 2
    assert _equiv(out, qc)


def test_cancellation_removes_truly_adjacent_pairs() -> None:
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(0, 1)
    qc.swap(1, 2)
    qc.swap(1, 2)
    qc.z(2)
    qc.z(2)
    qc.h(0)

    out = _cancel(qc)

    assert dict(out.count_ops()) == {"h": 1}
    assert _equiv(out, qc)


def test_cancellation_does_not_cancel_reversed_cx() -> None:
    """CX(0,1) then CX(1,0) are different gates."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cx(1, 0)

    out = _cancel(qc)

    assert out.count_ops()["cx"] == 2
    assert _equiv(out, qc)


def test_cancellation_nested_pairs_need_a_second_sweep() -> None:
    """H X X H: the inner pair goes first, which exposes the outer pair."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.x(0)
    qc.h(0)

    assert dict(_cancel(qc, max_iterations=1).count_ops()) == {"h": 2}
    assert dict(_cancel(qc).count_ops()) == {}


def test_cancellation_does_not_cross_a_measurement() -> None:
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    qc.x(0)

    out = _cancel(qc)

    assert out.count_ops()["x"] == 2


@pytest.mark.parametrize("seed", range(40))
def test_cancellation_preserves_unitary_on_random_circuits(seed: int) -> None:
    """Dense random circuits over the cancellable gate set, 3 qubits."""
    rng = random.Random(seed)
    qc = QuantumCircuit(3)
    for _ in range(30):
        name = rng.choice(["h", "x", "y", "z", "cx", "cz", "swap"])
        if name in ("cx", "cz", "swap"):
            a, b = rng.sample(range(3), 2)
            getattr(qc, name)(a, b)
        else:
            getattr(qc, name)(rng.randrange(3))

    out = _cancel(qc, max_iterations=10)

    assert _equiv(out, qc)
    assert out.size() <= qc.size()


# ── QBCalibrationPass carried its own copy of the cancellation logic ────


def test_calibration_pass_cancellation_matches_the_fixed_pass() -> None:
    """The copy inside QBCalibrationPass had both #42 faults; it now delegates."""
    from qb_compiler.qiskit_plugin.calibration_pass import _cancel_self_inverse

    separated = QuantumCircuit(2)
    separated.cx(0, 1)
    separated.h(1)
    separated.cx(0, 1)
    out = dag_to_circuit(_cancel_self_inverse(circuit_to_dag(separated)))
    assert dict(out.count_ops()) == {"cx": 2, "h": 1}
    assert _equiv(out, separated)

    odd_run = QuantumCircuit(1)
    for _ in range(3):
        odd_run.h(0)
    out = dag_to_circuit(_cancel_self_inverse(circuit_to_dag(odd_run)))
    assert dict(out.count_ops()) == {"h": 1}
