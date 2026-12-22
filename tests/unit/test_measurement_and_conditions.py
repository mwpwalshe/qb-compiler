"""Measurements, classical bits and conditions must survive compilation.

Before 0.14.1 the default compile path remapped gates to physical qubits and
left measurements on the logical ones, moved mid-circuit measurements to the
end, renumbered classical bits and dropped classical conditions. Each test
here failed on 0.14.0.
"""

from __future__ import annotations

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qb_compiler.compiler import (
    GateOp,
    QBCircuit,
    QBCompiler,
    _GateCancellationPass,
    _RotationMergePass,
)
from qb_compiler.config import CompilerConfig
from qb_compiler.exceptions import InvalidCircuitError
from qb_compiler.ir.circuit import QBCircuit as IRCircuit
from qb_compiler.ir.converters.qiskit_converter import (
    any_to_compiler_circuit,
    any_to_qiskit,
    from_qiskit,
    to_qiskit,
)
from qb_compiler.ir.operations import QBGate, QBMeasure

BACKENDS = ["ibm_fez", "rigetti_ankaa", "ionq_forte"]


def _measure_map(qc: QuantumCircuit) -> dict[int, int]:
    """qubit index -> clbit index for every measurement in a Qiskit circuit."""
    return {
        qc.find_bit(inst.qubits[0]).index: qc.find_bit(inst.clbits[0]).index
        for inst in qc.data
        if inst.operation.name == "measure"
    }


# ── measurements follow the layout ──────────────────────────────────────


@pytest.mark.parametrize("backend", BACKENDS)
def test_compile_measures_the_qubits_the_gates_ran_on(backend: str) -> None:
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    result = QBCompiler.from_backend(backend).compile(qc)
    layout = result.initial_layout
    assert layout is not None

    ops = result.compiled_circuit.ops
    gate_qubits = {q for op in ops if op.name not in ("measure", "barrier") for q in op.qubits}
    measured = [op.qubits[0] for op in ops if op.name == "measure"]

    assert measured == [layout[0], layout[1]]
    assert set(measured) == gate_qubits


@pytest.mark.parametrize("backend", [None, "ibm_fez"])
def test_compile_keeps_mid_circuit_measurement_in_place(backend: str | None) -> None:
    """x, measure, reset must not become x, reset, measure."""
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    qc.reset(0)

    compiler = QBCompiler.from_backend(backend) if backend else QBCompiler()
    names = [op.name for op in compiler.compile(qc).compiled_circuit.ops]

    assert names.index("measure") < names.index("reset")


# ── classical bit mapping ───────────────────────────────────────────────


def test_round_trip_keeps_the_qubit_to_clbit_map() -> None:
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 1)
    qc.measure(1, 0)

    back = any_to_qiskit(any_to_compiler_circuit(qc))

    assert _measure_map(back) == {0: 1, 1: 0}
    assert back.num_clbits == 2


@pytest.mark.parametrize("backend", [None, "ibm_fez"])
def test_compile_keeps_the_qubit_to_clbit_map(backend: str | None) -> None:
    qc = QuantumCircuit(2, 3)
    qc.x(0)
    qc.measure(0, 2)
    qc.measure(1, 0)

    compiler = QBCompiler.from_backend(backend) if backend else QBCompiler()
    result = compiler.compile(qc)
    layout = result.initial_layout or {0: 0, 1: 1}
    out = any_to_qiskit(result.compiled_circuit)

    assert _measure_map(out) == {layout[0]: 2, layout[1]: 0}
    assert out.num_clbits == 3


def test_implicit_clbits_stay_in_encounter_order() -> None:
    """A circuit built with measure_all() carries no explicit clbits and needs none."""
    circ = QBCircuit(2).h(0).cx(0, 1).measure_all()

    out = any_to_qiskit(QBCompiler().compile(circ).compiled_circuit)

    assert _measure_map(out) == {0: 0, 1: 1}


# ── classical conditions ────────────────────────────────────────────────


def _conditional_ir() -> IRCircuit:
    ir = IRCircuit(n_qubits=2, n_clbits=1)
    ir.add_measurement(0, 0)
    ir.add_gate(QBGate(name="h", qubits=(1,), condition=(0, 1.0)))
    return ir


@pytest.mark.parametrize("backend", [None, "ibm_fez", "rigetti_ankaa"])
def test_compile_keeps_a_classical_condition(backend: str | None) -> None:
    compiler = QBCompiler.from_backend(backend) if backend else QBCompiler()
    ops = compiler.compile(_conditional_ir()).compiled_circuit.ops

    after_measure = ops[[op.name for op in ops].index("measure") + 1 :]
    assert after_measure, "the conditional gate was lost"
    assert all(op.condition == (0, 1.0) for op in after_measure)


def test_to_qiskit_emits_the_condition_and_from_qiskit_reads_it_back() -> None:
    qc = to_qiskit(_conditional_ir())

    assert [inst.operation.name for inst in qc.data] == ["measure", "if_else"]
    clbit, value = qc.data[1].operation.condition
    assert qc.find_bit(clbit).index == 0
    assert value == 1

    back = list(from_qiskit(qc).iter_ops())
    assert back == [QBMeasure(0, 0), QBGate(name="h", qubits=(1,), condition=(0, 1.0))]


def test_condition_on_a_wide_register_is_refused() -> None:
    """A two-bit register compared to a value has no single-bit equivalent here."""
    q = QuantumRegister(1)
    c = ClassicalRegister(2)
    qc = QuantumCircuit(q, c)
    with qc.if_test((c, 3)):
        qc.x(0)

    with pytest.raises(InvalidCircuitError, match="condition"):
        QBCompiler().compile(qc)


def test_cancellation_does_not_pair_a_conditional_gate_with_a_plain_one() -> None:
    circ = QBCircuit(1)
    circ.ops = [GateOp("h", (0,)), GateOp("h", (0,), condition=(0, 1.0))]

    out = _GateCancellationPass().run(circ, CompilerConfig(optimization_level=1))

    assert len(out.ops) == 2


def test_rotation_merge_does_not_merge_across_a_condition() -> None:
    circ = QBCircuit(1)
    circ.ops = [GateOp("rz", (0,), (0.3,)), GateOp("rz", (0,), (0.4,), condition=(0, 1.0))]

    out = _RotationMergePass().run(circ, CompilerConfig(optimization_level=2))

    assert [(op.params, op.condition) for op in out.ops] == [((0.3,), None), ((0.4,), (0, 1.0))]


# ── operations with no qubits ───────────────────────────────────────────


def test_depth_ignores_operations_with_no_qubits() -> None:
    circ = QBCircuit(1)
    circ.ops = [GateOp("h", (0,)), GateOp("global_phase", (), (0.5,))]

    assert circ.depth == 1
