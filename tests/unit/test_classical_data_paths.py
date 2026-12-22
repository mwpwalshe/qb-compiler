"""Classical bits and conditions in the DAG, the decomposition pass and the converters.

Each test here failed on 0.14.0, where these paths ignored classical data:
schedulers moved a conditional gate ahead of the measurement it reads,
decomposition and the Cirq and PennyLane emitters dropped conditions, and the
Cirq and PennyLane readers accepted measurements they could not represent.
"""

from __future__ import annotations

import pytest

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.dag import QBDag
from qb_compiler.ir.operations import QBGate, QBMeasure
from qb_compiler.passes.scheduling.alap_scheduler import ALAPScheduler
from qb_compiler.passes.scheduling.asap_scheduler import ASAPScheduler
from qb_compiler.passes.scheduling.noise_aware_scheduler import NoiseAwareScheduler
from qb_compiler.passes.transformation.gate_decomposition import GateDecompositionPass


def _conditional_circuit() -> QBCircuit:
    """x q0; measure q0 -> c0; (x q1 if c0 == 1); h q1; z q1."""
    circ = QBCircuit(n_qubits=2, n_clbits=1)
    circ.add_gate(QBGate("x", (0,)))
    circ.add_measurement(0, 0)
    circ.add_gate(QBGate("x", (1,), condition=(0, 1.0)))
    circ.add_gate(QBGate("h", (1,)))
    circ.add_gate(QBGate("z", (1,)))
    return circ


def _schedulers() -> list:
    return [ASAPScheduler(), ALAPScheduler(), NoiseAwareScheduler(qubit_properties=[])]


# ── DAG and schedulers ──────────────────────────────────────────────────


@pytest.mark.parametrize("scheduler", _schedulers(), ids=lambda s: s.name)
def test_scheduler_keeps_a_conditional_gate_after_the_measurement_it_reads(scheduler) -> None:
    ops = list(scheduler.run(_conditional_circuit(), {}).circuit.iter_ops())

    measure_at = next(i for i, op in enumerate(ops) if isinstance(op, QBMeasure))
    conditional_at = next(
        i for i, op in enumerate(ops) if isinstance(op, QBGate) and op.condition is not None
    )
    assert measure_at < conditional_at


@pytest.mark.parametrize("scheduler", _schedulers(), ids=lambda s: s.name)
def test_scheduler_keeps_two_writes_to_one_clbit_in_order(scheduler) -> None:
    circ = QBCircuit(n_qubits=2, n_clbits=1)
    circ.add_gate(QBGate("h", (0,)))
    circ.add_gate(QBGate("h", (0,)))
    circ.add_measurement(0, 0)
    circ.add_measurement(1, 0)

    writers = [
        op.qubit for op in scheduler.run(circ, {}).circuit.iter_ops() if isinstance(op, QBMeasure)
    ]
    assert writers == [0, 1]


def test_scheduler_keeps_a_rewrite_after_an_earlier_read() -> None:
    """measure -> c0, gate reads c0, measure again -> c0: the read sits between the writes."""
    circ = QBCircuit(n_qubits=3, n_clbits=1)
    circ.add_measurement(0, 0)
    circ.add_gate(QBGate("x", (1,), condition=(0, 1.0)))
    circ.add_measurement(2, 0)

    for scheduler in _schedulers():
        ops = list(scheduler.run(circ, {}).circuit.iter_ops())
        assert [type(op).__name__ for op in ops] == ["QBMeasure", "QBGate", "QBMeasure"]
        assert ops[0].qubit == 0 and ops[2].qubit == 2


def test_remove_node_keeps_ordering_on_every_shared_qubit() -> None:
    """cx(0,1); cz(0,1); h 0; h 1, then drop cz: both h gates still follow cx."""
    circ = QBCircuit(n_qubits=2)
    circ.add_gate(QBGate("cx", (0, 1)))
    circ.add_gate(QBGate("cz", (0, 1)))
    circ.add_gate(QBGate("h", (0,)))
    circ.add_gate(QBGate("h", (1,)))

    dag = QBDag.from_circuit(circ)
    dag.remove_node(1)
    names = [op.name for op in dag.to_circuit().iter_ops()]

    assert names[0] == "cx"
    assert sorted(names[1:]) == ["h", "h"]


# ── GateDecompositionPass ───────────────────────────────────────────────


def test_decomposition_keeps_the_condition_on_every_emitted_gate() -> None:
    circ = QBCircuit(n_qubits=2, n_clbits=1)
    circ.add_measurement(0, 0)
    circ.add_gate(QBGate("h", (1,), condition=(0, 1.0)))

    out = GateDecompositionPass(("cx", "rz", "sx", "x")).run(circ, {}).circuit

    assert [g.name for g in out.gates] == ["rz", "sx", "rz"]
    assert all(g.condition == (0, 1.0) for g in out.gates)


# ── Cirq ────────────────────────────────────────────────────────────────


def test_to_cirq_refuses_a_condition() -> None:
    pytest.importorskip("cirq")
    from qb_compiler.ir.converters.cirq_converter import to_cirq

    with pytest.raises(ValueError, match="condition"):
        to_cirq(_conditional_circuit())


def test_cirq_round_trip_keeps_classical_bits() -> None:
    """q0 sits one gate deeper than q1, so Cirq emits q1's measurement first."""
    pytest.importorskip("cirq")
    from qb_compiler.ir.converters.cirq_converter import from_cirq, to_cirq

    circ = QBCircuit(n_qubits=2, n_clbits=2)
    circ.add_gate(QBGate("x", (0,)))
    circ.add_measurement(0, 0)
    circ.add_measurement(1, 1)

    back = from_cirq(to_cirq(circ))

    assert {m.qubit: m.clbit for m in back.measurements} == {0: 0, 1: 1}


@pytest.mark.parametrize("kwargs", [{"invert_mask": (True,)}, {"confusion_map": True}])
def test_from_cirq_refuses_a_measurement_it_would_change(kwargs: dict) -> None:
    cirq = pytest.importorskip("cirq")
    import numpy as np

    from qb_compiler.ir.converters.cirq_converter import from_cirq

    q = cirq.LineQubit(0)
    if "confusion_map" in kwargs:
        kwargs = {"confusion_map": {(0,): np.array([[0.0, 1.0], [1.0, 0.0]])}}

    with pytest.raises(ValueError, match="measurement"):
        from_cirq(cirq.Circuit([cirq.measure(q, key="m", **kwargs)]))


# ── PennyLane ───────────────────────────────────────────────────────────


def test_from_pennylane_refuses_an_observable_outside_the_z_basis() -> None:
    qml = pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import from_pennylane

    tape = qml.tape.QuantumTape([qml.Hadamard(0)], [qml.expval(qml.PauliX(0))])

    with pytest.raises(ValueError, match="observable"):
        from_pennylane(tape)


def test_from_pennylane_accepts_a_z_observable() -> None:
    qml = pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import from_pennylane

    tape = qml.tape.QuantumTape([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])

    assert [m.qubit for m in from_pennylane(tape).measurements] == [0]


def test_from_pennylane_reads_a_wireless_sample_as_every_wire() -> None:
    qml = pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import from_pennylane

    tape = qml.tape.QuantumTape([qml.Hadamard(0), qml.CNOT([0, 1])], [qml.sample()])

    assert [(m.qubit, m.clbit) for m in from_pennylane(tape).measurements] == [(0, 0), (1, 1)]


def test_from_pennylane_refuses_a_state_measurement() -> None:
    qml = pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import from_pennylane

    tape = qml.tape.QuantumTape([qml.Hadamard(0)], [qml.state()])

    with pytest.raises(ValueError, match="measurement"):
        from_pennylane(tape)


def test_from_pennylane_takes_a_measurement_in_a_plain_list() -> None:
    qml = pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import from_pennylane

    circ = from_pennylane([qml.Hadamard(0), qml.sample(wires=0)])

    assert [g.name for g in circ.gates] == ["h"]
    assert len(circ.measurements) == 1


def test_from_pennylane_takes_a_qnode_without_arguments() -> None:
    qml = pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import from_pennylane

    @qml.qnode(qml.device("default.qubit", wires=2))
    def bell():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        return qml.probs(wires=[0, 1])

    circ = from_pennylane(bell)

    assert [g.name for g in circ.gates] == ["h", "cx"]
    assert len(circ.measurements) == 2


def test_to_pennylane_refuses_a_condition_and_a_mid_circuit_measurement() -> None:
    pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import to_pennylane

    with pytest.raises(ValueError, match="condition"):
        to_pennylane(_conditional_circuit())

    mid = QBCircuit(n_qubits=1, n_clbits=1)
    mid.add_measurement(0, 0)
    mid.add_gate(QBGate("x", (0,)))
    with pytest.raises(ValueError, match="mid-circuit"):
        to_pennylane(mid)


def test_to_pennylane_orders_samples_by_classical_bit() -> None:
    pytest.importorskip("pennylane")
    from qb_compiler.ir.converters.pennylane_converter import to_pennylane

    circ = QBCircuit(n_qubits=2, n_clbits=2)
    circ.add_gate(QBGate("x", (0,)))
    circ.add_measurement(0, 1)
    circ.add_measurement(1, 0)

    tape = to_pennylane(circ)

    assert [list(m.wires) for m in tape.measurements] == [[1], [0]]
