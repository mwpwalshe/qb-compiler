"""XY4 dynamical decoupling must insert pulses on targets with no native Y.

Before 0.14.1 ``insert_dd(..., dd_type="XY4")`` handed Qiskit a sequence
containing ``y``. On an ``rz``/``sx``/``x`` target (IBM Heron, for example)
that gate is not supported, so nothing was inserted and the circuit came back
unchanged; the automatic choice hit the same path whenever it picked XY4.
``insert_dd`` also added a ``delay`` instruction to the caller's Target.
"""

from __future__ import annotations

import math

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CZGate, Measure, RZGate, SXGate, XGate, YGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import InstructionProperties, Target

from qb_compiler.calibration.models.backend_properties import BackendProperties
from qb_compiler.calibration.models.qubit_properties import QubitProperties
from qb_compiler.passes.scheduling.dynamical_decoupling import (
    insert_dd,
    insert_dd_calibration_aware,
)

EDGES = ((0, 1), (1, 0), (1, 2), (2, 1))


def _target(*, native_y: bool = False) -> Target:
    """Three qubits in a line with a Heron-style basis and no delay instruction."""
    target = Target(num_qubits=3, dt=1e-9)
    one_qubit = [(XGate(), 32e-9), (SXGate(), 32e-9), (RZGate(Parameter("a")), 0.0)]
    if native_y:
        one_qubit.append((YGate(), 32e-9))
    for gate, duration in [*one_qubit, (Measure(), 1e-6)]:
        target.add_instruction(
            gate, {(q,): InstructionProperties(duration=duration, error=1e-4) for q in range(3)}
        )
    target.add_instruction(
        CZGate(), {edge: InstructionProperties(duration=400e-9, error=1e-3) for edge in EDGES}
    )
    return target


def _idle_circuit() -> QuantumCircuit:
    """Qubit 0 idles while qubits 1 and 2 run a chain of gates."""
    qc = QuantumCircuit(3)
    qc.sx([0, 1, 2])
    qc.cz(0, 1)
    for _ in range(6):
        qc.sx(1)
        qc.cz(1, 2)
    qc.cz(0, 1)
    return qc


def _without_delays(circuit: QuantumCircuit) -> QuantumCircuit:
    out = circuit.copy_empty_like()
    for inst in circuit.data:
        if inst.operation.name != "delay":
            out.append(inst)
    return out


def _props(t2_us: float) -> BackendProperties:
    return BackendProperties(
        backend="b",
        provider="ibm",
        n_qubits=3,
        basis_gates=("cz", "rz", "sx", "x"),
        coupling_map=[(0, 1), (1, 2)],
        qubit_properties=[
            QubitProperties(qubit_id=q, t1_us=100.0, t2_us=t2_us, readout_error=0.01)
            for q in range(3)
        ],
        gate_properties=[],
        timestamp="t",
    )


def test_xy4_inserts_pulses_on_a_target_without_native_y() -> None:
    qc = _idle_circuit()
    out = insert_dd(qc, _target(), dd_type="XY4")

    added_x = out.count_ops().get("x", 0) - qc.count_ops().get("x", 0)
    assert added_x > 0
    assert added_x % 4 == 0  # four pulses per XY4 block
    assert "y" not in out.count_ops()


def test_xy4_on_a_target_without_native_y_keeps_the_unitary() -> None:
    qc = _idle_circuit()
    out = insert_dd(qc, _target(), dd_type="XY4")

    assert out.count_ops().get("x", 0) > 0
    assert Operator(_without_delays(out)).equiv(Operator(qc))


def test_xy4_without_native_y_alternates_x_and_y_pulses() -> None:
    out = insert_dd(_idle_circuit(), _target(), dd_type="XY4")

    # Gates on qubit 0, delays removed, between the two CZs that bound the idle period.
    names: list[str] = []
    angles: list[float] = []
    for inst in out.data:
        if out.find_bit(inst.qubits[0]).index == 0 and len(inst.qubits) == 1:
            if inst.operation.name == "rz":
                angles.append(float(inst.operation.params[0]))
            if inst.operation.name in ("x", "rz"):
                names.append(inst.operation.name)

    # X, then Y as rz(pi) x, repeated: x | rz x | x | rz x
    assert names[:6] == ["x", "rz", "x", "x", "rz", "x"]
    assert angles[:2] == pytest.approx([math.pi, math.pi])


def test_xy4_uses_native_y_when_the_target_has_it() -> None:
    qc = _idle_circuit()
    out = insert_dd(qc, _target(native_y=True), dd_type="XY4")

    assert out.count_ops().get("y", 0) > 0
    assert out.count_ops().get("y", 0) == out.count_ops().get("x", 0)
    assert Operator(_without_delays(out)).equiv(Operator(qc))


def test_xx_still_inserts_and_keeps_the_unitary() -> None:
    qc = _idle_circuit()
    out = insert_dd(qc, _target(), dd_type="XX")

    assert out.count_ops().get("x", 0) > 0
    assert Operator(_without_delays(out)).equiv(Operator(qc))


@pytest.mark.parametrize("t2_us", [100.0, 30.0])
def test_automatic_choice_inserts_pulses_for_long_and_short_t2(t2_us: float) -> None:
    qc = _idle_circuit()
    out = insert_dd_calibration_aware(qc, _target(), _props(t2_us))

    assert out.count_ops().get("x", 0) > 0
    assert Operator(_without_delays(out)).equiv(Operator(qc))


@pytest.mark.parametrize("dd_type", ["XX", "XY4"])
def test_insert_dd_does_not_modify_the_callers_target(dd_type: str) -> None:
    target = _target()
    before = set(target.operation_names)

    out = insert_dd(_idle_circuit(), target, dd_type=dd_type)

    assert out.count_ops().get("x", 0) > 0
    assert set(target.operation_names) == before
