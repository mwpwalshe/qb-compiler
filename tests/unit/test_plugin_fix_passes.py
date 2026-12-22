"""The plugin's own passes must do what their names say.

Before 0.14.1:

* ``QBGateDecomposition`` opened each gate one level and stopped, so ``h``
  became ``u``, ``ccx`` kept its ``h``/``t``/``tdg``, and none of them reached
  the requested basis;
* ``QBGateCountAnalysis`` and ``QBErrorBudgetAnalysis`` counted a barrier as a
  gate (a two-qubit one when it spanned two qubits), and ``QBDepthAnalysis``
  counted barriers as layers and reported gate counts as ``qb_depth_by_type``;
* ``QBPassManager`` given a calibration with an empty coupling map raised
  ``TypeError: '>' not supported between instances of 'int' and 'NoneType'``
  at optimisation levels 0 and 1.
"""

from __future__ import annotations

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager

from qb_compiler.qiskit_plugin import QBPassManager
from qb_compiler.qiskit_plugin.analysis_passes import (
    QBDepthAnalysis,
    QBErrorBudgetAnalysis,
    QBGateCountAnalysis,
)
from qb_compiler.qiskit_plugin.transformation_passes import QBGateDecomposition

IBM_BASIS = {"cx", "rz", "sx", "x", "id"}


def _decompose(qc: QuantumCircuit, basis: set[str] | None = None) -> QuantumCircuit:
    return PassManager([QBGateDecomposition(target_basis=basis)]).run(qc)


# ── QBGateDecomposition ──────────────────────────────────────────────

GATES = {
    "h": lambda q: q.h(0),
    "s": lambda q: q.s(0),
    "t": lambda q: q.t(0),
    "ry": lambda q: q.ry(0.3, 0),
    "u": lambda q: q.u(0.1, 0.2, 0.3, 0),
    "cz": lambda q: q.cz(0, 1),
    "swap": lambda q: q.swap(0, 1),
    "rzz": lambda q: q.rzz(0.3, 0, 1),
    "cp": lambda q: q.cp(0.7, 0, 1),
    "ccx": lambda q: q.ccx(0, 1, 2),
    "cswap": lambda q: q.cswap(0, 1, 2),
}


@pytest.mark.parametrize("gate", sorted(GATES))
def test_decomposition_reaches_the_basis_and_keeps_the_unitary(gate: str) -> None:
    qc = QuantumCircuit(3)
    GATES[gate](qc)
    out = _decompose(qc, IBM_BASIS)
    assert set(out.count_ops()) <= IBM_BASIS
    # Exact equality: the global phase is kept too.
    assert Operator(out) == Operator(qc)


def test_decomposition_into_another_basis() -> None:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    out = _decompose(qc, {"cz", "rz", "rx"})
    assert set(out.count_ops()) <= {"cz", "rz", "rx"}
    assert Operator(out) == Operator(qc)


def test_decomposition_opens_a_custom_gate_by_its_definition() -> None:
    inner = QuantumCircuit(2, name="block")
    inner.h(0)
    inner.cz(0, 1)
    qc = QuantumCircuit(2)
    qc.append(inner.to_gate(), [0, 1])
    out = _decompose(qc, IBM_BASIS)
    assert set(out.count_ops()) <= IBM_BASIS
    assert Operator(out) == Operator(qc)


def test_decomposition_keeps_a_parameter_symbolic() -> None:
    theta = Parameter("t")
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    out = _decompose(qc, IBM_BASIS)
    assert set(out.count_ops()) <= IBM_BASIS
    assert set(out.parameters) == {theta}
    assert Operator(out.assign_parameters({theta: 0.4})) == Operator(
        qc.assign_parameters({theta: 0.4})
    )


def test_decomposition_rewrites_the_body_of_an_if_test() -> None:
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(0)
    out = _decompose(qc)
    body = out.data[-1].operation.blocks[0]
    assert out.data[-1].operation.name == "if_else"
    assert set(body.count_ops()) <= IBM_BASIS


def test_decomposition_leaves_measure_reset_delay_and_barrier_alone() -> None:
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.barrier()
    qc.reset(1)
    qc.delay(10, 0)
    qc.measure(0, 0)
    ops = _decompose(qc, IBM_BASIS).count_ops()
    assert {name: ops[name] for name in ("barrier", "reset", "delay", "measure")} == {
        "barrier": 1,
        "reset": 1,
        "delay": 1,
        "measure": 1,
    }
    assert "h" not in ops


def test_a_gate_with_no_route_to_the_basis_is_kept_with_a_warning() -> None:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.append(Gate("mystery", 1, []), [1])
    with pytest.warns(UserWarning, match="no decomposition into .* for mystery"):
        out = _decompose(qc, IBM_BASIS)
    assert out.count_ops()["mystery"] == 1
    # The gates that can be translated still are.
    assert set(out.count_ops()) <= IBM_BASIS | {"mystery"}


# ── analysis passes ──────────────────────────────────────────────────


def _properties(qc: QuantumCircuit, *passes: object) -> dict:
    pm = PassManager(list(passes))
    pm.run(qc)
    return pm.property_set


def _two_h_and_a_cx(barriers: int = 0) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)
    for _ in range(barriers):
        qc.barrier()
    return qc


def test_gate_counts_do_not_include_barriers() -> None:
    props = _properties(_two_h_and_a_cx(barriers=2), QBGateCountAnalysis())
    assert props["qb_gate_count"] == 3
    assert props["qb_two_qubit_count"] == 1
    assert props["qb_gate_counts_by_type"] == {"h": 2, "cx": 1}


def test_error_budget_is_the_same_with_and_without_barriers() -> None:
    plain = _properties(_two_h_and_a_cx(), QBErrorBudgetAnalysis())
    barred = _properties(_two_h_and_a_cx(barriers=2), QBErrorBudgetAnalysis())
    assert plain["qb_error_budget"] == pytest.approx(1 - 0.999**2 * 0.99, abs=1e-12)
    assert barred["qb_error_budget"] == plain["qb_error_budget"]
    assert barred["qb_estimated_fidelity"] == plain["qb_estimated_fidelity"]


def test_depth_does_not_count_barriers_as_layers() -> None:
    qc = _two_h_and_a_cx(barriers=2)
    assert _properties(qc, QBDepthAnalysis())["qb_depth"] == qc.depth() == 2


def test_depth_by_type_is_a_depth_not_a_count() -> None:
    props = _properties(_two_h_and_a_cx(), QBDepthAnalysis())
    assert props["qb_depth_by_type"] == {"h": 1, "cx": 1}


def test_depth_by_type_matches_qiskit_filtered_depth() -> None:
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.h(0)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.barrier()
    qc.h(2)
    qc.measure([0, 1, 2], [0, 1, 2])
    props = _properties(qc, QBDepthAnalysis())
    assert props["qb_depth"] == qc.depth()
    for name in ("h", "cx", "measure"):
        expected = qc.depth(lambda inst, name=name: inst.operation.name == name)
        assert props["qb_depth_by_type"][name] == expected
    assert "barrier" not in props["qb_depth_by_type"]


# ── QBPassManager with an empty coupling map ─────────────────────────


def _calibration(coupling_map: object) -> dict:
    return {
        "coupling_map": coupling_map,
        "qubit_properties": [
            {"qubit": q, "T1": 100, "T2": 100, "readout_error": 0.01} for q in range(3)
        ],
        "gate_properties": [],
    }


def _bell() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize("coupling_map", [[], None])
def test_calibration_without_edges_compiles_as_if_there_were_no_coupling_map(
    level: int, coupling_map: object
) -> None:
    out = QBPassManager(level, _calibration(coupling_map), ["cx", "rz", "sx", "x", "id"]).run(
        _bell()
    )
    assert out.num_qubits == 2
    assert set(out.count_ops()) <= {"cx", "rz", "sx", "x", "id", "measure"}


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_an_explicit_empty_coupling_map_means_no_coupling_map(level: int) -> None:
    out = QBPassManager(level, None, ["cx", "rz", "sx", "x", "id"], coupling_map=[]).run(_bell())
    assert out.num_qubits == 2


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_from_backend_with_an_empty_coupling_map_in_the_calibration(level: int) -> None:
    out = QBPassManager.from_backend("ibm_fez", _calibration([]), level).run(_bell())
    assert out.count_ops().get("cz", 0) == 1
