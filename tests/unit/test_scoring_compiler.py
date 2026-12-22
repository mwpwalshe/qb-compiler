# SPDX-License-Identifier: Apache-2.0
"""QBCompiler statistics and fidelity estimates count what the circuit actually does.

What was wrong before:

- A barrier added a layer to ``depth`` and was counted as a gate, and as a two-qubit gate when it
  spanned two qubits, so ``original_depth`` disagreed with Qiskit's ``depth()``.
- A gate on three qubits was charged as one single-qubit gate (or as one two-qubit gate on its
  first two operands), so one Toffoli was rated better than one CX.
- A circuit wider than the backend compiled anyway, with ``initial_layout`` of ``None``.
- X and Y gates were free in the routed fidelity estimate, so 501 X gates cost nothing.
"""

from __future__ import annotations

import pytest

from qb_compiler import QBCircuit, QBCompiler
from qb_compiler.calibration.models.backend_properties import BackendProperties
from qb_compiler.calibration.models.coupling_properties import GateProperties
from qb_compiler.calibration.models.qubit_properties import QubitProperties
from qb_compiler.exceptions import InvalidCircuitError


def _line_properties(
    n_qubits: int,
    edge_errors: dict[tuple[int, int], float] | None = None,
    backend: str = "ibm_fez",
) -> BackendProperties:
    if edge_errors is None:
        edge_errors = {(i, i + 1): 0.01 for i in range(n_qubits - 1)}
    return BackendProperties(
        backend=backend,
        provider="ibm",
        n_qubits=n_qubits,
        basis_gates=("cz", "rz", "sx", "x"),
        coupling_map=list(edge_errors),
        qubit_properties=[QubitProperties(q, 100.0, 80.0, 0.01) for q in range(n_qubits)],
        gate_properties=[GateProperties("cz", e, r) for e, r in edge_errors.items()],
        timestamp="2026-01-01T00:00:00",
    )


# ── barriers ─────────────────────────────────────────────────────────


def _layers_with_barriers() -> QBCircuit:
    circ = QBCircuit(2)
    for _ in range(5):
        circ.h(0).h(1)
        circ.add("barrier", (0, 1))
    return circ


def test_barrier_adds_no_depth():
    assert _layers_with_barriers().depth == 5


def test_barrier_is_not_a_gate_or_a_two_qubit_gate():
    circ = _layers_with_barriers()
    assert circ.gate_count == 10
    assert circ.two_qubit_count == 0


def test_compile_reports_the_depth_qiskit_reports():
    qiskit = pytest.importorskip("qiskit")
    qc = qiskit.QuantumCircuit(2)
    for _ in range(5):
        qc.h([0, 1])
        qc.barrier()
    result = QBCompiler().compile(qc)
    assert result.original_depth == qc.depth() == 5
    assert result.compiled_depth == 5


def test_circuit_of_only_barriers_still_compiles():
    circ = QBCircuit(2)
    circ.add("barrier", (0, 1))
    result = QBCompiler().compile(circ)
    assert result.original_depth == 0


# ── gates on three or more qubits ────────────────────────────────────


def test_toffoli_is_not_rated_better_than_a_cx_without_calibration():
    compiler = QBCompiler.from_backend("ibm_fez", strategy="budget_optimal")
    ccx = QBCircuit(3)
    ccx.add("ccx", (0, 1, 2))
    cx = QBCircuit(3).cx(0, 1)
    assert compiler.compile(ccx).estimated_fidelity < compiler.estimate_fidelity(cx)


def test_toffoli_is_charged_as_six_two_qubit_gates():
    compiler = QBCompiler.from_backend("ibm_fez", strategy="budget_optimal")
    ccx = QBCircuit(3)
    ccx.add("ccx", (0, 1, 2))
    six_cx = QBCircuit(3)
    for a, b in [(0, 1), (0, 2), (1, 2)] * 2:
        six_cx.cx(a, b)
    assert compiler.estimate_fidelity(ccx) == pytest.approx(compiler.estimate_fidelity(six_cx))


def test_unknown_multi_qubit_gate_is_never_cheaper_than_one_cx():
    compiler = QBCompiler.from_backend("ibm_fez", strategy="budget_optimal")
    wide = QBCircuit(4)
    wide.add("some_four_qubit_gate", (0, 1, 2, 3))
    cx = QBCircuit(4).cx(0, 1)
    assert compiler.estimate_fidelity(wide) < compiler.estimate_fidelity(cx)


def test_toffoli_is_not_rated_better_than_a_cx_on_the_chosen_layout():
    compiler = QBCompiler.from_backend("ibm_fez", calibration_properties=_line_properties(8))
    ccx = QBCircuit(3)
    ccx.add("ccx", (0, 1, 2))
    cx = QBCircuit(3).cx(0, 1)
    assert compiler.compile(ccx).estimated_fidelity < compiler.compile(cx).estimated_fidelity


def test_toffoli_target_is_placed_next_to_its_controls():
    edges = {(i, i + 1): 0.01 for i in range(11)}
    props = BackendProperties(
        backend="ibm_fez",
        provider="ibm",
        n_qubits=12,
        basis_gates=("cz", "rz", "sx", "x"),
        coupling_map=list(edges),
        qubit_properties=[
            QubitProperties(q, 200.0, 150.0, 0.001 if q in (0, 1) else 0.0099 if q == 11 else 0.01)
            for q in range(12)
        ],
        gate_properties=[GateProperties("cz", e, r) for e, r in edges.items()],
        timestamp="2026-01-01T00:00:00",
    )
    circ = QBCircuit(3)
    for _ in range(5):
        circ.add("ccx", (0, 1, 2))
    layout = (
        QBCompiler.from_backend("ibm_fez", calibration_properties=props)
        .compile(circ)
        .initial_layout
    )
    assert layout is not None
    assert min(abs(layout[2] - layout[0]), abs(layout[2] - layout[1])) == 1


# ── circuit wider than the backend ───────────────────────────────────


def test_circuit_wider_than_the_backend_is_rejected():
    circ = QBCircuit(10)
    for i in range(9):
        circ.cx(i, i + 1)
    with pytest.raises(InvalidCircuitError, match="10 qubits but backend 'iqm_emerald' has 5"):
        QBCompiler.from_backend("iqm_emerald").compile(circ)


@pytest.mark.parametrize("strategy", ["fidelity_optimal", "depth_optimal", "budget_optimal"])
def test_width_check_applies_to_every_strategy(strategy):
    circ = QBCircuit(6).cx(0, 5)
    with pytest.raises(InvalidCircuitError):
        QBCompiler.from_backend("iqm_emerald", strategy=strategy).compile(circ)


def test_circuit_as_wide_as_the_backend_compiles():
    circ = QBCircuit(5)
    for i in range(4):
        circ.cx(i, i + 1)
    result = QBCompiler.from_backend("iqm_emerald").compile(circ)
    assert result.compiled_circuit.n_qubits <= 5


def test_no_backend_means_no_width_limit():
    circ = QBCircuit(300).cx(0, 299)
    assert QBCompiler().compile(circ).estimated_fidelity == 1.0


# ── broken edge through the compiler ─────────────────────────────────


def test_compile_avoids_an_edge_with_ninety_percent_error():
    props = _line_properties(4, {(0, 1): 0.9, (1, 2): 0.025, (2, 3): 0.025})
    result = QBCompiler.from_backend("ibm_fez", calibration_properties=props).compile(
        QBCircuit(2).h(0).cx(0, 1)
    )
    assert result.initial_layout is not None
    assert set(result.initial_layout.values()) != {0, 1}
    assert result.estimated_fidelity > 0.9


# ── X and Y in the routed estimate ───────────────────────────────────


@pytest.mark.parametrize("gate", ["x", "y"])
def test_x_and_y_gates_cost_as_much_as_any_single_qubit_gate(gate):
    qiskit = pytest.importorskip("qiskit")
    compiler = QBCompiler.from_backend("ibm_fez")
    props = _line_properties(3)
    pulses = qiskit.QuantumCircuit(3)
    reference = qiskit.QuantumCircuit(3)
    for _ in range(501):
        getattr(pulses, gate)(0)
        reference.sx(0)
    estimate = compiler._estimate_routed_fidelity(pulses, props)
    assert estimate < 1.0
    assert estimate == pytest.approx(compiler._estimate_routed_fidelity(reference, props))


def test_routed_estimate_charges_a_toffoli_more_than_a_cx():
    qiskit = pytest.importorskip("qiskit")
    compiler = QBCompiler.from_backend("ibm_fez")
    ccx = qiskit.QuantumCircuit(3)
    ccx.ccx(0, 1, 2)
    cx = qiskit.QuantumCircuit(3)
    cx.cx(0, 1)
    for props in (None, _line_properties(3)):
        assert compiler._estimate_routed_fidelity(ccx, props) < compiler._estimate_routed_fidelity(
            cx, props
        )


def test_ir_depth_ignores_barriers_and_idle_time_follows() -> None:
    """A barrier is not a layer, so it must not make a busy qubit look idle."""
    from qb_compiler.calibration.models.qubit_properties import QubitProperties
    from qb_compiler.ir.circuit import QBCircuit as IRCircuit
    from qb_compiler.ir.operations import QBGate
    from qb_compiler.passes.analysis.error_budget_estimator import ErrorBudgetEstimator

    def build(with_barriers: bool) -> IRCircuit:
        circ = IRCircuit(n_qubits=2)
        for _ in range(5):
            circ.add_gate(QBGate("x", (0,)))
            circ.add_gate(QBGate("x", (1,)))
            if with_barriers:
                circ.add_barrier((0, 1))
        return circ

    assert build(True).depth == build(False).depth == 5

    props = [QubitProperties(qubit_id=q, t1_us=1.0, t2_us=1.0) for q in range(2)]
    context: dict = {}
    ErrorBudgetEstimator(props, gate_duration_us=0.1).analyze(build(True), context)
    assert context["error_budget"]["decoherence"] == 0.0
