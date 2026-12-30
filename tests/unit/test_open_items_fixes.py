"""Smaller defects closed in 0.14.1 after the main sweep.

- Both routers passed a gate on three qubits through with its qubits
  renamed but not brought together.
- ``TopologyMapper`` and the ML layout predictor read only the first two
  operands of such a gate.
- ``calibration_fingerprint`` changed on every call for a provider over a
  snapshot with no timestamp.
- ``QBCompiler.compile`` logged a failed layout and carried on unplaced.
"""

from __future__ import annotations

import warnings

import pytest
from qiskit.quantum_info import Operator

from qb_compiler.calibration.models.backend_properties import BackendProperties
from qb_compiler.calibration.models.coupling_properties import GateProperties
from qb_compiler.calibration.models.qubit_properties import QubitProperties
from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.converters.qiskit_converter import to_qiskit
from qb_compiler.ir.operations import QBGate
from qb_compiler.passes.mapping.correlated_error_router import CorrelatedErrorRouter
from qb_compiler.passes.mapping.noise_aware_router import NoiseAwareRouter
from qb_compiler.passes.mapping.topology_mapper import TopologyMapper

LINE = [(0, 1), (1, 2), (2, 3), (3, 4)]


def _routers() -> list:
    errors = dict.fromkeys(LINE, 0.01)
    return [
        NoiseAwareRouter(coupling_map=LINE, gate_errors=errors),
        CorrelatedErrorRouter(coupling_map=LINE, gate_errors=errors),
    ]


def _undo_final_layout(routed, final_layout: dict[int, int]):  # type: ignore[no-untyped-def]
    """The routed circuit followed by swaps that put every state back."""
    qc = to_qiskit(routed)
    where = dict(final_layout)
    for logical in sorted(where):
        physical = where[logical]
        if physical != logical:
            qc.swap(logical, physical)
            other = next(k for k, v in where.items() if v == logical)
            where[other], where[logical] = physical, logical
    return qc


@pytest.mark.parametrize("router", _routers(), ids=["noise_aware", "correlated_error"])
@pytest.mark.parametrize("gate", ["ccx", "ccz", "cswap"])
def test_a_three_qubit_gate_is_routed_onto_coupled_qubits(router, gate: str) -> None:  # type: ignore[no-untyped-def]
    circ = QBCircuit(n_qubits=5)
    circ.add_gate(QBGate("h", (0,)))
    circ.add_gate(QBGate(gate, (0, 2, 4)))
    circ.add_gate(QBGate("cx", (4, 0)))

    result = router.transform(circ, {})
    routed = result.circuit

    coupled = {frozenset(edge) for edge in LINE}
    for op in routed.gates:
        assert op.num_qubits <= 2
        if op.num_qubits == 2:
            assert frozenset(op.qubits) in coupled, op
    restored = _undo_final_layout(routed, result.metadata["final_layout"])
    assert Operator(restored).equiv(Operator(to_qiskit(circ)))


@pytest.mark.parametrize("router", _routers(), ids=["noise_aware", "correlated_error"])
def test_a_multi_qubit_gate_with_no_decomposition_is_refused(router) -> None:  # type: ignore[no-untyped-def]
    circ = QBCircuit(n_qubits=5)
    circ.add_gate(QBGate("mystery", (0, 2, 4)))

    with pytest.raises(ValueError, match="mystery"):
        router.transform(circ, {})


def test_topology_mapper_ties_all_operands_of_a_three_qubit_gate() -> None:
    circ = QBCircuit(n_qubits=3)
    circ.add_gate(QBGate("ccx", (0, 1, 2)))

    assert TopologyMapper._extract_interactions(circ) == {(0, 1): 1, (0, 2): 1, (1, 2): 1}


def test_layout_predictor_ties_all_operands_of_a_three_qubit_gate() -> None:
    from qb_compiler.ml.layout_predictor import MLLayoutPredictorV2

    circ = QBCircuit(n_qubits=3)
    circ.add_gate(QBGate("ccx", (0, 1, 2)))

    assert MLLayoutPredictorV2._extract_interactions(circ) == {(0, 1): 1, (0, 2): 1, (1, 2): 1}


def _snapshot(timestamp: str) -> BackendProperties:
    return BackendProperties(
        backend="test_backend",
        provider="ibm",
        n_qubits=2,
        basis_gates=("cx",),
        coupling_map=[(0, 1)],
        qubit_properties=[QubitProperties(qubit_id=q, t1_us=100.0, t2_us=80.0) for q in range(2)],
        gate_properties=[GateProperties(gate_type="cx", qubits=(0, 1), error_rate=0.01)],
        timestamp=timestamp,
    )


@pytest.mark.parametrize("timestamp", ["", "synthetic"])
def test_fingerprint_is_stable_for_a_provider_with_no_real_timestamp(timestamp: str) -> None:
    import time

    from qb_compiler.calibration.static_provider import StaticCalibrationProvider
    from qb_compiler.passes.mapping.selection_receipt import calibration_fingerprint

    first = calibration_fingerprint(StaticCalibrationProvider(_snapshot(timestamp)))
    time.sleep(0.01)
    second = calibration_fingerprint(StaticCalibrationProvider(_snapshot(timestamp)))

    assert first is not None
    assert first == second


def test_fingerprint_is_unchanged_for_a_real_timestamp() -> None:
    from qb_compiler.calibration.static_provider import StaticCalibrationProvider
    from qb_compiler.passes.mapping.selection_receipt import calibration_fingerprint

    provider = StaticCalibrationProvider(_snapshot("2026-03-14T10:00:00+00:00"))

    # What 0.14.0 returned: backend name and the provider's own datetime.
    import hashlib

    payload = f"{provider.backend_name}@{provider.timestamp.isoformat()}"
    assert calibration_fingerprint(provider) == hashlib.sha256(payload.encode()).hexdigest()[:16]


def test_compile_says_so_when_the_layout_could_not_be_made(monkeypatch: pytest.MonkeyPatch) -> None:
    from qiskit import QuantumCircuit

    from qb_compiler import QBCompiler
    from qb_compiler.passes.mapping import calibration_mapper

    def boom(self, circuit, context):  # type: ignore[no-untyped-def]
        raise RuntimeError("no layout today")

    monkeypatch.setattr(calibration_mapper.CalibrationMapper, "run", boom)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        QBCompiler.from_backend("ibm_fez").compile(qc)

    assert any("no layout today" in str(w.message) for w in caught)


def _line_snapshot(n: int = 5, error: float = 0.01) -> BackendProperties:
    edges = [(i, i + 1) for i in range(n - 1)]
    return BackendProperties(
        backend="line",
        provider="ibm",
        n_qubits=n,
        basis_gates=("cx",),
        coupling_map=edges,
        qubit_properties=[QubitProperties(qubit_id=q, t1_us=100.0, t2_us=80.0) for q in range(n)],
        gate_properties=[GateProperties(gate_type="cx", qubits=e, error_rate=error) for e in edges],
        timestamp="2026-03-14T10:00:00+00:00",
    )


def test_a_pair_that_is_not_coupled_is_priced_as_the_swaps_it_needs() -> None:
    from qb_compiler.passes.mapping.calibration_mapper import CalibrationMapper

    mapper = CalibrationMapper(_line_snapshot())

    coupled = mapper._get_two_qubit_error(0, 1)
    two_apart = mapper._get_two_qubit_error(0, 2)
    four_apart = mapper._get_two_qubit_error(0, 4)

    assert coupled == pytest.approx(0.01)
    assert two_apart == pytest.approx(1 - 0.99**4)  # one swap (3 gates) and the gate
    assert four_apart == pytest.approx(1 - 0.99**10)
    assert coupled < two_apart < four_apart


def test_a_layout_on_coupled_qubits_scores_better_than_one_that_needs_swaps() -> None:
    from qb_compiler.passes.mapping.calibration_mapper import CalibrationMapper

    mapper = CalibrationMapper(_line_snapshot())
    circ = QBCircuit(n_qubits=2)
    circ.add_gate(QBGate("cx", (0, 1)))

    assert mapper.score_layout({0: 1, 1: 2}, circ) < mapper.score_layout({0: 0, 1: 4}, circ)


def test_a_swap_is_charged_as_three_two_qubit_gates() -> None:
    from qb_compiler.compiler import _two_qubit_fidelity

    assert _two_qubit_fidelity("cx", 0.01) == pytest.approx(0.99)
    assert _two_qubit_fidelity("swap", 0.01) == pytest.approx(0.99**3)
    assert _two_qubit_fidelity("iswap", 0.01) == pytest.approx(0.99**2)
    assert _two_qubit_fidelity("ms", 0.01) == pytest.approx(0.99)


def test_compile_refuses_a_circuit_wider_than_the_calibration_it_was_given() -> None:
    from qiskit import QuantumCircuit

    from qb_compiler import QBCompiler
    from qb_compiler.exceptions import InvalidCircuitError

    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 3)

    compiler = QBCompiler.from_backend("ibm_fez", calibration_properties=_line_snapshot(n=3))
    with pytest.raises(InvalidCircuitError, match="only covers 3"):
        compiler.compile(qc)
