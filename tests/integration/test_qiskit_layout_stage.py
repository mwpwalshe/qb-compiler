"""The Qiskit entry points must use the calibration and keep the layout honest.

Before 0.14.1 ``qb_transpile`` set its layout in a stage that Qiskit's own
layout stage then reset, so the calibration never reached the placement, and
``passmanager()`` and ``QBPassManager`` overwrote the layout after it had
been applied, leaving ``circuit.layout`` describing a different circuit.
"""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap

from qb_compiler import passmanager
from qb_compiler.qiskit_plugin import QBPassManager, qb_transpile

LEVELS = [0, 1, 2, 3]
BASIS = ["cx", "rz", "sx", "x", "id"]
LINE = [[i, i + 1] for i in range(4)] + [[i + 1, i] for i in range(4)]


def _two_good_qubits(gate: str = "cz") -> dict:
    """5-qubit line where qubits 3 and 4 and the edge between them are far the best."""
    readout = [0.3, 0.3, 0.3, 0.001, 0.001]
    return {
        "coupling_map": LINE,
        "qubit_properties": [
            {"qubit": q, "T1": 100, "T2": 100, "readout_error": readout[q]} for q in range(5)
        ],
        "gate_properties": [
            {
                "gate": gate,
                "qubits": edge,
                "parameters": {"gate_error": 0.001 if set(edge) == {3, 4} else 0.2},
            }
            for edge in LINE
        ],
    }


def _bell() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def _measured_qubits(qc: QuantumCircuit) -> list[int]:
    return sorted(
        qc.find_bit(inst.qubits[0]).index for inst in qc.data if inst.operation.name == "measure"
    )


def _circuits() -> dict[str, QuantumCircuit]:
    narrow = QuantumCircuit(3)
    narrow.x(0)

    full = QuantumCircuit(5)
    full.x(0)
    full.cx(0, 1)
    full.cx(1, 2)

    star = QuantumCircuit(5)  # needs routing on a line
    star.h(0)
    for k in range(1, 5):
        star.cx(0, k)
    star.rx(0.7, 3)

    pairs = QuantumCircuit(3)  # every pair interacts
    pairs.h(0)
    pairs.cx(0, 1)
    pairs.cx(1, 2)
    pairs.cx(0, 2)
    pairs.rz(0.4, 2)
    return {"narrow": narrow, "full": full, "routed": star, "all_pairs": pairs}


def _assert_layout_describes_the_circuit(out: QuantumCircuit, original: QuantumCircuit) -> None:
    """Reading the output through its own layout must give the original distribution."""
    index = out.layout.final_index_layout(filter_ancillas=True)
    got = Statevector(out).probabilities(index)
    want = Statevector(original).probabilities()
    assert np.allclose(got, want, atol=1e-6), (index, got.round(3), want.round(3))


# ── qb_transpile uses the calibration ───────────────────────────────────


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("n_seeds", [1, 3])
def test_qb_transpile_places_the_circuit_on_the_calibrated_best_qubits(
    level: int, n_seeds: int
) -> None:
    out = qb_transpile(
        _bell(),
        "ibm_fez",
        calibration_data=_two_good_qubits(),
        optimization_level=level,
        n_seeds=n_seeds,
    )

    assert _measured_qubits(out) == [3, 4]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", ["narrow", "full", "routed", "all_pairs"])
def test_qb_transpile_layout_describes_the_circuit(level: int, name: str) -> None:
    backend = GenericBackendV2(5, coupling_map=CouplingMap.from_line(5), seed=3)
    cal = _two_good_qubits(gate="cx")
    qc = _circuits()[name]

    out = qb_transpile(qc, backend, calibration_data=cal, optimization_level=level)

    _assert_layout_describes_the_circuit(out, qc)


def test_qb_transpile_keeps_the_backend_map_when_calibration_has_no_edges() -> None:
    backend = GenericBackendV2(5, coupling_map=CouplingMap.from_line(5), seed=3)
    cal = _two_good_qubits(gate="cx")
    cal["coupling_map"] = []
    cal["gate_properties"] = []

    out = qb_transpile(_bell(), backend, calibration_data=cal, optimization_level=1)

    assert out.num_qubits == 5


# ── QBPassManager and passmanager() ─────────────────────────────────────


@pytest.mark.parametrize("level", [2, 3])
def test_qbpassmanager_places_the_circuit_on_the_calibrated_best_qubits(level: int) -> None:
    out = QBPassManager(level, _two_good_qubits(gate="cx"), BASIS).run(_bell())

    assert _measured_qubits(out) == [3, 4]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", ["narrow", "full", "routed", "all_pairs"])
def test_qbpassmanager_layout_describes_the_circuit(level: int, name: str) -> None:
    qc = _circuits()[name]

    out = QBPassManager(level, _two_good_qubits(gate="cx"), BASIS).run(qc)

    _assert_layout_describes_the_circuit(out, qc)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", ["narrow", "full", "routed", "all_pairs"])
@pytest.mark.parametrize("as_target", [False, True])
def test_passmanager_layout_describes_the_circuit(level: int, name: str, as_target: bool) -> None:
    backend = GenericBackendV2(5, coupling_map=CouplingMap.from_line(5), seed=3)
    qc = _circuits()[name]

    pm = passmanager(backend.target if as_target else backend, optimization_level=level)
    out = pm.run(qc)

    _assert_layout_describes_the_circuit(out, qc)


@pytest.mark.parametrize("level", LEVELS)
def test_passmanager_output_respects_the_coupling_map(level: int) -> None:
    backend = GenericBackendV2(5, coupling_map=CouplingMap.from_line(5), seed=3)
    edges = {tuple(e) for e in backend.coupling_map}

    out = passmanager(backend, optimization_level=level).run(_circuits()["routed"])

    for inst in out.data:
        if len(inst.qubits) == 2:
            pair = tuple(out.find_bit(q).index for q in inst.qubits)
            assert pair in edges or pair[::-1] in edges
