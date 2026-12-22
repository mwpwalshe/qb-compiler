"""The calibration layout must find the best region and read its inputs honestly.

Before 0.14.1:

* the search stopped after the first 256 placements, so on a device with more
  than that it could miss the only good region;
* a barrier across two qubits counted as a two-qubit gate between them, which
  could make a circuit look unplaceable and scatter it across the device;
* a reported zero was read as "missing": a readout error of 0.0 lost to 0.04,
  and a dead qubit (T1 = T2 = 0) was scored as a typical one;
* a pair with no calibration at all was scored ahead of a measured 1.5% pair;
* ``QBCalibrationPass`` ignored T1 and T2, and placed the two qubits of a
  two-qubit gate on physical qubits that are not coupled.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Measure
from qiskit.circuit.library import CXGate, SXGate
from qiskit.converters import circuit_to_dag
from qiskit.transpiler import CouplingMap, InstructionProperties, QubitProperties, Target
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qb_compiler.qiskit_plugin import QBCalibrationLayout, QBCalibrationPass
from qb_compiler.qiskit_plugin import transpiler_plugin as plugin

FIXTURES = Path(__file__).parent.parent / "fixtures" / "calibration_snapshots"


def _chosen(layout_pass: object, qc: QuantumCircuit) -> list[int]:
    layout_pass.run(circuit_to_dag(qc))  # type: ignore[attr-defined]
    layout = layout_pass.property_set["layout"]  # type: ignore[attr-defined]
    return sorted(layout[q] for q in qc.qubits)


def _one_good_region(cm: CouplingMap, good: list[int]) -> dict:
    """Calibration where the qubits in *good* and the edges among them are far the best."""
    edges = [list(e) for e in cm.get_edges()]
    return {
        "coupling_map": edges,
        "qubit_properties": [
            {"qubit": q, "T1": 200, "T2": 200, "readout_error": 0.001 if q in good else 0.05}
            for q in cm.physical_qubits
        ],
        "gate_properties": [
            {
                "gate": "cz",
                "qubits": e,
                "parameters": {"gate_error": 0.001 if set(e) <= set(good) else 0.05},
            }
            for e in edges
        ],
    }


def _bell() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def _ghz(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


# ── the search covers the device ─────────────────────────────────────


@pytest.mark.parametrize("edge", [(0, 1), (77, 78), (128, 129), (154, 155)])
def test_bell_pair_lands_on_the_only_good_edge_of_a_156_qubit_line(edge: tuple[int, int]) -> None:
    cm = CouplingMap.from_line(156)
    layout_pass = QBCalibrationLayout(_one_good_region(cm, list(edge)))
    assert _chosen(layout_pass, _bell()) == list(edge)


def test_bell_pair_lands_on_the_only_good_edge_wherever_it_is_on_heavy_hex() -> None:
    cm = CouplingMap.from_heavy_hex(7)
    missed = []
    for edge in sorted({tuple(sorted(e)) for e in cm.get_edges()}):
        got = _chosen(QBCalibrationLayout(_one_good_region(cm, list(edge))), _bell())
        if got != list(edge):
            missed.append((edge, got))
    assert missed == []


@pytest.mark.parametrize("good", [[1, 2, 3, 4, 9], [20, 21, 22, 23, 24], [4, 9, 14, 19, 24]])
def test_five_qubit_chain_lands_on_the_only_good_path_of_a_grid(good: list[int]) -> None:
    cm = CouplingMap.from_grid(5, 5)
    layout_pass = QBCalibrationLayout(_one_good_region(cm, good))
    assert _chosen(layout_pass, _ghz(5)) == sorted(good)


def test_bell_pair_on_a_fez_snapshot_gets_the_best_scoring_edge() -> None:
    """176 edges, 352 placements: the best one sat past the old cut-off."""
    with open(FIXTURES / "ibm_fez_2026_03_14.json") as fh:
        cal = json.load(fh)
    layout_pass = QBCalibrationLayout(cal)
    got = tuple(_chosen(layout_pass, _bell()))

    edge_err = plugin._edge_errors(cal["gate_properties"])
    scores = layout_pass._scores

    def total(edge: tuple[int, int]) -> float:
        return scores[edge[0]] + scores[edge[1]] + edge_err[edge]

    best = min(edge_err, key=total)
    assert total(got) == pytest.approx(total(best), abs=1e-12)
    assert got == (143, 144)


def test_a_search_cut_short_by_the_work_budget_says_so(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(plugin, "_VF2_WORK_BUDGET", 0)  # leaves the floor of 256 placements
    cm = CouplingMap.from_line(156)
    layout_pass = QBCalibrationLayout(_one_good_region(cm, [0, 1]))
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        got = _chosen(layout_pass, _bell())
    assert got == [0, 1]
    assert "stopped after 256 candidate placements" in caplog.text


def test_a_complete_search_logs_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    cm = CouplingMap.from_line(156)
    layout_pass = QBCalibrationLayout(_one_good_region(cm, [100, 101]))
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        _chosen(layout_pass, _bell())
    assert caplog.text == ""


# ── a barrier is not an interaction ──────────────────────────────────


def _line7_calibration() -> dict:
    cm = CouplingMap.from_line(7)
    readout = [0.01, 0.03, 0.01, 0.03, 0.01, 0.03, 0.01]
    return {
        "coupling_map": [list(e) for e in cm.get_edges()],
        "qubit_properties": [
            {"qubit": q, "T1": 100, "T2": 100, "readout_error": readout[q]} for q in range(7)
        ],
        "gate_properties": [
            {"gate": "cx", "qubits": list(e), "parameters": {"gate_error": 0.01}}
            for e in cm.get_edges()
        ],
    }


def _chain3(barrier: bool) -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    if barrier:
        qc.barrier(0, 2)
    return qc


def test_a_barrier_across_two_qubits_does_not_change_the_layout() -> None:
    def placed(barrier: bool) -> list[int]:
        qc = _chain3(barrier)
        layout_pass = QBCalibrationLayout(_line7_calibration())
        layout_pass.run(circuit_to_dag(qc))
        return [layout_pass.property_set["layout"][q] for q in qc.qubits]

    assert placed(barrier=True) == placed(barrier=False)
    # Three neighbours on the line, in order, so the two CX gates need no routing.
    first, middle, last = placed(barrier=True)
    assert abs(first - middle) == 1
    assert abs(middle - last) == 1


def test_barriers_and_measurements_are_not_counted_as_interactions() -> None:
    qc = QuantumCircuit(3, 3)
    qc.cx(0, 1)
    qc.cx(0, 1)
    qc.barrier(0, 2)
    qc.barrier()
    qc.measure([0, 1, 2], [0, 1, 2])
    assert plugin._two_qubit_interactions(circuit_to_dag(qc)) == {(0, 1): 2}


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_a_barrier_does_not_add_cx_gates_through_the_layout_plugin(
    level: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "cal7.json"
    path.write_text(json.dumps(_line7_calibration()))
    monkeypatch.setenv("QB_CALIBRATION_PATH", str(path))
    counts = {}
    for barrier in (False, True):
        pm = generate_preset_pass_manager(
            level,
            coupling_map=CouplingMap.from_line(7),
            basis_gates=["cx", "rz", "sx", "x"],
            layout_method="qb_calibration",
            seed_transpiler=1,
        )
        counts[barrier] = pm.run(_chain3(barrier)).count_ops().get("cx", 0)
    assert counts[True] == counts[False] == 2


# ── zero is a value, missing is not good ─────────────────────────────


def _qubit(q: int, **overrides: object) -> dict:
    return {"qubit": q, "T1": 100.0, "T2": 100.0, "readout_error": 0.02, **overrides}


def _gate(a: int, b: int, error: float | None) -> dict:
    return {"gate": "cz", "qubits": [a, b], "parameters": {"gate_error": error}}


def _single() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.h(0)
    return qc


def _pair() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    return qc


def test_a_readout_error_of_zero_beats_four_percent() -> None:
    cal = {"qubit_properties": [_qubit(0, readout_error=0.0), _qubit(1, readout_error=0.04)]}
    assert _chosen(QBCalibrationLayout(cal), _single()) == [0]


def test_asymmetric_readout_errors_of_zero_are_read_as_zero() -> None:
    perfect = {"qubit": 0, "T1": 100.0, "T2": 100.0, "readout_error_0to1": 0.0}
    cal = {"qubit_properties": [perfect, _qubit(1, readout_error=0.04)]}
    scores = plugin._build_qubit_scores(cal)
    assert scores[0] < scores[1]


def test_a_dead_qubit_with_zero_t1_and_t2_is_not_chosen() -> None:
    cal = {"qubit_properties": [_qubit(0, T1=0.0, T2=0.0), _qubit(1, T1=20.0, T2=20.0)]}
    assert _chosen(QBCalibrationLayout(cal), _single()) == [1]


def test_a_qubit_with_no_readout_figure_does_not_beat_a_measured_one() -> None:
    unknown = {"qubit": 0, "T1": 100.0, "T2": 100.0}
    cal = {"qubit_properties": [unknown, _qubit(1, readout_error=0.2)]}
    assert _chosen(QBCalibrationLayout(cal), _single()) == [1]


def test_a_qubit_with_no_t1_does_not_beat_a_measured_short_one() -> None:
    unknown = {"qubit": 0, "readout_error": 0.02}
    cal = {"qubit_properties": [unknown, _qubit(1, T1=5.0, T2=5.0)]}
    assert _chosen(QBCalibrationLayout(cal), _single()) == [1]


def test_an_uncalibrated_pair_does_not_beat_a_measured_pair() -> None:
    cal = {
        "coupling_map": [[0, 1], [2, 3]],
        "qubit_properties": [_qubit(i) for i in range(4)],
        "gate_properties": [_gate(2, 3, 0.015)],
    }
    assert _chosen(QBCalibrationLayout(cal), _pair()) == [2, 3]


def test_an_edge_listed_without_an_error_does_not_beat_a_measured_edge() -> None:
    cal = {
        "coupling_map": [[0, 1], [1, 2], [2, 3]],
        "qubit_properties": [_qubit(i) for i in range(4)],
        "gate_properties": [_gate(0, 1, None), _gate(1, 2, 0.3), _gate(2, 3, 0.015)],
    }
    assert _chosen(QBCalibrationLayout(cal), _pair()) == [2, 3]


def test_missing_values_keep_the_fixed_defaults_when_nothing_worse_is_reported() -> None:
    assert plugin._score_qubit({}) == pytest.approx(
        0.40 * 0.05 + 0.10 / 50.0 + 0.10 / 25.0 + 0.40 * 0.01
    )


# ── QBCalibrationPass, scoring a Target ──────────────────────────────


def _target(
    t1: list[float] | None = None,
    readout: list[float] | None = None,
    edges: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3)),
    n: int = 4,
) -> Target:
    coherence = t1 or [1e-4] * n
    target = Target(
        num_qubits=n,
        qubit_properties=[QubitProperties(t1=coherence[q], t2=coherence[q]) for q in range(n)],
    )
    target.add_instruction(SXGate(), {(q,): InstructionProperties(error=1e-3) for q in range(n)})
    target.add_instruction(
        Measure(),
        {(q,): InstructionProperties(error=(readout or [0.01] * n)[q]) for q in range(n)},
    )
    if edges:
        target.add_instruction(CXGate(), {e: InstructionProperties(error=0.01) for e in edges})
    return target


def test_target_scoring_avoids_a_qubit_with_a_tenth_of_a_microsecond_of_coherence() -> None:
    target = _target(t1=[1e-7, 3e-4, 3e-4, 3e-4], edges=())
    assert _chosen(QBCalibrationPass(target=target), _single()) != [0]


def test_target_scoring_is_unchanged_when_the_target_has_no_coherence_data() -> None:
    from qb_compiler.qiskit_plugin.calibration_pass import _score_qubits_from_target

    target = Target(num_qubits=2)
    target.add_instruction(SXGate(), {(q,): InstructionProperties(error=1e-3) for q in range(2)})
    target.add_instruction(Measure(), {(q,): InstructionProperties(error=0.02) for q in range(2)})
    assert _score_qubits_from_target(target)[0] == pytest.approx(0.35 * 0.02 + 0.65 * 1e-3)


def test_two_qubit_gate_is_placed_on_coupled_qubits_of_a_target() -> None:
    """Qubits 0 and 3 read out best, but they are the two ends of the line."""
    target = _target(readout=[0.01, 0.02, 0.02, 0.01])
    got = _chosen(QBCalibrationPass(target=target), _pair())
    assert got[1] - got[0] == 1


def test_two_qubit_gate_is_placed_on_the_best_edge_of_a_target() -> None:
    target = Target(num_qubits=4)
    target.add_instruction(SXGate(), {(q,): InstructionProperties(error=1e-3) for q in range(4)})
    target.add_instruction(Measure(), {(q,): InstructionProperties(error=0.01) for q in range(4)})
    errors = {(0, 1): 0.05, (1, 0): 0.05, (1, 2): 0.05, (2, 1): 0.05, (2, 3): 0.002, (3, 2): 0.002}
    target.add_instruction(CXGate(), {e: InstructionProperties(error=v) for e, v in errors.items()})
    assert _chosen(QBCalibrationPass(target=target), _pair()) == [2, 3]
