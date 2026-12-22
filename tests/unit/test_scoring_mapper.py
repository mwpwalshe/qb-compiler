# SPDX-License-Identifier: Apache-2.0
"""Layout scoring in CalibrationMapper uses the calibration it was given.

What was wrong before:

- A two-qubit error rate above 2% was stored as exactly 2%, so an edge measured at 90% error
  scored like one at 2.5% and could be chosen.
- T1 = 0 or T2 = 0 was treated as missing and replaced by the default, so a dead qubit won.
- A provider whose snapshot listed a qubit only in its gate entries was rejected as too small,
  while the same snapshot passed as ``BackendProperties`` was accepted.
- Qiskit seed layouts were dropped when they used the same physical qubits as an existing
  candidate, even with a different logical arrangement that routes better.
- ``transform()`` ranked candidates before placing the qubits that have no two-qubit gate, so the
  layout it applied was not always the best-scoring one.
- Only the first two operands of a three-qubit gate entered the interaction graph.
"""

from __future__ import annotations

import random

import pytest

from qb_compiler.calibration.models.backend_properties import BackendProperties
from qb_compiler.calibration.models.coupling_properties import GateProperties
from qb_compiler.calibration.models.qubit_properties import QubitProperties
from qb_compiler.calibration.static_provider import StaticCalibrationProvider
from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBGate
from qb_compiler.passes.mapping import CalibrationMapper


def _backend(
    edge_errors: dict[tuple[int, int], float],
    qubits: list[QubitProperties] | None = None,
    n_qubits: int | None = None,
) -> BackendProperties:
    n = n_qubits if n_qubits is not None else max(max(e) for e in edge_errors) + 1
    if qubits is None:
        qubits = [QubitProperties(q, 100.0, 80.0, 0.01) for q in range(n)]
    return BackendProperties(
        backend="test_device",
        provider="test",
        n_qubits=n,
        basis_gates=("cz", "rz", "sx", "x"),
        coupling_map=list(edge_errors),
        qubit_properties=qubits,
        gate_properties=[GateProperties("cz", e, r) for e, r in edge_errors.items()],
        timestamp="2026-01-01T00:00:00",
    )


def _circuit(n_qubits: int, gates: list[tuple[str, tuple[int, ...]]]) -> QBCircuit:
    circ = QBCircuit(n_qubits=n_qubits)
    for name, qubits in gates:
        circ.add_gate(QBGate(name=name, qubits=qubits))
    return circ


def _layout(mapper: CalibrationMapper, circuit: QBCircuit) -> dict[int, int]:
    return mapper.run(circuit, {}).metadata["initial_layout"]


# ── two-qubit error above the default ────────────────────────────────


def test_edge_worse_than_default_scores_worse_than_a_better_edge():
    mapper = CalibrationMapper(_backend({(0, 1): 0.9, (2, 3): 0.025}))
    circ = _circuit(2, [("cz", (0, 1))])
    assert mapper.score_layout({0: 0, 1: 1}, circ) > mapper.score_layout({0: 2, 1: 3}, circ)


def test_pair_avoids_a_broken_edge():
    mapper = CalibrationMapper(_backend({(0, 1): 0.9, (2, 3): 0.025}))
    layout = _layout(mapper, _circuit(2, [("cz", (0, 1))]))
    assert sorted(layout.values()) == [2, 3]


def test_chain_avoids_broken_edges():
    mapper = CalibrationMapper(_backend({(0, 1): 0.9, (1, 2): 0.9, (3, 4): 0.025, (4, 5): 0.025}))
    layout = _layout(mapper, _circuit(3, [("cz", (0, 1)), ("cz", (1, 2))]))
    assert sorted(layout.values()) == [3, 4, 5]


def test_recorded_error_is_reported_in_the_breakdown():
    mapper = CalibrationMapper(_backend({(0, 1): 0.5}))
    result = mapper.run(_circuit(2, [("cz", (0, 1))]), {})
    # gate_error_weight (10) * error (0.5) * one interaction
    assert result.metadata["score_breakdown"]["gate_error"] == pytest.approx(5.0)


def test_uncalibrated_edge_still_uses_the_default_error():
    props = BackendProperties(
        backend="test_device",
        provider="test",
        n_qubits=2,
        basis_gates=("cz",),
        coupling_map=[(0, 1)],
        qubit_properties=[QubitProperties(q, 100.0, 80.0, 0.01) for q in range(2)],
        gate_properties=[],
        timestamp="2026-01-01T00:00:00",
    )
    result = CalibrationMapper(props).run(_circuit(2, [("cz", (0, 1))]), {})
    assert result.metadata["score_breakdown"]["gate_error"] == pytest.approx(10.0 * 0.02)


# ── T1 / T2 of zero ──────────────────────────────────────────────────


@pytest.mark.parametrize(("t1", "t2"), [(0.0, 0.0), (0.0, 70.0), (90.0, 0.0)])
def test_qubit_with_zero_coherence_loses_to_a_working_qubit(t1, t2):
    qubits = [QubitProperties(0, t1, t2, 0.01), QubitProperties(1, 90.0, 70.0, 0.01)]
    mapper = CalibrationMapper(_backend({(0, 1): 0.01}, qubits))
    assert _layout(mapper, _circuit(1, [("x", (0,))])) == {0: 1}


def test_zero_coherence_gives_a_finite_score():
    qubits = [QubitProperties(0, 0.0, 0.0, 0.01), QubitProperties(1, 90.0, 70.0, 0.01)]
    mapper = CalibrationMapper(_backend({(0, 1): 0.01}, qubits))
    circ = _circuit(2, [("cz", (0, 1))])
    result = mapper.run(circ, {})
    assert result.metadata["calibration_score"] < float("inf")
    assert result.metadata["score_breakdown"]["total"] == pytest.approx(
        result.metadata["calibration_score"]
    )


def test_missing_coherence_still_uses_the_default():
    missing = [QubitProperties(0, None, None, 0.01), QubitProperties(1, None, None, 0.01)]
    default = [QubitProperties(0, 100.0, 80.0, 0.01), QubitProperties(1, 100.0, 80.0, 0.01)]
    circ = _circuit(2, [("cz", (0, 1))])
    score_missing = CalibrationMapper(_backend({(0, 1): 0.01}, missing)).score_layout(
        {0: 0, 1: 1}, circ
    )
    score_default = CalibrationMapper(_backend({(0, 1): 0.01}, default)).score_layout(
        {0: 0, 1: 1}, circ
    )
    assert score_missing == pytest.approx(score_default)


# ── provider with a qubit that only appears in gate entries ──────────


def test_provider_and_backend_properties_give_the_same_layout():
    edges = {(0, 1): 0.01, (1, 2): 0.01}
    # no qubit entry for qubit 2
    props = _backend(edges, [QubitProperties(q, 100.0, 80.0, 0.01) for q in (0, 1)], n_qubits=3)
    circ = _circuit(3, [("cz", (0, 1)), ("cz", (1, 2))])
    direct = _layout(CalibrationMapper(props), circ)
    via_provider = _layout(CalibrationMapper(StaticCalibrationProvider(props)), circ)
    assert via_provider == direct
    assert sorted(via_provider.values()) == [0, 1, 2]


def test_circuit_larger_than_the_device_is_still_rejected_via_provider():
    props = _backend({(0, 1): 0.01, (1, 2): 0.01})
    mapper = CalibrationMapper(StaticCalibrationProvider(props))
    with pytest.raises(ValueError, match="only covers 3 physical qubits"):
        mapper.run(_circuit(4, [("cz", (0, 1))]), {})


# ── transform() applies the best-scoring layout ──────────────────────


@pytest.mark.parametrize("seed", range(20))
def test_transform_applies_the_top_ranked_layout(seed):
    rng = random.Random(seed)
    edges = {(i, i + 1): rng.uniform(0.001, 0.019) for i in range(5)}
    qubits = [QubitProperties(q, 100.0, 80.0, rng.uniform(0.001, 0.1)) for q in range(6)]
    mapper = CalibrationMapper(_backend(edges, qubits))
    # logical 3 has no two-qubit gate, so it is placed after the VF2 match
    circ = _circuit(4, [("cz", (0, 1)), ("cz", (1, 2)), ("x", (3,))])
    applied = mapper.run(circ, {}).metadata
    top = mapper.rank_layouts(circ, diversify=False)[0]
    assert applied["calibration_score"] == pytest.approx(top.score)
    assert applied["initial_layout"] == top.layout


def test_ranked_layouts_cover_every_logical_qubit():
    edges = {(i, i + 1): 0.005 + 0.001 * i for i in range(5)}
    mapper = CalibrationMapper(_backend(edges))
    circ = _circuit(4, [("cz", (0, 1)), ("cz", (1, 2)), ("x", (3,))])
    for candidate in mapper.rank_layouts(circ, diversify=False):
        assert sorted(candidate.layout) == [0, 1, 2, 3]
        assert len(set(candidate.layout.values())) == 4


# ── gates on three qubits ────────────────────────────────────────────


def test_three_qubit_gate_links_every_pair_of_operands():
    circ = _circuit(3, [("ccx", (0, 1, 2)), ("ccx", (0, 1, 2))])
    assert CalibrationMapper._extract_interactions(circ) == {(0, 1): 2, (0, 2): 2, (1, 2): 2}


def test_two_qubit_gates_are_counted_as_before():
    circ = _circuit(3, [("cz", (1, 0)), ("cz", (0, 1)), ("cx", (1, 2))])
    assert CalibrationMapper._extract_interactions(circ) == {(0, 1): 2, (1, 2): 1}


def test_toffoli_operands_are_placed_next_to_each_other():
    # 12 qubit line with identical edges. Qubits 0 and 1 read out best, qubit 11 is the next
    # best: placing the target by qubit quality alone would put it ten hops from the controls.
    edges = {(i, i + 1): 0.01 for i in range(11)}
    qubits = [
        QubitProperties(q, 200.0, 150.0, 0.001 if q in (0, 1) else 0.0099 if q == 11 else 0.01)
        for q in range(12)
    ]
    mapper = CalibrationMapper(_backend(edges, qubits))
    layout = _layout(mapper, _circuit(3, [("ccx", (0, 1, 2))] * 5))
    placed = sorted(layout.values())
    assert placed[-1] - placed[0] == 2


def test_fallback_layout_keeps_interacting_qubits_together_and_off_a_broken_edge():
    # A triangle does not embed in a line, so this goes through the greedy fallback.
    # The two best edges, (3, 4) and (6, 7), are far apart; (0, 1) is broken.
    edges = {(i, i + 1): 0.01 for i in range(7)}
    edges.update({(0, 1): 0.9, (3, 4): 0.001, (6, 7): 0.002})
    mapper = CalibrationMapper(_backend(edges))
    gates = [("cz", (0, 1))] * 3 + [("cz", (1, 2))] * 2 + [("cz", (0, 2))]
    layout = _layout(mapper, _circuit(3, gates))
    placed = sorted(layout.values())
    assert placed[-1] - placed[0] == 2
    assert not {0, 1} <= set(placed)


# ── Qiskit seed layouts ──────────────────────────────────────────────


def test_same_qubits_in_a_different_arrangement_is_a_different_layout():
    candidates = [{0: 0, 1: 1, 2: 2}]
    assert CalibrationMapper._layout_already_in({0: 0, 1: 1, 2: 2}, candidates)
    assert not CalibrationMapper._layout_already_in({0: 1, 1: 0, 2: 2}, candidates)


def test_mapper_does_not_lose_to_a_qiskit_seed_layout_it_generated():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.transpiler import CouplingMap, Target

    from qb_compiler.ir.converters.qiskit_converter import to_qiskit

    # 5 qubit line and a 5 qubit circuit that does not embed in it: every layout uses the same
    # five physical qubits, so only the arrangement differs.
    line = [(i, i + 1) for i in range(4)]
    target = Target.from_configuration(
        ["cz", "rz", "sx", "x"],
        num_qubits=5,
        coupling_map=CouplingMap(line + [(b, a) for a, b in line]),
    )
    circ = QBCircuit(n_qubits=5)
    pairs = [(0, 4), (4, 1), (1, 3), (3, 2)] * 2 + [(0, 1)]
    for a, b in pairs:
        circ.add_gate(QBGate(name="cz", qubits=(a, b)))
        circ.add_gate(QBGate(name="sx", qubits=(a,)))
        circ.add_gate(QBGate(name="sx", qubits=(b,)))
    qc = to_qiskit(circ)

    def routed_cz(layout: dict[int, int]) -> int:
        routed = qiskit.transpile(
            qc,
            target=target,
            optimization_level=1,
            initial_layout=[layout[i] for i in range(5)],
            seed_transpiler=42,
        )
        return routed.count_ops().get("cz", 0)

    mapper = CalibrationMapper(_backend(dict.fromkeys(line, 0.01)), qiskit_target=target)
    # Force a poor starting candidate so the outcome depends on the seed layouts being kept.
    worst_first = {0: 0, 4: 1, 1: 2, 3: 4, 2: 3}
    mapper._greedy_layout = lambda *_args, **_kwargs: dict(worst_first)  # type: ignore[method-assign]

    chosen = _layout(mapper, circ)
    seeds = mapper._get_qiskit_seed_layouts(circ, target)
    assert routed_cz(chosen) <= min(routed_cz(seed) for seed in seeds)
