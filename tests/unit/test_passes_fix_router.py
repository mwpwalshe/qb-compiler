"""Router fixes: device wider than the circuit, final layout, path cost.

Before 0.14.1 both routers raised ``IndexError`` when a route passed through
a device qubit outside the circuit's register, returned a circuit permuted by
the inserted SWAPs without reporting the permutation, and chose paths by
plain shortest distance although a SWAP edge costs three two-qubit gates and
the last edge of the path only one.
"""

from __future__ import annotations

import itertools
import random
from typing import TYPE_CHECKING

import pytest
from qiskit.circuit.library import PermutationGate
from qiskit.quantum_info import Operator, Statevector

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.converters.qiskit_converter import to_qiskit
from qb_compiler.ir.operations import QBGate
from qb_compiler.passes.mapping import CorrelatedErrorRouter
from qb_compiler.passes.mapping.noise_aware_router import NoiseAwareRouter

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

ROUTERS = [NoiseAwareRouter, CorrelatedErrorRouter]


def _circuit(n_qubits: int, gates: list[QBGate], n_clbits: int = 0) -> QBCircuit:
    circ = QBCircuit(n_qubits=n_qubits, n_clbits=n_clbits)
    for gate in gates:
        circ.add_gate(gate)
    return circ


def _gates_only(circ: QBCircuit, n_qubits: int) -> QuantumCircuit:
    """The gates of *circ* on an *n_qubits* register, measurements dropped."""
    wide = QBCircuit(n_qubits=n_qubits)
    for gate in circ.gates:
        wide.add_gate(gate)
    return to_qiskit(wide)


def _equal_after_undoing_layout(
    original: QBCircuit, routed: QBCircuit, final_layout: dict[int, int]
) -> bool:
    """True if *routed* followed by the inverse of *final_layout* equals *original*."""
    n = routed.n_qubits
    assert sorted(final_layout) == list(range(n))
    assert sorted(final_layout.values()) == list(range(n))
    undone = _gates_only(routed, n)
    # Position q takes the state from final_layout[q].
    undone.append(PermutationGate([final_layout[q] for q in range(n)]), range(n))
    return bool(Operator(_gates_only(original, n)).equiv(Operator(undone)))


def _all_two_qubit_gates_on_edges(circ: QBCircuit, coupling: list[tuple[int, int]]) -> bool:
    edges = {frozenset(e) for e in coupling}
    return all(frozenset(g.qubits) in edges for g in circ.gates if g.num_qubits == 2)


# ── device wider than the circuit ────────────────────────────────────


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_route_through_a_device_qubit_outside_the_circuit_register(router_cls: type) -> None:
    coupling = [(0, 2), (2, 1)]  # line 0 - 2 - 1
    circ = _circuit(2, [QBGate("h", (0,)), QBGate("cx", (0, 1))])

    result = router_cls(coupling).run(circ, {})

    assert result.circuit.n_qubits == 3
    assert _all_two_qubit_gates_on_edges(result.circuit, coupling)
    assert _equal_after_undoing_layout(circ, result.circuit, result.metadata["final_layout"])


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_register_is_not_widened_when_no_outside_qubit_is_used(router_cls: type) -> None:
    coupling = [(0, 1), (1, 2), (2, 3), (3, 4)]
    circ = _circuit(3, [QBGate("cx", (0, 2))])

    result = router_cls(coupling).run(circ, {})

    assert result.circuit.n_qubits == 3
    assert sorted(result.metadata["final_layout"]) == [0, 1, 2]


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_measurement_follows_the_qubit_onto_the_wider_register(router_cls: type) -> None:
    coupling = [(0, 2), (2, 1)]
    circ = _circuit(2, [QBGate("x", (0,)), QBGate("cx", (0, 1))], n_clbits=2)
    circ.add_measurement(0, 0)
    circ.add_measurement(1, 1)

    result = router_cls(coupling).run(circ, {})
    routed = result.circuit

    # x(0) cx(0,1) on |00> gives 11 on the two measured qubits.
    measured = [m.qubit for m in sorted(routed.measurements, key=lambda m: m.clbit)]
    probs = Statevector(_gates_only(routed, routed.n_qubits)).probabilities(measured)
    assert probs[3] == pytest.approx(1.0)
    assert measured == [result.metadata["final_layout"][0], result.metadata["final_layout"][1]]


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_qubit_absent_from_the_coupling_map_raises_value_error(router_cls: type) -> None:
    circ = _circuit(3, [QBGate("cx", (0, 2))])

    with pytest.raises(ValueError, match="No path"):
        router_cls([(0, 1)]).run(circ, {})


# ── final layout ─────────────────────────────────────────────────────


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_final_layout_is_reported_and_undoes_the_permutation(router_cls: type) -> None:
    coupling = [(0, 1), (1, 2)]
    circ = _circuit(3, [QBGate("h", (0,)), QBGate("cx", (0, 2))])

    ctx: dict = {}
    result = router_cls(coupling).run(circ, ctx)

    layout = result.metadata["final_layout"]
    assert ctx["final_layout"] == layout
    assert layout != {0: 0, 1: 1, 2: 2}
    assert not Operator(to_qiskit(circ)).equiv(Operator(to_qiskit(result.circuit)))
    assert _equal_after_undoing_layout(circ, result.circuit, layout)


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_final_layout_is_identity_when_nothing_is_routed(router_cls: type) -> None:
    circ = _circuit(3, [QBGate("cx", (0, 1)), QBGate("cx", (1, 2))])

    ctx: dict = {}
    result = router_cls([(0, 1), (1, 2)]).run(circ, ctx)

    assert result.metadata["final_layout"] == {0: 0, 1: 1, 2: 2}
    assert ctx["final_layout"] == {0: 0, 1: 1, 2: 2}


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_random_circuits_match_after_undoing_final_layout(router_cls: type) -> None:
    rng = random.Random(20261222)
    routed_any = 0
    for _ in range(120):
        n_device = rng.randint(2, 6)
        # Random tree plus a few extra edges, so the device is connected.
        coupling = [(i, rng.randrange(i)) for i in range(1, n_device)]
        coupling += [
            (a, b)
            for a in range(n_device)
            for b in range(a)
            if (a, b) not in coupling and rng.random() < 0.15
        ]
        errors = {edge: rng.uniform(0.001, 0.1) for edge in coupling}
        n_circuit = rng.randint(2, n_device)
        gates: list[QBGate] = []
        for _ in range(10):
            if rng.random() < 0.5:
                gates.append(
                    QBGate(
                        rng.choice(["rx", "ry"]), (rng.randrange(n_circuit),), (rng.uniform(0, 6),)
                    )
                )
            else:
                gates.append(QBGate("cx", tuple(rng.sample(range(n_circuit), 2))))
        circ = _circuit(n_circuit, gates)

        result = router_cls(coupling, errors).run(circ, {})

        routed_any += result.metadata["swaps_inserted"] > 0
        assert _all_two_qubit_gates_on_edges(result.circuit, coupling), (coupling, gates)
        assert _equal_after_undoing_layout(circ, result.circuit, result.metadata["final_layout"]), (
            coupling,
            gates,
        )
    assert routed_any > 20


# ── path cost ────────────────────────────────────────────────────────


def _fidelity(circ: QBCircuit, errors: dict[tuple[int, int], float]) -> float:
    fidelity = 1.0
    for gate in circ.gates:
        if gate.num_qubits == 2:
            a, b = sorted(gate.qubits)
            fidelity *= 1.0 - errors[(a, b)]
    return fidelity


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_route_with_cheap_swap_and_costly_gate_edge_beats_two_medium_edges(
    router_cls: type,
) -> None:
    # 0 -> 3 via qubit 1 (0.001 then 0.045) or via qubit 2 (0.022 then 0.022).
    # The SWAP edge is paid three times and the gate edge once, so via qubit 1
    # is better although the plain sum of errors is higher.
    errors = {(0, 1): 0.001, (1, 3): 0.045, (0, 2): 0.022, (2, 3): 0.022}
    circ = _circuit(4, [QBGate("cx", (0, 3))])

    chosen = router_cls(list(errors), errors).run(circ, {}).circuit
    via_1 = router_cls([(0, 1), (1, 3)], errors).run(circ, {}).circuit
    via_2 = router_cls([(0, 2), (2, 3)], errors).run(circ, {}).circuit

    assert _fidelity(via_1, errors) > _fidelity(via_2, errors)
    assert _fidelity(chosen, errors) == pytest.approx(_fidelity(via_1, errors))
    assert chosen.gates[-1].qubits == (1, 3)


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_chosen_route_is_never_worse_than_any_simple_path(router_cls: type) -> None:
    rng = random.Random(7)
    for _ in range(150):
        n = rng.randint(3, 6)
        coupling = [(i, rng.randrange(i)) for i in range(1, n)]
        coupling += [
            (a, b)
            for a in range(n)
            for b in range(a)
            if (a, b) not in coupling and rng.random() < 0.4
        ]
        errors = {tuple(sorted(e)): rng.uniform(0.001, 0.2) for e in coupling}
        edges = set(errors)
        src, tgt = rng.sample(range(n), 2)
        if tuple(sorted((src, tgt))) in edges:
            continue
        circ = _circuit(n, [QBGate("cx", (src, tgt))])

        chosen = _fidelity(router_cls(coupling, errors).run(circ, {}).circuit, errors)

        # Brute force: every simple path from src to tgt, SWAPs on all but the last edge.
        best = 0.0
        others = [q for q in range(n) if q not in (src, tgt)]
        for k in range(1, len(others) + 1):
            for middle in itertools.permutations(others, k):
                path = [src, *middle, tgt]
                hops = [tuple(sorted(h)) for h in itertools.pairwise(path)]
                if not all(h in edges for h in hops):
                    continue
                fidelity = 1.0 - errors[hops[-1]]
                for hop in hops[:-1]:
                    fidelity *= (1.0 - errors[hop]) ** 3
                best = max(best, fidelity)
        assert chosen == pytest.approx(best), (coupling, errors, src, tgt)


@pytest.mark.parametrize("router_cls", ROUTERS)
def test_uniform_errors_still_take_a_fewest_swaps_route(router_cls: type) -> None:
    coupling = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]  # ring of five
    circ = _circuit(5, [QBGate("cx", (0, 2))])

    result = router_cls(coupling).run(circ, {})

    assert result.metadata["swaps_inserted"] == 1
