"""Noise-aware SWAP router.

Inserts SWAP gates to route 2-qubit operations to physically adjacent qubits
on the coupling map, choosing paths that minimise accumulated gate error
rather than simply minimising SWAP count.

Algorithm
---------
1. Build a weighted ``rustworkx.PyGraph`` from the coupling map where each
   edge weight is ``-log(1 - gate_error)``.  Shortest path in this metric
   corresponds to highest-fidelity routing path.
2. Iterate over circuit operations in order.  For each 2-qubit gate:
   a. Look up the *current* physical locations of its logical qubits
      (tracking the permutation induced by prior SWAPs).
   b. If the two physical qubits are adjacent on the coupling graph, emit the
      gate directly.
   c. Otherwise, pick the path whose route costs least and insert SWAPs
      along it to bring the qubits together.  Update the permutation after
      each SWAP.
3. Single-qubit gates and measurements are re-mapped through the current
   permutation and emitted unchanged.

Each SWAP decomposes into 3 CX gates, so the error contribution of a single
SWAP on edge ``(a, b)`` is ``3 * cx_error(a, b)``.  The gate itself runs once
on the last edge of the path, so a path's cost is three times the weight of
every edge but the last, plus the weight of the last.  That is the quantity
minimised; a plain shortest path weights every edge the same and can pick
the worse route.

Register and layout
-------------------
Circuit qubit ``i`` starts on physical qubit ``i``.  If a route passes through
a device qubit beyond the circuit's register, the routed circuit is widened
to include it.  The SWAPs leave the qubits permuted; the permutation is
reported as ``final_layout`` (``{qubit: physical qubit holding its state at
the end}``) in both the pass metadata and the context.  Measurements are
already re-mapped, so counts need no correction; a comparison of unitaries or
statevectors must undo ``final_layout`` first.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import rustworkx as rx

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBBarrier, QBGate, QBMeasure
from qb_compiler.passes.base import PassResult, TransformationPass

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Default 2-qubit gate error used when calibration data is missing for an edge.
_DEFAULT_EDGE_ERROR = 0.01

# A route must beat the plain shortest path by more than this to replace it,
# so that ties (uniform errors, for instance) keep resolving the same way.
_COST_TIE_TOL = 1e-12


def _lowest_cost_path(
    graph: rx.PyGraph,
    qubit_to_node: dict[int, int],
    node_to_qubit: dict[int, int],
    source: int,
    target: int,
) -> list[int]:
    """Return the physical-qubit path from *source* to *target* that is cheapest to route.

    Routing along ``[p0, ..., pk]`` SWAPs across every edge but the last
    (three two-qubit gates each) and then runs the gate once on the last
    edge, so the cost is ``3 * sum(w[:-1]) + w[-1]``.  The cheapest such
    path ends at some neighbour ``u`` of *target* and reaches ``u`` by a
    shortest path, so it is enough to compare one candidate per neighbour.

    Raises ``ValueError`` if the two qubits are not connected.
    """
    src_node = qubit_to_node.get(source)
    tgt_node = qubit_to_node.get(target)
    no_path = ValueError(
        f"No path between physical qubit {source} and {target} in the coupling graph"
    )
    if src_node is None or tgt_node is None:
        raise no_path

    # {node: [node_path]} and {node: distance} for everything reachable.
    paths = rx.dijkstra_shortest_paths(graph, src_node, weight_fn=float)
    dists = rx.dijkstra_shortest_path_lengths(graph, src_node, edge_cost_fn=float)
    if tgt_node not in paths:
        raise no_path

    # Start from the plain shortest path and keep it unless another route
    # is strictly cheaper.
    best_path = list(paths[tgt_node])
    last_weight = float(graph.get_edge_data(best_path[-2], tgt_node))
    best_cost = 3.0 * (dists[tgt_node] - last_weight) + last_weight

    for nb_node in graph.neighbors(tgt_node):
        if nb_node not in paths:
            continue
        prefix = list(paths[nb_node])
        if tgt_node in prefix:
            continue
        cost = 3.0 * dists[nb_node] + float(graph.get_edge_data(nb_node, tgt_node))
        if best_cost - cost > _COST_TIE_TOL:
            best_cost = cost
            best_path = [*prefix, tgt_node]

    return [node_to_qubit[nid] for nid in best_path]


def _expand_multi_qubit_gates(circuit: QBCircuit) -> QBCircuit:
    """*circuit* with every gate on three or more qubits written in ``cx`` and one-qubit gates.

    A router moves two qubits next to each other. A gate on three qubits has
    no single edge to sit on, so it is opened into two-qubit gates first and
    each of those is routed. Raises ``ValueError`` for a gate with no known
    decomposition, because passing it through unrouted would put it on
    qubits that are not coupled.
    """
    if not any(isinstance(op, QBGate) and op.num_qubits > 2 for op in circuit.iter_ops()):
        return circuit

    from qb_compiler.passes.transformation.native_basis import _through_qiskit

    expanded = QBCircuit(n_qubits=circuit.n_qubits, n_clbits=circuit.n_clbits, name=circuit.name)
    for op in circuit.iter_ops():
        if isinstance(op, QBBarrier):
            expanded.add_barrier(op.qubits)
        elif isinstance(op, QBMeasure):
            expanded.add_measurement(op.qubit, op.clbit)
        elif isinstance(op, QBGate) and op.num_qubits > 2:
            parts = _through_qiskit(
                op.name, op.num_qubits, tuple(op.params), ("cx", "rz", "sx", "x")
            )
            if parts is None:
                raise ValueError(
                    f"Cannot route gate {op.name!r} on {op.num_qubits} qubits: it has no known "
                    "decomposition into two-qubit gates. Decompose it before routing."
                )
            for name, positions, params in parts:
                expanded.add_gate(
                    QBGate(
                        name=name,
                        qubits=tuple(op.qubits[i] for i in positions),
                        params=params,
                        condition=op.condition,
                    )
                )
        elif isinstance(op, QBGate):
            expanded.add_gate(op)
    return expanded


def _trim_register(routed: QBCircuit, min_qubits: int) -> QBCircuit:
    """Narrow *routed* to the qubits it uses, but never below *min_qubits*.

    Routing works on a register as wide as the device so a route may pass
    through any device qubit.  The result keeps the input circuit's width
    unless a higher physical qubit was actually used.
    """
    highest = -1
    for op in routed.iter_ops():
        qubits = (op.qubit,) if isinstance(op, QBMeasure) else op.qubits
        highest = max(highest, *qubits) if qubits else highest
    width = max(min_qubits, highest + 1)
    if width == routed.n_qubits:
        return routed

    trimmed = QBCircuit(n_qubits=width, n_clbits=routed.n_clbits, name=routed.name)
    for op in routed.iter_ops():
        if isinstance(op, QBGate):
            trimmed.add_gate(op)
        elif isinstance(op, QBMeasure):
            trimmed.add_measurement(op.qubit, op.clbit)
        elif isinstance(op, QBBarrier):
            trimmed.add_barrier(op.qubits)
    return trimmed


class NoiseAwareRouter(TransformationPass):
    """Route 2-qubit gates through lowest-error SWAP paths.

    Parameters
    ----------
    coupling_map :
        Edges ``[(q0, q1), ...]`` describing physical connectivity.  Treated
        as undirected.
    gate_errors :
        Mapping ``(q0, q1) -> error_rate`` for the native 2-qubit gate on
        each edge.  Both directions ``(a, b)`` and ``(b, a)`` are accepted
        and merged.  Missing edges default to *default_error*.
    default_error :
        Fallback 2-qubit gate error for edges absent from *gate_errors*.

    Notes
    -----
    The routed circuit is permuted by the inserted SWAPs.  The pass reports
    the permutation as ``final_layout`` in ``PassResult.metadata`` and in
    the context: ``final_layout[q]`` is the physical qubit that holds the
    state of circuit qubit ``q`` at the end.
    """

    def __init__(
        self,
        coupling_map: Sequence[tuple[int, int]],
        gate_errors: dict[tuple[int, int], float] | None = None,
        default_error: float = _DEFAULT_EDGE_ERROR,
    ) -> None:
        self._coupling_map = list(coupling_map)
        self._gate_errors = gate_errors or {}
        self._default_error = default_error

        # Build undirected adjacency set for quick neighbour checks.
        self._adjacency: dict[int, set[int]] = {}
        for q0, q1 in self._coupling_map:
            self._adjacency.setdefault(q0, set()).add(q1)
            self._adjacency.setdefault(q1, set()).add(q0)

        # Build rustworkx weighted graph.
        self._graph, self._node_to_qubit, self._qubit_to_node = self._build_weighted_graph()

    # ── BasePass interface ────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "noise_aware_router"

    def transform(self, circuit: QBCircuit, context: dict) -> PassResult:
        """Route *circuit* and return the routed version.

        A gate on three or more qubits is opened into ``cx`` and one-qubit
        gates first, and those are routed.
        """
        circuit = _expand_multi_qubit_gates(circuit)
        # Route on a register that covers the whole device: a path may pass
        # through device qubits the circuit does not use.
        n_register = max(circuit.n_qubits, max(self._qubit_to_node, default=-1) + 1)

        # logical -> physical mapping (identity at start)
        log_to_phys: list[int] = list(range(n_register))
        # physical -> logical (inverse)
        phys_to_log: list[int] = list(range(n_register))

        routed = QBCircuit(
            n_qubits=n_register,
            n_clbits=circuit.n_clbits,
            name=circuit.name,
        )

        swaps_inserted = 0
        total_fidelity_cost = 0.0  # sum of -log(1-err) for every SWAP edge

        for op in circuit.iter_ops():
            if isinstance(op, QBBarrier):
                # Remap barrier qubits through current permutation.
                new_qubits = tuple(log_to_phys[q] for q in op.qubits)
                routed.add_barrier(new_qubits)

            elif isinstance(op, QBMeasure):
                phys = log_to_phys[op.qubit]
                routed.add_measurement(phys, op.clbit)

            elif isinstance(op, QBGate):
                if op.num_qubits == 1:
                    phys = log_to_phys[op.qubits[0]]
                    routed.add_gate(
                        QBGate(
                            name=op.name,
                            qubits=(phys,),
                            params=op.params,
                            condition=op.condition,
                        )
                    )
                elif op.num_qubits == 2:
                    phys0 = log_to_phys[op.qubits[0]]
                    phys1 = log_to_phys[op.qubits[1]]

                    if self._are_adjacent(phys0, phys1):
                        # Already adjacent: emit directly.
                        routed.add_gate(
                            QBGate(
                                name=op.name,
                                qubits=(phys0, phys1),
                                params=op.params,
                                condition=op.condition,
                            )
                        )
                    else:
                        # Route through the cheapest path.
                        path = self._shortest_path(phys0, phys1)
                        # path = [phys0, ..., phys1]
                        # Insert SWAPs along path[0:-2] to move phys0 next to phys1.
                        # After SWAPs along (path[0],path[1]), ..., (path[-3],path[-2]),
                        # the logical qubit originally at phys0 ends up at path[-2],
                        # which is adjacent to path[-1] == phys1.
                        for i in range(len(path) - 2):
                            a, b = path[i], path[i + 1]
                            self._emit_swap(routed, a, b)
                            swaps_inserted += 1
                            total_fidelity_cost += self._edge_weight(a, b) * 3

                            # Update permutation.
                            log_a = phys_to_log[a]
                            log_b = phys_to_log[b]
                            # Swap physical assignments.
                            log_to_phys[log_a] = b
                            log_to_phys[log_b] = a
                            phys_to_log[a] = log_b
                            phys_to_log[b] = log_a

                        # Now the logical qubit at op.qubits[0] is at path[-2],
                        # and op.qubits[1] is still at phys1 = path[-1].
                        new_phys0 = log_to_phys[op.qubits[0]]
                        new_phys1 = log_to_phys[op.qubits[1]]
                        routed.add_gate(
                            QBGate(
                                name=op.name,
                                qubits=(new_phys0, new_phys1),
                                params=op.params,
                                condition=op.condition,
                            )
                        )
                else:  # pragma: no cover - expanded above
                    raise ValueError(f"Cannot route gate {op.name!r} on {op.num_qubits} qubits")

        # Keep the input width unless a route used a qubit beyond it.
        routed = _trim_register(routed, circuit.n_qubits)

        # Where each qubit's state ends up.  Qubits past the trimmed width
        # were never swapped, so this is a permutation of the register.
        final_layout = {q: log_to_phys[q] for q in range(routed.n_qubits)}

        # Populate context (property_set).
        context["swaps_inserted"] = swaps_inserted
        context["routing_fidelity_cost"] = total_fidelity_cost
        context["final_layout"] = dict(final_layout)

        modified = swaps_inserted > 0
        return PassResult(
            circuit=routed,
            metadata={
                "swaps_inserted": swaps_inserted,
                "routing_fidelity_cost": round(total_fidelity_cost, 8),
                "final_layout": dict(final_layout),
            },
            modified=modified,
        )

    # ── internal helpers ──────────────────────────────────────────────

    def _build_weighted_graph(
        self,
    ) -> tuple[rx.PyGraph, dict[int, int], dict[int, int]]:
        """Build an undirected weighted graph for Dijkstra routing.

        Returns (graph, node_id->qubit, qubit->node_id).
        """
        graph = rx.PyGraph()
        qubit_to_node: dict[int, int] = {}
        node_to_qubit: dict[int, int] = {}

        # Collect all qubit indices that appear in the coupling map.
        all_qubits: set[int] = set()
        for q0, q1 in self._coupling_map:
            all_qubits.add(q0)
            all_qubits.add(q1)

        for q in sorted(all_qubits):
            nid = graph.add_node(q)
            qubit_to_node[q] = nid
            node_to_qubit[nid] = q

        # Add edges (undirected: deduplicate).
        seen_edges: set[tuple[int, int]] = set()
        for q0, q1 in self._coupling_map:
            key = (min(q0, q1), max(q0, q1))
            if key in seen_edges:
                continue
            seen_edges.add(key)
            w = self._edge_weight(q0, q1)
            graph.add_edge(qubit_to_node[q0], qubit_to_node[q1], w)

        return graph, node_to_qubit, qubit_to_node

    def _edge_weight(self, q0: int, q1: int) -> float:
        """Return ``-log(1 - error)`` for the edge ``(q0, q1)``."""
        err = self._gate_errors.get((q0, q1))
        if err is None:
            err = self._gate_errors.get((q1, q0))
        if err is None:
            err = self._default_error
        # Clamp to avoid log(0) or negative weights.
        err = max(min(err, 0.999), 1e-12)
        return -math.log(1.0 - err)

    def _are_adjacent(self, q0: int, q1: int) -> bool:
        return q1 in self._adjacency.get(q0, set())

    def _shortest_path(self, source: int, target: int) -> list[int]:
        """Return the list of physical qubits on the cheapest path to route.

        The cost counts three two-qubit gates for every SWAP edge and one
        for the edge the gate runs on; see :func:`_lowest_cost_path`.
        """
        return _lowest_cost_path(
            self._graph, self._qubit_to_node, self._node_to_qubit, source, target
        )

    @staticmethod
    def _emit_swap(circuit: QBCircuit, q0: int, q1: int) -> None:
        """Decompose a SWAP into 3 CX gates and append to *circuit*."""
        circuit.add_gate(QBGate(name="cx", qubits=(q0, q1)))
        circuit.add_gate(QBGate(name="cx", qubits=(q1, q0)))
        circuit.add_gate(QBGate(name="cx", qubits=(q0, q1)))
