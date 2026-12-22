"""Qiskit-compatible analysis pass wrappers for qb-compiler.

Wraps qb-compiler analysis functionality as Qiskit
:class:`~qiskit.transpiler.basepasses.AnalysisPass` objects so they can
be inserted into any Qiskit pass manager pipeline.
"""

from __future__ import annotations

from typing import Any

from qiskit.transpiler.basepasses import AnalysisPass


def _is_directive(node: Any) -> bool:
    """True for barriers and other directives, which are not operations."""
    return bool(getattr(node.op, "_directive", False))


class QBDepthAnalysis(AnalysisPass):
    """Qiskit analysis pass that records circuit depth in the property set.

    After running, sets ``property_set["qb_depth"]`` to the circuit depth
    and ``property_set["qb_depth_by_type"]`` to ``{gate_name: depth}``, the
    depth of the circuit counting only gates of that name. Two ``h`` gates
    on different qubits are one layer, so they give ``{"h": 1}``.

    Both follow ``QuantumCircuit.depth()``: ``qb_depth`` equals
    ``circuit.depth()`` and each entry of ``qb_depth_by_type`` equals
    ``circuit.depth(lambda inst: inst.operation.name == gate_name)``.
    Barriers and other directives add no layer, but, as in Qiskit, they
    still line up the qubits they span.
    """

    def run(self, dag: Any) -> None:
        """Analyse circuit depth from the DAG representation."""
        nodes = list(dag.topological_op_nodes())
        gate_names = list(dict.fromkeys(n.op.name for n in nodes if not _is_directive(n)))

        self.property_set["qb_depth"] = _depth(nodes, lambda node: not _is_directive(node))
        self.property_set["qb_depth_by_type"] = {
            name: _depth(nodes, lambda node, name=name: node.op.name == name) for name in gate_names
        }


def _depth(nodes: list[Any], counts: Any) -> int:
    """Depth of *nodes* (in topological order) counting those *counts* accepts.

    The rule of ``QuantumCircuit.depth``: every operation brings the wires
    it touches level with the deepest of them, and adds a layer only when
    it is counted.
    """
    level: dict[Any, int] = {}
    depth = 0
    for node in nodes:
        wires = (*node.qargs, *node.cargs)
        reached = max((level.get(w, 0) for w in wires), default=0) + (1 if counts(node) else 0)
        for w in wires:
            level[w] = reached
        depth = max(depth, reached)
    return depth


class QBGateCountAnalysis(AnalysisPass):
    """Qiskit analysis pass that records gate counts in the property set.

    After running, sets:
    - ``property_set["qb_gate_count"]``: total gate count
    - ``property_set["qb_gate_counts_by_type"]``: ``{gate_name: count}``
    - ``property_set["qb_two_qubit_count"]``: count of 2-qubit gates

    Barriers and other directives are not gates and are not counted.
    """

    def run(self, dag: Any) -> None:
        """Count gates in the DAG."""
        counts: dict[str, int] = {}
        total = 0
        two_qubit = 0

        for node in dag.op_nodes():
            if _is_directive(node):
                continue
            gate_name = node.op.name
            counts[gate_name] = counts.get(gate_name, 0) + 1
            total += 1
            if len(node.qargs) >= 2:
                two_qubit += 1

        self.property_set["qb_gate_count"] = total
        self.property_set["qb_gate_counts_by_type"] = counts
        self.property_set["qb_two_qubit_count"] = two_qubit


class QBErrorBudgetAnalysis(AnalysisPass):
    """Qiskit analysis pass that estimates the circuit error budget.

    Uses gate counts and configurable error rates to compute a rough
    error budget.  Sets ``property_set["qb_error_budget"]`` to the
    estimated total error probability.  Barriers and other directives
    contribute no error.

    Parameters
    ----------
    single_qubit_error:
        Assumed single-qubit gate error rate.
    two_qubit_error:
        Assumed two-qubit gate error rate.
    readout_error:
        Assumed per-qubit readout error rate.
    """

    def __init__(
        self,
        *,
        single_qubit_error: float = 0.001,
        two_qubit_error: float = 0.01,
        readout_error: float = 0.01,
    ) -> None:
        super().__init__()
        self._sq_error = single_qubit_error
        self._tq_error = two_qubit_error
        self._ro_error = readout_error

    def run(self, dag: Any) -> None:
        """Estimate the error budget from the DAG."""
        p_ok = 1.0
        n_measurements = 0

        for node in dag.op_nodes():
            if _is_directive(node):
                continue
            n_qubits = len(node.qargs)
            if node.op.name == "measure":
                n_measurements += 1
            elif n_qubits >= 2:
                p_ok *= 1.0 - self._tq_error
            else:
                p_ok *= 1.0 - self._sq_error

        # Readout error
        p_ok *= (1.0 - self._ro_error) ** n_measurements

        self.property_set["qb_error_budget"] = 1.0 - p_ok
        self.property_set["qb_estimated_fidelity"] = p_ok
