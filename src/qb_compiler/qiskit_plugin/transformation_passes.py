"""Qiskit-compatible transformation pass wrappers for qb-compiler.

Wraps qb-compiler optimisation passes as Qiskit
:class:`~qiskit.transpiler.basepasses.TransformationPass` objects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qiskit.transpiler.basepasses import TransformationPass

if TYPE_CHECKING:
    from qiskit.dagcircuit import DAGCircuit


class QBGateCancellation(TransformationPass):
    """Qiskit transformation pass that cancels adjacent self-inverse gate pairs.

    Scans the DAG for two identical self-inverse gates (CX-CX, CZ-CZ, H-H,
    X-X, Y-Y, Z-Z, SWAP-SWAP) acting on the same qubits in the same order,
    with nothing between them on any of those qubits, and removes the pair.

    A pair is only removed when the second gate directly follows the first on
    every qubit the gate touches. ``CX(0, 1) - H(1) - CX(0, 1)`` is left
    alone: the two CX gates touch on qubit 0 but not on qubit 1. An odd run
    such as ``H - H - H`` reduces to a single ``H``.

    Rotation gates are not merged by this pass.

    Parameters
    ----------
    max_iterations:
        Maximum number of cancellation sweeps.  Each sweep may reveal
        new cancellation opportunities.  Default is 3.
    """

    # Self-inverse gates that cancel when applied twice in succession
    _SELF_INVERSE = frozenset({"cx", "cz", "h", "x", "y", "z", "swap"})

    def __init__(self, *, max_iterations: int = 3) -> None:
        super().__init__()
        self._max_iterations = max_iterations

    @classmethod
    def _cancellable(cls, node: Any) -> bool:
        """True for an unconditioned, purely quantum self-inverse gate node."""
        op = getattr(node, "op", None)
        if op is None or op.name not in cls._SELF_INVERSE:
            return False
        if getattr(node, "cargs", ()):
            return False
        return getattr(op, "condition", None) is None

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Run gate cancellation on the DAG.

        This is a structural pass: it looks for patterns in the DAG
        topology rather than doing full unitary simulation.

        Returns the (potentially modified) DAG.
        """
        for _iteration in range(self._max_iterations):
            # Node ids, not Python object ids: Qiskit hands out a fresh
            # wrapper object each time a node is looked up.
            paired: set[int] = set()
            nodes_to_remove: list[Any] = []

            for node in dag.topological_op_nodes():
                if node._node_id in paired or not self._cancellable(node):
                    continue

                # The partner must be the ONLY successor. A gate has one
                # outgoing edge per qubit, so a single distinct successor
                # means the same node follows on every qubit it touches.
                successors = list(dag.successors(node))
                if len(successors) != 1:
                    continue
                partner = successors[0]
                if not self._cancellable(partner) or partner._node_id in paired:
                    continue
                if partner.op.name != node.op.name or partner.qargs != node.qargs:
                    continue

                paired.update((node._node_id, partner._node_id))
                nodes_to_remove.extend((node, partner))

            if not nodes_to_remove:
                break
            for n in nodes_to_remove:
                dag.remove_op_node(n)

        return dag


class QBGateDecomposition(TransformationPass):
    """Qiskit transformation pass for basis gate decomposition.

    Decomposes gates not in the target basis set into sequences of
    basis gates.  This is a simplified version that handles common
    decompositions; for full decomposition, use Qiskit's built-in
    :class:`BasisTranslator`.

    Parameters
    ----------
    target_basis:
        Set of allowed gate names in the target basis.  Gates not in
        this set will be decomposed if a decomposition rule exists.
    """

    def __init__(self, *, target_basis: set[str] | None = None) -> None:
        super().__init__()
        self._target_basis = target_basis or {"cx", "rz", "sx", "x", "id"}

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Decompose non-basis gates in the DAG.

        Currently delegates to Qiskit's built-in decomposition for
        gates that have a ``definition`` property.  Gates without a
        definition that are not in the target basis are left unchanged
        with a warning.

        Returns the (potentially modified) DAG.
        """
        import logging

        logger = logging.getLogger(__name__)

        nodes_to_decompose = []
        for node in dag.op_nodes():
            if node.op.name not in self._target_basis:
                nodes_to_decompose.append(node)

        for node in nodes_to_decompose:
            if hasattr(node.op, "definition") and node.op.definition is not None:
                from qiskit.converters import circuit_to_dag

                sub_dag = circuit_to_dag(node.op.definition)
                dag.substitute_node_with_dag(node, sub_dag)
            else:
                logger.debug(
                    "QBGateDecomposition: no decomposition for %s, keeping as-is",
                    node.op.name,
                )

        return dag
