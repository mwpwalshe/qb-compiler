"""Qiskit-compatible transformation pass wrappers for qb-compiler.

Wraps qb-compiler optimisation passes as Qiskit
:class:`~qiskit.transpiler.basepasses.TransformationPass` objects.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from qiskit.exceptions import QiskitError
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

    Rewrites every gate that is not in the target basis into basis gates,
    using Qiskit's equivalence library and, for gates the library does not
    know, the gate's own ``definition``.  Gates inside control-flow blocks
    are rewritten too.  Measurements, resets, delays and barriers are left
    as they are.

    A gate with no route to the basis (an opaque gate with no definition,
    for example) is left unchanged and a ``UserWarning`` names it.

    Parameters
    ----------
    target_basis:
        Set of allowed gate names in the target basis.  Gates not in
        this set are decomposed.
    """

    def __init__(self, *, target_basis: set[str] | None = None) -> None:
        super().__init__()
        self._target_basis = target_basis or {"cx", "rz", "sx", "x", "id"}

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Decompose non-basis gates in the DAG.

        Returns the rewritten DAG.  The result is equal to the input as a
        unitary, global phase included.
        """
        basis = set(self._target_basis)
        try:
            return _translate(dag, basis)
        except QiskitError as exc:
            # Something in the circuit cannot be expressed in the basis. Find
            # which gate names, keep those, and translate the rest.
            kept = sorted(_untranslatable_names(dag, basis))
            if not kept:
                raise exc
        warnings.warn(
            f"QBGateDecomposition: no decomposition into {sorted(basis)} for "
            f"{', '.join(kept)}; left unchanged",
            UserWarning,
            stacklevel=2,
        )
        return _translate(dag, basis | set(kept))


def _translate(dag: DAGCircuit, basis: set[str]) -> DAGCircuit:
    """Rewrite *dag* into *basis*; raises ``QiskitError`` when that is impossible."""
    from qiskit.circuit.controlflow import CONTROL_FLOW_OP_NAMES
    from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
    from qiskit.transpiler.passes import BasisTranslator, UnrollCustomDefinitions

    # Control-flow operations stay; the gates inside their blocks are rewritten.
    names = sorted(basis | set(CONTROL_FLOW_OP_NAMES))
    # Gates the library has no rule for are first opened up to their definition.
    dag = UnrollCustomDefinitions(SessionEquivalenceLibrary, names).run(dag)
    return BasisTranslator(SessionEquivalenceLibrary, names).run(dag)


def _untranslatable_names(dag: DAGCircuit, basis: set[str]) -> set[str]:
    """Names of the gates in *dag*, control-flow bodies included, with no route to *basis*."""
    from qiskit.converters import circuit_to_dag
    from qiskit.dagcircuit import DAGCircuit as DagCircuit

    stuck: set[str] = set()
    checked: set[str] = set()
    pending = [dag]
    while pending:
        current = pending.pop()
        for node in current.op_nodes():
            blocks = getattr(node.op, "blocks", None)
            if blocks:
                pending.extend(circuit_to_dag(block) for block in blocks)
                continue
            name = node.op.name
            if name in basis or name in checked or getattr(node.op, "_directive", False):
                continue
            checked.add(name)
            single = DagCircuit()
            single.add_qubits(list(node.qargs))
            single.add_clbits(list(node.cargs))
            single.apply_operation_back(node.op, node.qargs, node.cargs)
            try:
                _translate(single, basis)
            except QiskitError:
                stuck.add(name)
    return stuck
