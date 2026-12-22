"""Qiskit TransformationPass powered by live calibration data.

:class:`QBCalibrationPass` is a Qiskit ``TransformationPass`` that uses
per-qubit and per-gate error rates from a ``Backend`` or ``Target`` to
optimise circuit layout and cancel redundant gates.

Usage inside a Qiskit pass pipeline::

    from qb_compiler.qiskit_plugin.calibration_pass import QBCalibrationPass

    pass_ = QBCalibrationPass(backend=backend)
    dag_out = pass_.run(dag)

Usage with the convenience factory::

    from qb_compiler import passmanager

    pm = passmanager(backend)
    compiled = pm.run(circuit)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.layout import Layout

from qb_compiler.qiskit_plugin.transpiler_plugin import (
    _choose_physical_qubits,
    _record_calibration_layout,
)

if TYPE_CHECKING:
    from qiskit.dagcircuit import DAGCircuit

logger = logging.getLogger(__name__)


class QBCalibrationPass(TransformationPass):
    """Calibration-aware transformation pass for Qiskit pipelines.

    Accepts a Qiskit ``Backend`` or ``Target`` at init.  During ``run()``,
    the pass:

    1. Scores physical qubits using calibration data (gate error, readout
       error, T1/T2 coherence).
    2. Sets an optimal ``layout`` in ``property_set`` so downstream routing
       passes (e.g. ``SabreSwap``) place virtual qubits on the best hardware.
       Qubits that share a two-qubit gate are placed on coupled physical
       qubits when the circuit fits the device that way.
    3. Cancels adjacent self-inverse gate pairs (H-H, CX-CX, etc.) to
       reduce gate count.

    Parameters
    ----------
    backend :
        A Qiskit ``Backend`` instance (e.g. from ``QiskitRuntimeService``).
        Calibration is extracted from ``backend.target``.
    target :
        A Qiskit ``Target`` directly.  Used when no ``Backend`` is available.
    """

    def __init__(
        self,
        backend: Any | None = None,
        target: Any | None = None,
    ) -> None:
        super().__init__()
        self._target = None
        self._qubit_scores: dict[int, float] = {}
        self._coupling: list[tuple[int, int]] = []
        self._edge_err: dict[tuple[int, int], float] = {}

        if backend is not None:
            self._target = getattr(backend, "target", None)
        elif target is not None:
            self._target = target
        if self._target is not None:
            self._qubit_scores = _score_qubits_from_target(self._target)
            self._coupling, self._edge_err = _edges_from_target(self._target)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Apply calibration-aware layout and gate cancellation.

        Sets ``property_set["layout"]`` when calibration data is available,
        then cancels adjacent self-inverse gate pairs in the DAG.

        Parameters
        ----------
        dag :
            Input DAG circuit.

        Returns
        -------
        DAGCircuit
            The optimised DAG.
        """
        # --- Step 1: set calibration-optimal layout -----------------------
        if self._qubit_scores:
            n_virtual = dag.num_qubits()
            if len(self._qubit_scores) >= n_virtual:
                best_physical, embedded = _choose_physical_qubits(
                    dag, self._qubit_scores, self._coupling, self._edge_err
                )
                if embedded:
                    layout_dict = {}
                    for v_idx, v_qubit in enumerate(dag.qubits):
                        layout_dict[v_qubit] = best_physical[v_idx]
                    _record_calibration_layout(self.property_set, Layout(layout_dict))
                    logger.info(
                        "QBCalibrationPass: mapped %d qubits to physical %s",
                        n_virtual,
                        best_physical,
                    )
                else:
                    # Scattered best qubits cost more in SWAPs than they save.
                    logger.info(
                        "QBCalibrationPass: the circuit cannot be placed on coupled "
                        "qubits without SWAPs; no layout set"
                    )

        # --- Step 2: gate cancellation ------------------------------------
        dag = _cancel_self_inverse(dag)

        return dag


def _score_qubits_from_target(target: Any) -> dict[int, float]:
    """Score physical qubits from a Qiskit Target: lower is better.

    Combines gate error, readout error and, when the target reports them,
    T1 and T2 into a single quality metric per qubit. A qubit with no T1 or
    T2 on a target that reports them for others is scored with the shortest
    value reported.
    """
    n_qubits = target.num_qubits
    scores: dict[int, float] = {}
    coherence = _coherence_us_from_target(target)
    shortest: dict[str, float] = {}
    for key in ("t1", "t2"):
        reported = [value for row in coherence.values() if (value := row[key]) is not None]
        if reported:
            shortest[key] = min(reported)

    for qubit in range(n_qubits):
        gate_errors: list[float] = []
        readout_err = 0.05  # pessimistic default

        for op_name in target.operation_names:
            try:
                props = target[op_name].get((qubit,))
            except (KeyError, TypeError):
                props = None
            if props is None:
                continue

            if op_name == "measure" and props.error is not None:
                readout_err = props.error
            elif props.error is not None:
                gate_errors.append(props.error)

        # Also check 2Q gate errors on edges touching this qubit
        for op_name in target.operation_names:
            try:
                qargs_list = target.qargs_for_operation_name(op_name)
            except Exception:
                continue
            if qargs_list is None:
                continue  # defined on every qubit, with no per-edge data
            for qargs in qargs_list:
                if len(qargs) == 2 and qubit in qargs:
                    try:
                        props = target[op_name].get(qargs)
                    except (KeyError, TypeError):
                        continue
                    if props is not None and props.error is not None:
                        gate_errors.append(props.error)

        avg_gate_err = sum(gate_errors) / len(gate_errors) if gate_errors else 0.01
        score = 0.35 * readout_err + 0.65 * avg_gate_err
        # Same weight and form as the T1/T2 terms of the snapshot scorer:
        # 0.10 / T in microseconds, with anything under 1 us at full penalty.
        for key, fallback in shortest.items():
            # A key absent from ``shortest`` is one no qubit reports at all.
            value = coherence.get(qubit, {}).get(key)
            score += 0.10 / max(fallback if value is None else value, 1.0)
        scores[qubit] = score

    return scores


def _coherence_us_from_target(target: Any) -> dict[int, dict[str, float | None]]:
    """``{qubit: {"t1": us, "t2": us}}`` for the qubits *target* describes."""
    out: dict[int, dict[str, float | None]] = {}
    for qubit, props in enumerate(getattr(target, "qubit_properties", None) or []):
        if props is None:
            continue
        t1 = getattr(props, "t1", None)
        t2 = getattr(props, "t2", None)
        out[qubit] = {
            "t1": None if t1 is None else float(t1) * 1e6,
            "t2": None if t2 is None else float(t2) * 1e6,
        }
    return out


def _edges_from_target(
    target: Any,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float]]:
    """Coupled qubit pairs of *target* and the best two-qubit error on each.

    Both are empty for a target with no per-pair two-qubit gates, such as one
    whose two-qubit gate is defined on every pair.
    """
    coupling: list[tuple[int, int]] = []
    edge_err: dict[tuple[int, int], float] = {}
    for op_name in target.operation_names:
        try:
            qargs_list = target.qargs_for_operation_name(op_name)
        except Exception:
            continue
        if qargs_list is None:
            continue
        for qargs in qargs_list:
            if qargs is None or len(qargs) != 2:
                continue
            edge = (min(qargs), max(qargs))
            if edge not in edge_err and edge not in coupling:
                coupling.append(edge)
            try:
                props = target[op_name].get(qargs)
            except (KeyError, TypeError):
                props = None
            error = getattr(props, "error", None)
            if error is not None:
                edge_err[edge] = min(edge_err.get(edge, float("inf")), float(error))
    return coupling, edge_err


def _cancel_self_inverse(dag: DAGCircuit) -> DAGCircuit:
    """Cancel adjacent self-inverse gate pairs in the DAG.

    Delegates to :class:`QBGateCancellation` so there is one implementation:
    a pair is removed only when the second gate directly follows the first on
    every qubit it touches.
    """
    from qb_compiler.qiskit_plugin.transformation_passes import QBGateCancellation

    return QBGateCancellation(max_iterations=3).run(dag)
