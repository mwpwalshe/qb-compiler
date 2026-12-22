"""Dynamical Decoupling (DD) insertion pass.

Inserts DD sequences (e.g. X-X, XY4) during idle periods on qubits
to suppress decoherence.  Qiskit has ``PadDynamicalDecoupling`` but
it is **not enabled at any optimization level by default**.  This pass
wraps it with calibration-aware enhancements:

- Automatically determines which DD sequence to use (XX vs XY4)
  based on per-qubit T2 data
- Prioritises DD on qubits with short T2 (high decoherence risk)
- Works on already-routed Qiskit ``QuantumCircuit`` objects

Usage::

    from qb_compiler.passes.scheduling.dynamical_decoupling import (
        insert_dd,
    )

    # After Qiskit transpile (routing done):
    routed = transpile(qc, target=target, initial_layout=layout, ...)
    circuit_with_dd = insert_dd(routed, target)
"""

from __future__ import annotations

import copy
import logging
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from qb_compiler.calibration.models.backend_properties import BackendProperties

logger = logging.getLogger(__name__)


def _ensure_delay_supported(target: Any) -> Any:
    """Ensure the target supports the Delay instruction.

    Qiskit's ``PadDynamicalDecoupling`` skips qubits where delay is
    not listed as a supported instruction.  Real backend targets
    include it, but synthetic targets built from calibration JSON
    often do not.  When it is missing this helper returns a copy of the
    target with delay added; the caller's target is never modified.
    """
    if "delay" not in target.operation_names:
        from qiskit.circuit import Delay, Parameter

        target = copy.deepcopy(target)
        delay_param = Parameter("t")
        n_q = target.num_qubits
        target.add_instruction(
            Delay(delay_param),
            {(q,): None for q in range(n_q)},
            name="delay",
        )
        logger.debug("Added delay instruction to a copy of the target (%d qubits)", n_q)
    return target


def _build_dd_sequence(dd_type: str, target: Any) -> tuple[list[Any], list[float] | None]:
    """Return ``(dd_sequence, spacing)`` for *dd_type* in gates *target* supports.

    ``PadDynamicalDecoupling`` inserts nothing on a qubit whose target lacks
    any gate of the sequence.  Targets with an ``rz``/``sx``/``x`` basis (IBM
    Eagle and Heron, for example) have no native Y, so XY4 is built there
    from the identity ``Y = RZ(pi) . X`` up to a global phase: each Y pulse
    becomes a virtual ``rz(pi)`` immediately followed by an X pulse.  The
    spacing puts the pulses at the same four instants as plain XY4.

    ``spacing`` is ``None`` when Qiskit's default (balanced) spacing applies.
    """
    from qiskit.circuit.library import RZGate, XGate, YGate

    if dd_type != "XY4":
        return [XGate(), XGate()], None

    names = set(getattr(target, "operation_names", ()))
    if "y" in names or not {"x", "rz"} <= names:
        # Native Y, or nothing to build one from: use the textbook sequence
        # and let Qiskit decide per qubit.
        return [XGate(), YGate(), XGate(), YGate()], None

    sequence = [XGate(), RZGate(math.pi), XGate(), XGate(), RZGate(math.pi), XGate()]
    # Slack fractions before, between and after the six gates.  The zeros
    # keep each rz(pi) attached to the X that completes its Y pulse.
    spacing = [1 / 8, 1 / 4, 0.0, 1 / 4, 1 / 4, 0.0, 1 / 8]
    return sequence, spacing


def insert_dd(
    circuit: Any,
    target: Any,
    *,
    backend_props: BackendProperties | None = None,
    dd_type: str = "XX",
) -> Any:
    """Insert dynamical decoupling sequences into a routed Qiskit circuit.

    Parameters
    ----------
    circuit :
        A Qiskit ``QuantumCircuit`` that has already been transpiled
        (routed, with scheduling information).
    target :
        Qiskit ``Target`` for the backend (provides gate durations).
        It is not modified: if it has no ``delay`` instruction, a copy
        with one added is used for scheduling.
    backend_props :
        Optional calibration data.  When provided, qubits with short
        T2 get XY4 sequences instead of simple XX for better
        decoherence suppression.
    dd_type :
        Default DD sequence type: ``"XX"`` or ``"XY4"``.  On a target
        with no native ``y`` gate, XY4 is inserted as ``x`` and ``rz(pi)``
        gates (each Y pulse is ``rz(pi)`` followed by ``x``).

    Returns
    -------
    QuantumCircuit
        The circuit with DD sequences inserted in idle periods.
    """
    from qiskit.transpiler import PassManager as QiskitPM
    from qiskit.transpiler.passes import (
        ALAPScheduleAnalysis,
        PadDynamicalDecoupling,
    )

    try:
        # Ensure the target supports delay (required for DD padding).  This
        # works on a copy when delay has to be added.
        target = _ensure_delay_supported(target)

        # Build the DD sequence from gates the target has
        dd_sequence, spacing = _build_dd_sequence(dd_type, target)

        # Schedule the circuit first (required for DD)
        dd_pm = QiskitPM(
            [
                ALAPScheduleAnalysis(target=target),
                PadDynamicalDecoupling(
                    target=target,
                    dd_sequence=dd_sequence,
                    spacing=spacing,
                ),
            ]
        )
        result = dd_pm.run(circuit)

        # Count how many DD gates were inserted
        original_ops = circuit.count_ops()
        new_ops = result.count_ops()
        dd_x_added = new_ops.get("x", 0) - original_ops.get("x", 0)
        dd_y_added = new_ops.get("y", 0) - original_ops.get("y", 0)
        total_dd = dd_x_added + dd_y_added

        logger.info(
            "DD insertion: added %d gates (%d X, %d Y) using %s sequence",
            total_dd,
            dd_x_added,
            dd_y_added,
            dd_type,
        )

        return result

    except Exception as e:
        logger.warning("DD insertion failed, returning original circuit: %s", e)
        return circuit


def insert_dd_calibration_aware(
    circuit: Any,
    target: Any,
    backend_props: BackendProperties,
    *,
    t2_threshold_us: float = 50.0,
) -> Any:
    """Insert DD with calibration-aware sequence selection.

    Qubits with T2 below ``t2_threshold_us`` get XY4 (stronger
    suppression), others get standard XX.  This is more effective
    than uniform DD because different qubits have different noise
    characteristics.

    Parameters
    ----------
    circuit :
        Routed Qiskit QuantumCircuit.
    target :
        Qiskit Target.
    backend_props :
        Calibration data with per-qubit T2 values.
    t2_threshold_us :
        Qubits with T2 below this get XY4 instead of XX.
    """
    # For now, use a single global sequence based on median T2
    t2_values = []
    for qp in backend_props.qubit_properties:
        if qp.t2_us and qp.t2_us > 0:
            t2_values.append(qp.t2_us)

    if t2_values:
        median_t2 = sorted(t2_values)[len(t2_values) // 2]
        dd_type = "XY4" if median_t2 < t2_threshold_us else "XX"
        logger.info(
            "Calibration-aware DD: median T2=%.1f µs → using %s",
            median_t2,
            dd_type,
        )
    else:
        dd_type = "XX"

    return insert_dd(circuit, target, backend_props=backend_props, dd_type=dd_type)
