"""Convert between PennyLane tapes and :class:`QBCircuit`.

PennyLane is an optional dependency.  All public functions raise
``ImportError`` with a helpful message if ``pennylane`` is not installed.

A direct mapping is implemented for the common gate set: ``Hadamard``,
``PauliX``, ``PauliY``, ``PauliZ``, ``S``, ``T``, ``RX``, ``RY``, ``RZ``,
``CNOT``, ``CZ`` and ``SWAP``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBGate

if TYPE_CHECKING:
    import pennylane as qml


def _ensure_pennylane() -> None:
    try:
        import pennylane  # noqa: F401
    except ImportError:
        raise ImportError(
            "PennyLane is required for this converter. "
            "Install it with: pip install 'qb-compiler[pennylane]'"
        ) from None


# PennyLane operation name -> (QBGate name, is_parametric)
_PL_NAME_MAP: dict[str, str] = {
    "Hadamard": "h",
    "H": "h",
    "PauliX": "x",
    "X": "x",
    "PauliY": "y",
    "Y": "y",
    "PauliZ": "z",
    "Z": "z",
    "S": "s",
    "T": "t",
    "RX": "rx",
    "RY": "ry",
    "RZ": "rz",
    "CNOT": "cx",
    "CX": "cx",
    "CZ": "cz",
    "SWAP": "swap",
}

# Reverse map for emission: QBGate name -> PennyLane class name.
_QB_TO_PL: dict[str, str] = {
    "h": "Hadamard",
    "x": "PauliX",
    "y": "PauliY",
    "z": "PauliZ",
    "s": "S",
    "t": "T",
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "cx": "CNOT",
    "cnot": "CNOT",
    "cz": "CZ",
    "swap": "SWAP",
}


# Measurement processes that read the computational basis.
_BASIS_MEASUREMENTS = frozenset({"SampleMP", "CountsMP", "ProbabilityMP"})
# Measurement processes of an observable; only a single Pauli Z is a basis readout.
_OBSERVABLE_MEASUREMENTS = frozenset({"ExpectationMP", "VarianceMP"})
_Z_OBSERVABLES = frozenset({"PauliZ", "Z"})


def _resolve_tape(tape_or_qnode: Any) -> Any:
    """Return an object exposing ``.operations`` (and maybe ``.measurements``).

    Accepts a :class:`~pennylane.tape.QuantumTape`, a QNode that takes no
    arguments, or a plain list of operations.
    """
    import pennylane as qml

    if isinstance(tape_or_qnode, (list, tuple)):
        return tape_or_qnode
    if isinstance(tape_or_qnode, qml.QNode):
        try:
            return qml.workflow.construct_tape(tape_or_qnode)()
        except Exception as exc:
            raise TypeError(
                "from_pennylane could not build a tape from this QNode without arguments "
                f"({type(exc).__name__}: {exc}). Build it yourself with "
                "qml.workflow.construct_tape(qnode)(*args) and pass the tape."
            ) from exc
    for attr in ("tape", "qtape"):
        candidate = getattr(tape_or_qnode, attr, None)
        if candidate is not None and hasattr(candidate, "operations"):
            return candidate
    if hasattr(tape_or_qnode, "operations"):
        return tape_or_qnode
    raise TypeError(
        "from_pennylane expects a QuantumTape, a QNode, or a list of operations; "
        f"got {type(tape_or_qnode).__name__}"
    )


def _check_measurement(meas: Any) -> None:
    """Raise ``ValueError`` unless *meas* is a computational-basis readout."""
    kind = type(meas).__name__
    obs = getattr(meas, "obs", None)
    if getattr(meas, "mv", None) is not None:
        raise ValueError(
            f"Unsupported PennyLane measurement {kind}: a mid-circuit measurement value "
            "cannot be represented"
        )
    if kind in _BASIS_MEASUREMENTS and obs is None:
        return
    if kind in _BASIS_MEASUREMENTS | _OBSERVABLE_MEASUREMENTS and obs is not None:
        if getattr(obs, "name", None) in _Z_OBSERVABLES and len(obs.wires) == 1:
            return
        raise ValueError(
            f"Unsupported PennyLane measurement {kind}: observable {obs} is not a single "
            "Pauli Z. Only a computational-basis readout can be represented; add the basis "
            "change gates to the circuit and measure Z."
        )
    raise ValueError(
        f"Unsupported PennyLane measurement {kind}: only sample, counts and probs, and the "
        "expectation or variance of a single Pauli Z, can be represented"
    )


def from_pennylane(tape_or_qnode: Any, *, wire_order: Any = None) -> QBCircuit:
    """Convert a PennyLane tape (or list of operations) to a :class:`QBCircuit`.

    By default only the wires the operations and measurements name are
    kept, numbered from zero in sorted order. A wire nothing acts on is
    therefore dropped and the ones after it move down. Pass *wire_order* to
    fix the numbering instead, for example ``range(4)`` to read back a
    four-qubit circuit written by :func:`to_pennylane`.

    Measurement processes consume one classical bit per measured wire. A
    ``sample``, ``counts`` or ``probs`` with no wires reads every wire.

    Only a computational-basis readout can be represented. Any other
    measurement, such as ``expval(PauliX(0))`` or ``state()``, raises
    ``ValueError``.

    Parameters
    ----------
    tape_or_qnode : pennylane.tape.QuantumTape | QNode | list
        Source operations. A QNode must take no arguments; otherwise build
        the tape with ``qml.workflow.construct_tape`` and pass that.
    wire_order : sequence, optional
        The wire labels in index order. It may name wires nothing acts on;
        it must name every wire something does.

    Returns
    -------
    QBCircuit
        Equivalent vendor-neutral circuit.
    """
    _ensure_pennylane()
    import pennylane as qml

    source = _resolve_tape(tape_or_qnode)
    if isinstance(source, (list, tuple)):
        process = qml.measurements.MeasurementProcess
        operations = [item for item in source if not isinstance(item, process)]
        measurements: list[Any] = [item for item in source if isinstance(item, process)]
    else:
        operations = list(source.operations)
        measurements = list(getattr(source, "measurements", []))

    for meas in measurements:
        _check_measurement(meas)

    # Collect wires across ops and measurements, build a stable index map.
    wires: list[Any] = []
    seen: set[Any] = set()
    for op in operations:
        for w in op.wires:
            if w not in seen:
                seen.add(w)
                wires.append(w)
    for meas in measurements:
        for w in meas.wires:
            if w not in seen:
                seen.add(w)
                wires.append(w)

    if not wires:
        raise ValueError("PennyLane tape has no wires")

    if wire_order is not None:
        ordered = list(wire_order)
        if len(set(ordered)) != len(ordered):
            raise ValueError("wire_order names a wire more than once")
        missing = [w for w in wires if w not in set(ordered)]
        if missing:
            raise ValueError(f"wire_order does not name wires the circuit acts on: {missing}")
    else:
        try:
            ordered = sorted(wires)
        except TypeError:
            ordered = wires  # heterogeneous labels: preserve discovery order
    wire_map = {w: idx for idx, w in enumerate(ordered)}

    # A measurement naming no wires reads all of them.
    measured = [list(meas.wires) or list(ordered) for meas in measurements]

    n_clbits = sum(len(ws) for ws in measured)
    circ = QBCircuit(n_qubits=len(ordered), n_clbits=n_clbits)

    for op in operations:
        name = _PL_NAME_MAP.get(op.name)
        if name is None:
            raise ValueError(f"Unsupported PennyLane operation for conversion: {op.name!r}")
        qubit_indices = tuple(wire_map[w] for w in op.wires)
        params = tuple(float(p) for p in op.parameters) if op.parameters else ()
        circ.add_gate(QBGate(name=name, qubits=qubit_indices, params=params))

    clbit_idx = 0
    for ws in measured:
        for w in ws:
            circ.add_measurement(wire_map[w], clbit_idx)
            clbit_idx += 1

    return circ


def to_pennylane(circuit: QBCircuit) -> qml.tape.QuantumTape:
    """Convert a :class:`QBCircuit` to a PennyLane :class:`~pennylane.tape.QuantumTape`.

    Qubit indices become integer wire labels.  Only the supported common gate
    set is emitted; other gate names raise ``ValueError``.  Measurements become
    ``qml.sample`` processes on the measured wire, in classical-bit order.

    A tape holds its measurements at the end, so a measurement followed by
    another operation on the same qubit raises ``ValueError``, and so does a
    gate under a classical condition.

    Parameters
    ----------
    circuit : QBCircuit
        Source circuit.

    Returns
    -------
    pennylane.tape.QuantumTape
        Equivalent PennyLane tape.
    """
    _ensure_pennylane()
    import pennylane as qml

    from qb_compiler.ir.operations import QBBarrier, QBMeasure

    ops: list[Any] = []
    samples: list[tuple[int, int]] = []  # (clbit, qubit)
    measured_qubits: set[int] = set()

    for op in circuit.iter_ops():
        if isinstance(op, QBMeasure):
            samples.append((op.clbit, op.qubit))
            measured_qubits.add(op.qubit)
            continue
        if isinstance(op, QBBarrier):
            # PennyLane has no scheduling barrier in a plain tape; skip.
            continue
        if not isinstance(op, QBGate):
            continue  # pragma: no cover

        if op.condition is not None:
            raise ValueError(
                f"Unsupported for PennyLane conversion: gate {op.name!r} carries a classical "
                "condition, which this converter does not emit"
            )
        if measured_qubits.intersection(op.qubits):
            raise ValueError(
                f"Unsupported for PennyLane conversion: gate {op.name!r} follows a measurement "
                "on the same qubit, and a mid-circuit measurement cannot be represented"
            )

        pl_name = _QB_TO_PL.get(op.name)
        if pl_name is None:
            raise ValueError(f"Unsupported gate for PennyLane conversion: {op.name!r}")
        gate_cls = getattr(qml, pl_name)
        wires = list(op.qubits)
        if op.params:
            ops.append(gate_cls(*op.params, wires=wires))
        else:
            ops.append(gate_cls(wires=wires))

    meas = [qml.sample(wires=[qubit]) for _, qubit in sorted(samples)]
    return qml.tape.QuantumTape(ops=ops, measurements=meas)
