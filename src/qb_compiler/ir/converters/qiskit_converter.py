"""Convert between Qiskit ``QuantumCircuit`` and :class:`QBCircuit`.

Qiskit is an optional dependency.  All public functions raise
``ImportError`` with a helpful message if ``qiskit`` is not installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBBarrier, QBGate, QBMeasure
from qb_compiler.passes.transformation.native_basis import NATIVE_GATES, native_definition

if TYPE_CHECKING:
    from qiskit.circuit import QuantumCircuit


def _ensure_qiskit() -> None:
    try:
        import qiskit  # noqa: F401
    except ImportError:
        raise ImportError(
            "Qiskit is required for this converter. "
            "Install it with: pip install 'qb-compiler[qiskit]'"
        ) from None


def _standard_gates() -> dict[str, Any]:
    """Qiskit's standard gates by name, without the non-gate entries."""
    from qiskit.circuit.library import get_standard_gate_name_mapping

    skip = {"measure", "delay"}
    return {
        name: gate for name, gate in get_standard_gate_name_mapping().items() if name not in skip
    }


def _numeric_params(op: Any) -> tuple[float, ...]:
    """Parameters of *op* as floats, or ``ValueError`` if one is not a number."""
    try:
        return tuple(float(p) for p in op.params)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Unsupported operation {op.name!r}: it has an unbound or non-numeric parameter. "
            "Bind every parameter before converting."
        ) from exc


def _keeps_its_name(op: Any, standard: dict[str, Any]) -> bool:
    """True when *op* can be recorded by name alone.

    That holds for a standard gate, and for an operation with no definition
    to expand (an opaque gate, or a vendor-native one). A gate that carries
    its own definition under a standard name keeps the name only if the
    definition really is that gate; a program is free to define, say, its
    own ``rzz`` with a different angle convention.
    """
    known = standard.get(op.name)
    if known is not None and getattr(op, "base_class", type(op)) is known.base_class:
        return True
    if op.name in NATIVE_GATES:
        return True  # a vendor-native gate, written by to_qiskit with its definition
    definition = getattr(op, "definition", None)
    if definition is None:
        return True
    if known is None or op.num_qubits > 3 or op.num_clbits:
        return False
    try:
        from qiskit.quantum_info import Operator

        reference = known.base_class(*_numeric_params(op))
        return bool(Operator(definition).equiv(Operator(reference)))
    except Exception:
        return False


def _add_operation(
    circ: QBCircuit,
    op: Any,
    qubits: tuple[int, ...],
    clbits: tuple[int, ...],
    clbit_map: dict[Any, int],
    condition: tuple[int, float] | None,
    standard: dict[str, Any],
) -> None:
    """Append one Qiskit operation to *circ*, expanding it when it has no name here."""
    from qiskit.circuit import Barrier, ControlFlowOp, Measure

    if isinstance(op, Measure):
        if condition is not None:
            raise ValueError(
                "Unsupported classical condition: a conditional measurement cannot be represented"
            )
        circ.add_measurement(qubits[0], clbits[0])
        return
    if isinstance(op, Barrier):
        circ.add_barrier(qubits)
        return

    if op.name == "if_else":
        # Qiskit 2.x writes a conditional gate as an if block.
        if condition is not None:
            raise ValueError(
                "Unsupported classical condition: nested if blocks cannot be represented"
            )
        inner_condition = _single_bit_condition(op.condition, clbit_map)
        true_body, false_body = op.params[0], op.params[1]
        if false_body is not None:
            raise ValueError(
                "Unsupported classical condition: an if block with an else branch "
                "cannot be represented"
            )
        inner_qubits = {bit: qubits[i] for i, bit in enumerate(true_body.qubits)}
        for inner in true_body.data:
            inner_op = inner.operation
            if inner.clbits or isinstance(inner_op, (ControlFlowOp, Barrier)):
                raise ValueError(
                    f"Unsupported classical condition: {inner_op.name!r} inside an if "
                    "block cannot be represented; only plain gates can"
                )
            _add_operation(
                circ,
                inner_op,
                tuple(inner_qubits[q] for q in inner.qubits),
                (),
                clbit_map,
                inner_condition,
                standard,
            )
        return
    if isinstance(op, ControlFlowOp):
        raise ValueError(
            f"Unsupported operation {op.name!r}: only a plain if block is supported, not "
            "loops, switches or other control flow"
        )

    # Qiskit 1.x carries the condition on the operation itself.
    if getattr(op, "condition", None) is not None:
        if condition is not None:
            raise ValueError(
                "Unsupported classical condition: nested conditions cannot be represented"
            )
        condition = _single_bit_condition(op.condition, clbit_map)

    if _keeps_its_name(op, standard):
        circ.add_gate(
            QBGate(
                name=op.name.lower(),
                qubits=qubits,
                params=_numeric_params(op),
                condition=condition,
            )
        )
        return

    # No name for it here: expand its definition in place.
    definition = op.definition
    inner_qubits = {bit: qubits[i] for i, bit in enumerate(definition.qubits)}
    inner_clbits = {bit: clbits[i] for i, bit in enumerate(definition.clbits)}
    for inner in definition.data:
        _add_operation(
            circ,
            inner.operation,
            tuple(inner_qubits[q] for q in inner.qubits),
            tuple(inner_clbits[c] for c in inner.clbits),
            clbit_map,
            condition,
            standard,
        )


def from_qiskit(qc: QuantumCircuit) -> QBCircuit:
    """Convert a Qiskit :class:`QuantumCircuit` to a :class:`QBCircuit`.

    A standard gate is recorded by name. A gate with no name here, such as a
    ``UnitaryGate``, a multi-controlled X or a circuit wrapped with
    ``to_gate()``, is expanded into the gates of its definition, so the
    result is always the same operation. A global phase is not kept, which
    changes nothing a measurement can see.

    Parameters
    ----------
    qc : qiskit.circuit.QuantumCircuit
        Source circuit.

    Returns
    -------
    QBCircuit
        Equivalent vendor-neutral circuit.

    Raises
    ------
    ValueError
        For an unbound parameter, for control flow other than a plain if
        block, and for a condition that is not on a single classical bit.
    """
    _ensure_qiskit()

    n_qubits = qc.num_qubits
    n_clbits = qc.num_clbits
    circ = QBCircuit(n_qubits=n_qubits, n_clbits=n_clbits, name=qc.name or "")

    # Build qubit/clbit -> index maps
    qubit_map = {qubit: idx for idx, qubit in enumerate(qc.qubits)}
    clbit_map = {clbit: idx for idx, clbit in enumerate(qc.clbits)}
    standard = _standard_gates()

    for instruction in qc.data:
        _add_operation(
            circ,
            instruction.operation,
            tuple(qubit_map[q] for q in instruction.qubits),
            tuple(clbit_map[c] for c in instruction.clbits),
            clbit_map,
            None,
            standard,
        )

    return circ


def _single_bit_condition(condition: Any, clbit_map: dict[Any, int]) -> tuple[int, float]:
    """Reduce a Qiskit condition to ``(clbit index, value)`` or refuse it.

    The IR holds a condition on one classical bit. A register of one bit is
    that bit; a wider register compared to a value, or a classical
    expression, has no equivalent and raises ``ValueError``.
    """
    target, value = condition if isinstance(condition, tuple) else (None, None)
    if target is not None and target in clbit_map:
        return (clbit_map[target], float(value))
    try:
        bits = list(target) if target is not None else []
    except TypeError:  # a classical expression, not a register
        bits = []
    if len(bits) == 1 and bits[0] in clbit_map:
        return (clbit_map[bits[0]], float(value))
    raise ValueError(
        "Unsupported classical condition: only a condition on a single classical bit can be "
        "represented, not a multi-bit register or a classical expression"
    )


def compiler_circuit_to_ir(circuit: Any) -> QBCircuit:
    """Convert the public :class:`qb_compiler.QBCircuit` into the compiler IR.

    ``qb_compiler.QBCircuit`` (defined in ``qb_compiler.compiler``) is the circuit users build,
    and it is a different, simpler class from the IR of the same name used here: a flat list of
    ``GateOp`` with measurement carried as a gate called ``"measure"`` rather than a distinct
    operation type. Converting into the IR lets both types share one Qiskit conversion instead
    of maintaining two gate tables that can drift apart.

    A measurement writes to its ``GateOp.clbit`` when one is set, and otherwise to the next
    classical bit in the order encountered, which matches what ``QBCircuit.measure_all()``
    produces.
    """
    from qb_compiler.compiler import _classical_width, _measurement_clbits

    ir = QBCircuit(circuit.n_qubits, n_clbits=_classical_width(circuit), name="")

    clbits = iter(_measurement_clbits(circuit))
    for op in circuit.ops:
        if op.name == "measure":
            ir.add_measurement(op.qubits[0], next(clbits))
        elif op.name == "barrier":
            ir.add_barrier(op.qubits or None)
        else:
            ir.add_gate(
                QBGate(
                    name=op.name.lower(),
                    qubits=tuple(op.qubits),
                    params=tuple(op.params),
                    condition=op.condition,
                )
            )
    return ir


def ir_to_compiler_circuit(circuit: QBCircuit) -> Any:
    """Convert the compiler IR into the public :class:`qb_compiler.QBCircuit`.

    The inverse of :func:`compiler_circuit_to_ir`. Measurements collapse back onto a gate named
    ``"measure"``. The classical bit is written onto it only when the mapping is not simply
    "n-th measurement writes bit n", and the register width is kept in ``metadata["n_clbits"]``
    when it is wider than the measurements alone imply.
    """
    from qb_compiler.compiler import GateOp
    from qb_compiler.compiler import QBCircuit as CompilerCircuit

    measured = [op.clbit for op in circuit.iter_ops() if isinstance(op, QBMeasure)]
    explicit = measured != list(range(len(measured)))

    out = CompilerCircuit(circuit.n_qubits)
    for op in circuit.iter_ops():
        if isinstance(op, QBMeasure):
            out.ops.append(
                GateOp(name="measure", qubits=(op.qubit,), clbit=op.clbit if explicit else None)
            )
        elif isinstance(op, QBBarrier):
            out.ops.append(GateOp(name="barrier", qubits=tuple(op.qubits)))
        elif isinstance(op, QBGate):
            out.ops.append(
                GateOp(
                    name=op.name,
                    qubits=tuple(op.qubits),
                    params=tuple(op.params),
                    condition=op.condition,
                )
            )
    if circuit.n_clbits > len(measured):
        out.metadata["n_clbits"] = circuit.n_clbits
    return out


def any_to_compiler_circuit(circuit: Any) -> Any:
    """Convert any circuit this package understands into ``qb_compiler.QBCircuit``.

    Accepts the public ``qb_compiler.QBCircuit`` (returned unchanged), a Qiskit
    ``QuantumCircuit``, or the IR ``QBCircuit``. The counterpart to :func:`any_to_qiskit`, so
    the public entry points accept the same set of inputs in both directions.
    """
    from qb_compiler.compiler import QBCircuit as CompilerCircuit

    if isinstance(circuit, CompilerCircuit):
        return circuit
    if isinstance(circuit, QBCircuit):
        return ir_to_compiler_circuit(circuit)

    _ensure_qiskit()
    from qiskit.circuit import QuantumCircuit as _QuantumCircuit

    if isinstance(circuit, _QuantumCircuit):
        return ir_to_compiler_circuit(from_qiskit(circuit))

    raise TypeError(
        f"Cannot convert {type(circuit).__name__} to a qb_compiler.QBCircuit. Expected a Qiskit "
        f"QuantumCircuit, a qb_compiler.QBCircuit, or a qb_compiler.ir QBCircuit."
    )


def any_to_qiskit(circuit: Any) -> QuantumCircuit:
    """Convert any circuit this package understands into a Qiskit ``QuantumCircuit``.

    Accepts a Qiskit circuit (returned unchanged), the public ``qb_compiler.QBCircuit``, or the
    IR ``QBCircuit``. Public entry points use this so a caller does not have to know which of
    the circuit types a given function was originally written against.
    """
    _ensure_qiskit()
    from qiskit.circuit import QuantumCircuit as _QuantumCircuit

    if isinstance(circuit, _QuantumCircuit):
        return circuit
    if isinstance(circuit, QBCircuit):
        return to_qiskit(circuit)

    from qb_compiler.compiler import QBCircuit as CompilerCircuit

    if isinstance(circuit, CompilerCircuit):
        return to_qiskit(compiler_circuit_to_ir(circuit))

    raise TypeError(
        f"Cannot convert {type(circuit).__name__} to a Qiskit circuit. Expected a Qiskit "
        f"QuantumCircuit, a qb_compiler.QBCircuit, or a qb_compiler.ir QBCircuit."
    )


def to_qiskit(circuit: QBCircuit, *, register_conditions: bool = False) -> QuantumCircuit:
    """Convert a :class:`QBCircuit` to a Qiskit :class:`QuantumCircuit`.

    Parameters
    ----------
    circuit : QBCircuit
        Source circuit.
    register_conditions : bool
        When the circuit has a conditional gate, give every classical bit a
        one-bit register of its own (``c0``, ``c1``, ...) and write each
        condition against its register. OpenQASM 2 can only compare a whole
        register, so this is the form its writer needs. The default keeps
        one register and writes a condition against the single bit.

    Returns
    -------
    qiskit.circuit.QuantumCircuit
        Equivalent Qiskit circuit. A vendor-native gate (``gpi``, ``gpi2``,
        ``ms``, ``prx``, ``u1q``, ``zz``) is written under its own name with
        a definition in standard gates. Any other name Qiskit has no
        standard gate for is written as an opaque gate of that name.
    """
    _ensure_qiskit()
    from qiskit.circuit import Gate as QiskitGate
    from qiskit.circuit import QuantumCircuit

    per_bit_registers = register_conditions and any(
        isinstance(op, QBGate) and op.condition is not None for op in circuit.iter_ops()
    )
    if per_bit_registers:
        from qiskit.circuit import ClassicalRegister, QuantumRegister

        qc = QuantumCircuit(
            QuantumRegister(circuit.n_qubits, "q"),
            *(ClassicalRegister(1, f"c{i}") for i in range(circuit.n_clbits)),
            name=circuit.name,
        )
    else:
        qc = QuantumCircuit(circuit.n_qubits, circuit.n_clbits, name=circuit.name)
    gate_map = {name: gate.base_class for name, gate in _standard_gates().items()}
    gate_map["cnot"] = gate_map["cx"]

    for op in circuit.iter_ops():
        if isinstance(op, QBMeasure):
            qc.measure(op.qubit, op.clbit)
        elif isinstance(op, QBBarrier):
            qc.barrier(*op.qubits)
        elif isinstance(op, QBGate):
            gate_cls = gate_map.get(op.name)
            if gate_cls is not None:
                gate_inst = gate_cls(*op.params)
            else:
                # No standard gate of this name: a gate that keeps it. A
                # vendor-native gate carries its definition, so the circuit
                # can be simulated and scored; anything else is opaque.
                gate_inst = QiskitGate(op.name, len(op.qubits), list(op.params))
                definition = native_definition(op.name, op.params)
                if definition is not None and definition.num_qubits == len(op.qubits):
                    gate_inst.definition = definition

            if op.condition is None:
                qc.append(gate_inst, list(op.qubits))
            else:
                clbit, value = op.condition
                if value not in (0, 1):
                    raise ValueError(
                        f"Condition value {value!r} on classical bit {clbit} is not 0 or 1"
                    )
                target: Any = qc.cregs[clbit] if per_bit_registers else qc.clbits[clbit]
                if per_bit_registers and hasattr(gate_inst, "c_if"):
                    # Qiskit 1.x: its OpenQASM 2 writer only knows the older
                    # condition form, which Qiskit 2 removed.
                    import warnings

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", DeprecationWarning)
                        conditioned = gate_inst.to_mutable().c_if(target, int(value))
                    qc.append(conditioned, list(op.qubits))
                else:
                    with qc.if_test((target, int(value))):
                        qc.append(gate_inst, list(op.qubits))

    return qc
