"""Convert between OpenQASM 2.0 strings and :class:`QBCircuit`.

Reading and writing both go through Qiskit's OpenQASM 2 implementation, so a
program means here what it means there. Anything that cannot be read, or
cannot be written, raises ``ValueError``; nothing is skipped.
"""

from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qb_compiler.ir.circuit import QBCircuit


_HEADER_RE = re.compile(r"OPENQASM\s+[\d.]+\s*;")
_INCLUDE = 'include "qelib1.inc";'


def _with_standard_include(qasm_str: str) -> str:
    """*qasm_str* with the standard include added after its header."""
    header = _HEADER_RE.search(qasm_str)
    if header is None:
        return f"{_INCLUDE}\n{qasm_str}"
    return f"{qasm_str[: header.end()]}\n{_INCLUDE}\n{qasm_str[header.end() :]}"


def from_qasm(qasm_str: str) -> QBCircuit:
    """Parse an OpenQASM 2.0 program into a :class:`QBCircuit`.

    Registers are flattened in declaration order: with ``qreg a[2]; qreg b[3];``
    the qubit ``b[0]`` is index 2. A gate the program defines itself is
    expanded into the gates of its definition, unless it is a standard gate
    under its usual name and meaning.

    A program that uses the standard gates without ``include "qelib1.inc";``
    is not valid OpenQASM 2. Earlier versions read it anyway, so it is still
    read, with a ``DeprecationWarning``; add the include line.

    Raises
    ------
    ValueError
        If the program declares no qubits, does not parse, or uses something
        the circuit type cannot hold (see :func:`from_qiskit`).
    """
    from qiskit import QuantumCircuit
    from qiskit.qasm2 import QASM2ParseError

    from qb_compiler.ir.converters.qiskit_converter import from_qiskit

    try:
        qc = QuantumCircuit.from_qasm_str(qasm_str)
    except QASM2ParseError as exc:
        if "qelib1.inc" in qasm_str or "before definition" not in str(exc):
            raise ValueError(f"Invalid OpenQASM 2 program: {exc}") from exc
        try:
            qc = QuantumCircuit.from_qasm_str(_with_standard_include(qasm_str))
        except QASM2ParseError:
            raise ValueError(f"Invalid OpenQASM 2 program: {exc}") from exc
        warnings.warn(
            'OpenQASM 2 program uses standard gates without include "qelib1.inc"; it was '
            "read as if the include were there. Add the include line: a later release "
            "will refuse the program.",
            DeprecationWarning,
            stacklevel=2,
        )

    if qc.num_qubits == 0:
        raise ValueError("No qreg declaration found in QASM string")

    circ = from_qiskit(qc)
    circ.name = ""
    return circ


def to_qasm(circuit: QBCircuit) -> str:
    """Emit an OpenQASM 2.0 string from a :class:`QBCircuit`.

    A single ``qreg q[N]`` and ``creg c[M]`` are used. A gate outside
    ``qelib1.inc`` is written with its definition, or as ``opaque`` when it
    has none, so the output always loads.

    OpenQASM 2 can only condition a gate on a whole register. A circuit with
    a conditional gate is therefore written with one single-bit register per
    classical bit, ``creg c0[1]; creg c1[1]; ...``, in the same bit order.

    Raises
    ------
    ValueError
        If the circuit holds something OpenQASM 2 cannot express.
    """
    from qiskit import qasm2
    from qiskit.qasm2 import QASM2ExportError

    from qb_compiler.ir.converters.qiskit_converter import to_qiskit

    qc = to_qiskit(circuit, register_conditions=True)
    try:
        return str(qasm2.dumps(qc)) + "\n"
    except QASM2ExportError as exc:
        raise ValueError(f"Cannot write circuit to OpenQASM 2: {exc}") from exc
