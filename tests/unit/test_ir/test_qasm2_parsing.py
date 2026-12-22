"""OpenQASM 2 must be read as the language defines it, not line by line.

Before 0.14.1 ``from_qasm`` matched one physical line at a time with no error
branch, so anything it did not recognise disappeared: the statement after a
one-line gate definition, register-wide statements, a second statement on a
line, nested parentheses. Each test here failed on 0.14.0. The oracle is
Qiskit's own loader.
"""

from __future__ import annotations

import math

import pytest
from qiskit import QuantumCircuit, qasm2
from qiskit.circuit import Reset
from qiskit.quantum_info import Operator

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.converters import from_qasm, to_qasm
from qb_compiler.ir.converters.qiskit_converter import from_qiskit, to_qiskit
from qb_compiler.ir.operations import QBGate

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


def _unitary_part(qc: QuantumCircuit) -> QuantumCircuit:
    out = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:
        if inst.operation.name not in ("measure", "barrier"):
            out.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    return out


def _same_as_qiskit(program: str) -> bool:
    ours = _unitary_part(to_qiskit(from_qasm(program)))
    theirs = _unitary_part(QuantumCircuit.from_qasm_str(program))
    return bool(Operator(ours).equiv(Operator(theirs)))


@pytest.mark.parametrize(
    "body",
    [
        # a one-line gate definition used to swallow the statement after it
        "gate foo a { h a; }\nqreg q[2];\nx q[0];\nx q[1];\nfoo q[0];",
        # register-wide statements
        "qreg q[2];\nh q;",
        "qreg q[2];\nqreg r[2];\ncx q,r;",
        "qreg q[1];\nqreg r[2];\ncx q[0],r;",
        # layout is not syntax
        "qreg q[2];\nh q[0]; cx q[0],q[1];",
        "qreg q[2];\nh q[0];\ncx q[0],\n  q[1];",
        "qreg q[1]; qreg r[1];\nh r[0];",
        "qreg q[1];\nrx(0.3)q[0];",
        # parameter expressions
        "qreg q[1];\nrx(2*(pi/8)) q[0];",
        "qreg q[1];\nrx((pi/4)+0.1) q[0];",
        "qreg q[1];\nrx(sin(pi/2)) q[0];",
        "qreg q[1];\nrx(-(pi/4)) q[0];",
        "qreg q[1];\nrx(2^2) q[0];",
        "qreg q[1];\nrx(pi^2) q[0];",
    ],
)
def test_from_qasm_agrees_with_qiskit(body: str) -> None:
    assert _same_as_qiskit(HEADER + body)


@pytest.mark.parametrize("gate", ["ecr", "ryy", "iswap", "ccz", "dcx", "rzx"])
def test_from_qasm_reads_what_qiskit_writes(gate: str) -> None:
    """Qiskit writes these with a one-line gate definition."""
    qc = QuantumCircuit(3)
    qc.h(0)
    args = {"ryy": (0.3, 0, 1), "rzx": (0.3, 0, 1), "ccz": (0, 1, 2)}.get(gate, (0, 1))
    getattr(qc, gate)(*args)
    qc.x(1)

    back = to_qiskit(from_qasm(qasm2.dumps(qc)))

    assert Operator(back).equiv(Operator(qc))


def test_from_qasm_keeps_register_wide_measurement_and_reset() -> None:
    circ = from_qasm(HEADER + "qreg q[2];\ncreg c[2];\nh q;\nreset q;\nmeasure q -> c;")

    assert [(m.qubit, m.clbit) for m in circ.measurements] == [(0, 0), (1, 1)]
    assert [g.name for g in circ.gates] == ["h", "h", "reset", "reset"]


def test_from_qasm_refuses_what_it_cannot_parse() -> None:
    with pytest.raises(ValueError):
        from_qasm(HEADER + "qreg q[1];\nnot_a_gate q[0];")
    with pytest.raises(ValueError):
        from_qasm(HEADER + "qreg q[1];\nrx(nonsense) q[0];")


def test_a_program_without_the_include_is_still_read_with_a_warning() -> None:
    """0.14.0 read this; it keeps working while the warning runs its course."""
    with pytest.warns(DeprecationWarning, match="qelib1.inc"):
        circ = from_qasm("OPENQASM 2.0;\nqreg q[2];\nh q[0];\ncx q[0],q[1];")

    assert [(g.name, g.qubits) for g in circ.gates] == [("h", (0,)), ("cx", (0, 1))]


def test_a_gate_definition_that_shadows_a_standard_name_is_honoured() -> None:
    """A program may define rzz with another angle convention; that is its rzz."""
    program = (
        HEADER
        + "gate rzz(t) a,b { cx a,b; rz(2*t) b; cx a,b; }\n"
        + "qreg q[2];\nrzz(0.3) q[0],q[1];"
    )

    assert _same_as_qiskit(program)


# ── to_qasm ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["ecr", "ryy", "iswap"])
def test_to_qasm_output_loads_in_qiskit(name: str) -> None:
    circ = QBCircuit(n_qubits=2)
    circ.add_gate(QBGate("h", (0,)))
    circ.add_gate(QBGate(name, (0, 1), (0.3,) if name == "ryy" else ()))

    loaded = QuantumCircuit.from_qasm_str(to_qasm(circ))

    assert Operator(loaded).equiv(Operator(to_qiskit(circ)))


def test_to_qasm_never_writes_an_empty_barrier() -> None:
    circ = from_qasm(HEADER + "qreg q[2];\nh q[0];\nbarrier q;\nx q[1];")

    text = to_qasm(circ)

    assert "barrier ;" not in text
    QuantumCircuit.from_qasm_str(text)


def test_a_condition_on_a_one_bit_register_is_read() -> None:
    circ = from_qasm(HEADER + "qreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\nif(c==1) x q[0];")

    assert [(g.name, g.condition) for g in circ.gates] == [("x", (0, 1.0))]


def test_a_condition_survives_a_qasm_round_trip() -> None:
    """Two bits, condition on the second: the bit must not move."""
    circ = QBCircuit(n_qubits=2, n_clbits=2)
    circ.add_gate(QBGate("x", (0,)))
    circ.add_measurement(0, 1)
    circ.add_gate(QBGate("x", (1,), condition=(1, 1.0)))
    circ.add_measurement(1, 0)

    back = from_qasm(to_qasm(circ))

    assert [(g.name, g.qubits, g.condition) for g in back.gates] == [
        ("x", (0,), None),
        ("x", (1,), (1, 1.0)),
    ]
    assert [(m.qubit, m.clbit) for m in back.measurements] == [(0, 1), (1, 0)]


def test_a_condition_on_a_wider_register_is_refused() -> None:
    with pytest.raises(ValueError, match="condition"):
        from_qasm(HEADER + "qreg q[1];\ncreg c[2];\nif(c==1) x q[0];")


# ── Qiskit conversion of non-standard gates ─────────────────────────────


@pytest.mark.parametrize("name", ["iswap", "cs", "csx", "ccz", "dcx", "cp"])
def test_standard_gates_survive_a_qiskit_round_trip(name: str) -> None:
    qc = QuantumCircuit(3)
    args = {"ccz": (0, 1, 2), "cp": (0.4, 0, 1)}.get(name, (0, 1))
    getattr(qc, name)(*args)

    back = to_qiskit(from_qiskit(qc))

    assert Operator(back).equiv(Operator(qc))


def test_from_qiskit_expands_gates_it_has_no_name_for() -> None:
    from qiskit.circuit.library import PauliGate, UnitaryGate

    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(Operator.from_label("H").data), [0])
    qc.append(PauliGate("XY"), [0, 1])
    qc.mcx([0, 1], 2)
    inner = QuantumCircuit(2, name="foo")
    inner.h(0)
    inner.cx(0, 1)
    qc.append(inner.to_gate(), [1, 2])

    back = to_qiskit(from_qiskit(qc))

    assert Operator(back).equiv(Operator(qc))


def test_from_qiskit_keeps_reset_as_reset() -> None:
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.reset(0)

    back = to_qiskit(from_qiskit(qc))

    assert [inst.operation.name for inst in back.data] == ["x", "reset"]
    assert isinstance(back.data[1].operation, Reset)


def test_from_qiskit_refuses_an_unbound_parameter() -> None:
    from qiskit.circuit import Parameter

    qc = QuantumCircuit(1)
    qc.rx(Parameter("theta"), 0)

    with pytest.raises(ValueError, match="parameter"):
        from_qiskit(qc)


def test_parametric_angle_is_exact() -> None:
    circ = from_qasm(HEADER + "qreg q[1];\nrz(pi/2) q[0];")

    assert circ.gates[0].params[0] == pytest.approx(math.pi / 2)
