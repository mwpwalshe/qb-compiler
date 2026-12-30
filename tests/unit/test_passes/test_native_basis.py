"""Compiling for a backend must end in that backend's native gates.

Before 0.14.1 the compile path translated five gates (h, cx, cz, x, sx) and
left everything else as it was, and for IonQ and Quantinuum translated
nothing at all. The result was the right operation in gates the device does
not have. Every test here compares unitaries, with the native gates given
their vendor meaning.
"""

from __future__ import annotations

import math
import random
import warnings

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from qb_compiler import QBCompiler
from qb_compiler.compiler import GateOp
from qb_compiler.config import BACKEND_CONFIGS
from qb_compiler.ir.circuit import QBCircuit as IRCircuit
from qb_compiler.ir.converters.qiskit_converter import from_qiskit, to_qiskit
from qb_compiler.ir.operations import QBGate
from qb_compiler.passes.transformation.native_basis import (
    basis_family,
    native_definition,
    translate_to_native,
)

BASES = {
    "ibm": ("id", "rz", "sx", "x", "cz", "reset"),
    "rigetti": ("rx", "rz", "cz", "measure"),
    "ionq": ("gpi", "gpi2", "ms"),
    "iqm": ("prx", "cz", "measure"),
    "quantinuum": ("rz", "u1q", "zz"),
}

# name, qubits, parameters
GATES = [
    ("h", 1, ()),
    ("x", 1, ()),
    ("y", 1, ()),
    ("z", 1, ()),
    ("s", 1, ()),
    ("sdg", 1, ()),
    ("t", 1, ()),
    ("tdg", 1, ()),
    ("sx", 1, ()),
    ("rx", 1, (0.37,)),
    ("ry", 1, (-1.2,)),
    ("rz", 1, (2.9,)),
    ("p", 1, (0.6,)),
    ("u", 1, (0.3, 1.1, -0.7)),
    ("cx", 2, ()),
    ("cy", 2, ()),
    ("cz", 2, ()),
    ("ch", 2, ()),
    ("swap", 2, ()),
    ("iswap", 2, ()),
    ("ecr", 2, ()),
    ("cp", 2, (0.8,)),
    ("crx", 2, (0.5,)),
    ("crz", 2, (-0.9,)),
    ("rxx", 2, (0.4,)),
    ("rzz", 2, (1.3,)),
    ("ccx", 3, ()),
    ("ccz", 3, ()),
    ("cswap", 3, ()),
]


def _make(name, qubits, params, condition):  # type: ignore[no-untyped-def]
    return GateOp(name, tuple(qubits), tuple(params), None, condition)


def _operator(ops: list[GateOp], n_qubits: int) -> Operator:
    circ = IRCircuit(n_qubits=n_qubits)
    for op in ops:
        circ.add_gate(QBGate(op.name, tuple(op.qubits), tuple(op.params)))
    return Operator(to_qiskit(circ))


def _names(basis: tuple[str, ...]) -> set[str]:
    return set(basis) | {"measure", "reset", "barrier"}


@pytest.mark.parametrize("family", sorted(BASES))
@pytest.mark.parametrize("gate", GATES, ids=[g[0] for g in GATES])
def test_every_gate_reaches_the_native_set_and_keeps_its_unitary(
    family: str, gate: tuple[str, int, tuple[float, ...]]
) -> None:
    name, n_qubits, params = gate
    # Operands in a scrambled order, so a rule that mixes them up is caught.
    qubits = tuple(reversed(range(n_qubits))) if n_qubits > 1 else (0,)
    source = [GateOp("h", (0,), ()), GateOp(name, qubits, params)]
    source_in_basis, _ = translate_to_native(source, ("h", name), _make)

    out, untranslated = translate_to_native(source, BASES[family], _make)

    assert untranslated == []
    assert {op.name for op in out} <= _names(BASES[family])
    assert _operator(out, n_qubits).equiv(_operator(source_in_basis, n_qubits))


@pytest.mark.parametrize("family", sorted(BASES))
@pytest.mark.parametrize("seed", range(12))
def test_random_circuits_keep_their_unitary(family: str, seed: int) -> None:
    rng = random.Random(seed)
    n_qubits = 3
    source = []
    for _ in range(14):
        name, width, params = rng.choice(GATES)
        qubits = tuple(rng.sample(range(n_qubits), width))
        values = tuple(rng.uniform(-math.pi, math.pi) for _ in params)
        source.append(GateOp(name, qubits, values))

    out, untranslated = translate_to_native(source, BASES[family], _make)

    assert untranslated == []
    assert {op.name for op in out} <= _names(BASES[family])
    assert _operator(out, n_qubits).equiv(_operator(source, n_qubits))


@pytest.mark.parametrize("family", ["ionq", "iqm"])
def test_native_gates_given_as_input_pick_up_the_pending_frame(family: str) -> None:
    """An rz before a native axis gate must turn that gate's axis."""
    native = (
        [
            GateOp("gpi2", (0,), (0.1,)),
            GateOp("gpi", (1,), (0.3,)),
            GateOp("ms", (0, 1), (0.05, 0.2, 0.25)),
        ]
        if family == "ionq"
        else [
            GateOp("prx", (0,), (0.8, 0.3)),
            GateOp("cz", (0, 1), ()),
            GateOp("prx", (1,), (2.0, -1.0)),
        ]
    )
    source = [
        GateOp("rz", (0,), (0.9,)),
        GateOp("rz", (1,), (-0.4,)),
        *native,
        GateOp("t", (0,), ()),
    ]

    out, untranslated = translate_to_native(source, BASES[family], _make)

    assert untranslated == []
    assert {op.name for op in out} <= _names(BASES[family])
    assert _operator(out, 2).equiv(_operator(source, 2))


@pytest.mark.parametrize("family", ["ionq", "iqm"])
def test_an_arbitrary_axis_rotation_is_written_in_the_pulses_the_family_has(family: str) -> None:
    source = [GateOp("prx", (0,), (0.83, 1.9))]

    out, _ = translate_to_native(source, BASES[family], _make)

    assert {op.name for op in out} <= _names(BASES[family])
    assert _operator(out, 1).equiv(_operator(source, 1))


@pytest.mark.parametrize("family", sorted(BASES))
@pytest.mark.parametrize("taken", [True, False])
def test_a_conditional_gate_is_right_whether_or_not_it_fires(family: str, taken: bool) -> None:
    """Checked branch by branch: the conditional gates all run, or none do."""
    cond = (0, 1.0)
    source = [
        GateOp("h", (0,), ()),
        GateOp("t", (1,), ()),
        GateOp("ry", (1,), (0.7,), None, cond),
        GateOp("cx", (0, 1), (), None, cond),
        GateOp("s", (0,), ()),
        GateOp("cx", (1, 0), ()),
        GateOp("rz", (1,), (0.3,)),
    ]

    out, untranslated = translate_to_native(source, BASES[family], _make)

    def branch(ops: list[GateOp]) -> list[GateOp]:
        return [op for op in ops if op.condition is None or taken]

    assert untranslated == []
    assert all(op.condition in (None, cond) for op in out)
    assert _operator(branch(out), 2).equiv(_operator(branch(source), 2))


@pytest.mark.parametrize("family", ["ionq", "iqm"])
def test_a_frame_is_dropped_at_a_measurement_and_written_out_otherwise(family: str) -> None:
    measured = [GateOp("h", (0,), ()), GateOp("t", (0,), ()), GateOp("measure", (0,), (), 0)]
    unmeasured = measured[:2]

    with_measure, _ = translate_to_native(measured, BASES[family], _make)
    without, _ = translate_to_native(unmeasured, BASES[family], _make)

    assert with_measure[-1].name == "measure"
    assert len(without) > len(with_measure) - 1  # the Z rotation had to be made physical
    assert _operator(without, 1).equiv(_operator(unmeasured, 1))


def test_an_unknown_gate_is_left_and_reported() -> None:
    source = [GateOp("rz", (0,), (0.4,)), GateOp("mystery", (0,), ()), GateOp("h", (0,), ())]

    out, untranslated = translate_to_native(source, BASES["ionq"], _make)

    assert untranslated == ["mystery"]
    assert [op.name for op in out].count("mystery") == 1


def test_a_basis_of_unknown_names_translates_nothing_and_says_so() -> None:
    source = [GateOp("h", (0,), ())]

    out, untranslated = translate_to_native(source, ("foo", "bar"), _make)

    assert basis_family(("foo", "bar")) is None
    assert untranslated == ["h"]
    assert out == source


@pytest.mark.parametrize(
    ("name", "params", "reference"),
    [
        ("gpi", (0.0,), lambda q: q.x(0)),
        ("gpi", (0.25,), lambda q: q.y(0)),
        ("gpi2", (0.0,), lambda q: q.rx(math.pi / 2, 0)),
        ("gpi2", (0.25,), lambda q: q.ry(math.pi / 2, 0)),
        ("ms", (0.0, 0.0, 0.25), lambda q: q.rxx(math.pi / 2, 0, 1)),
        ("ms", (0.25, 0.25, 0.25), lambda q: q.ryy(math.pi / 2, 0, 1)),
        ("prx", (0.7, 0.0), lambda q: q.rx(0.7, 0)),
        ("prx", (0.7, math.pi / 2), lambda q: q.ry(0.7, 0)),
        ("u1q", (0.7, 0.0), lambda q: q.rx(0.7, 0)),
        ("zz", (), lambda q: q.rzz(math.pi / 2, 0, 1)),
    ],
)
def test_native_gates_mean_what_the_vendor_says(name, params, reference) -> None:  # type: ignore[no-untyped-def]
    definition = native_definition(name, params)
    expected = QuantumCircuit(definition.num_qubits)
    reference(expected)

    assert Operator(definition).equiv(Operator(expected))


def test_native_gates_survive_a_qiskit_round_trip_with_their_meaning() -> None:
    circ = IRCircuit(n_qubits=2)
    circ.add_gate(QBGate("gpi2", (0,), (0.1,)))
    circ.add_gate(QBGate("ms", (0, 1), (0.05, 0.2, 0.25)))
    circ.add_gate(QBGate("prx", (1,), (0.8, 0.3)))

    qc = to_qiskit(circ)
    back = from_qiskit(qc)

    assert [(g.name, g.qubits, g.params) for g in back.gates] == [
        (g.name, g.qubits, g.params) for g in circ.gates
    ]
    Operator(qc)  # has a matrix: every gate carries a definition


# ── end to end ──────────────────────────────────────────────────────────


def _zoo() -> QuantumCircuit:
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.ry(0.4, 1)
    qc.t(2)
    qc.cx(0, 1)
    qc.swap(1, 2)
    qc.iswap(0, 1)
    qc.ccx(0, 1, 2)
    qc.rzz(0.3, 0, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    return qc


@pytest.mark.parametrize("backend", sorted(BACKEND_CONFIGS))
def test_compile_output_is_native_on_every_backend(backend: str) -> None:
    spec = BACKEND_CONFIGS[backend]

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # the "left in the circuit" warning
        result = QBCompiler.from_backend(backend).compile(_zoo())

    names = {op.name for op in result.compiled_circuit.ops}
    assert names <= set(spec.basis_gates) | {"measure", "reset", "barrier"}, names
    assert sum(op.name == "measure" for op in result.compiled_circuit.ops) == 3
