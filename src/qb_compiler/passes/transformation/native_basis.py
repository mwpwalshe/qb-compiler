"""Translate a gate list into a backend's native gates.

Two steps. Qiskit reduces any gate it knows to a small intermediate set
(``rz``, ``sx``, ``x`` and one two-qubit gate). Exact rules then carry that
set to the native gates of each vendor family:

========== ======================= =====================================
family     native gates            how the intermediate set is carried
========== ======================= =====================================
standard   any Qiskit gate names   Qiskit translates straight to them
IonQ       ``gpi`` ``gpi2`` ``ms`` Z rotations become frame changes
IQM        ``prx`` ``cz``          Z rotations become frame changes
Quantinuum ``rz`` ``u1q`` ``zz``   one rule per gate
========== ======================= =====================================

Conventions for the native gates, with ``R(theta, phi)`` the rotation by
``theta`` about the axis ``cos(phi) X + sin(phi) Y``:

- ``gpi(t)`` is ``R(pi, 2 pi t)`` and ``gpi2(t)`` is ``R(pi/2, 2 pi t)``.
  The argument is in turns, as IonQ's API takes it.
- ``ms(t0, t1, theta)`` is ``exp(-i pi theta A0 A1)`` with ``Ak`` the axis at
  ``2 pi tk`` on qubit ``k``; ``theta = 0.25`` is the fully entangling gate
  and ``ms(0, 0, 0.25)`` equals ``rxx(pi/2)``.
- ``prx(theta, phi)`` and ``u1q(theta, phi)`` are ``R(theta, phi)``, in
  radians.
- ``zz`` is ``exp(-i pi/4 Z Z)``, which equals ``rzz(pi/2)``.

IonQ and IQM have no Z rotation. A Z rotation commutes past an axis rotation
by turning its axis, so it is carried forward as a per-qubit frame angle and
folded into the phase of every later gate. What is left of a frame at the
end of the circuit, on a qubit that is not measured, is written as two pi
pulses. Global phase is not kept.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

_NOT_GATES = frozenset({"measure", "reset", "barrier", "delay", "id"})
_PASS_THROUGH = frozenset({"measure", "reset", "barrier", "delay"})

#: Native gate names this module can write, with their parameter counts.
NATIVE_GATES: dict[str, tuple[int, int]] = {
    # name: (qubits, parameters)
    "gpi": (1, 1),
    "gpi2": (1, 1),
    "ms": (2, 3),
    "prx": (1, 2),
    "u1q": (1, 2),
    "zz": (2, 0),
}

_TWO_PI = 2.0 * math.pi
_TOL = 1e-12


class _Op(Protocol):
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...]
    condition: Any


def basis_family(basis: Iterable[str]) -> str | None:
    """Which family of native gates *basis* is: a name from the table, or ``None``."""
    names = {b.lower() for b in basis} - _NOT_GATES
    if {"gpi", "gpi2", "ms"} <= names:
        return "ionq"
    if {"prx", "cz"} <= names:
        return "iqm"
    if {"u1q", "zz", "rz"} <= names:
        return "quantinuum"
    if names and names <= _qiskit_gate_names():
        return "standard"
    return None


@lru_cache(maxsize=1)
def _qiskit_gate_names() -> frozenset[str]:
    from qiskit.circuit.library import get_standard_gate_name_mapping

    return frozenset(get_standard_gate_name_mapping()) - {"measure", "delay", "reset"}


@lru_cache(maxsize=1024)
def _template(name: str, n_qubits: int, n_params: int, basis: tuple[str, ...]) -> Any:
    """One gate rewritten in *basis* by Qiskit, with its angles left symbolic.

    Returns ``(parameters, instructions)``, or ``None`` when the gate is not
    a standard one or Qiskit cannot write it in *basis* symbolically. Each
    instruction is ``(name, operand positions, parameter expressions)``.
    """
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import Parameter
    from qiskit.circuit.library import get_standard_gate_name_mapping

    known = get_standard_gate_name_mapping().get("cx" if name == "cnot" else name)
    if known is None or known.num_qubits != n_qubits or len(known.params) != n_params:
        return None
    symbols = tuple(Parameter(f"p{i}") for i in range(n_params))
    try:
        qc = QuantumCircuit(n_qubits)
        qc.append(known.base_class(*symbols), list(range(n_qubits)))
        out = transpile(qc, basis_gates=list(basis), optimization_level=0)
    except Exception:
        return None

    allowed = set(basis)
    instructions = []
    for inst in out.data:
        if inst.operation.name not in allowed:
            return None
        instructions.append(
            (
                inst.operation.name,
                tuple(out.find_bit(q).index for q in inst.qubits),
                tuple(inst.operation.params),
            )
        )
    return symbols, tuple(instructions)


def _through_qiskit(
    name: str, n_qubits: int, params: tuple[float, ...], basis: tuple[str, ...]
) -> tuple[tuple[str, tuple[int, ...], tuple[float, ...]], ...] | None:
    """One gate rewritten in *basis* by Qiskit, or ``None`` if it cannot be.

    Qubits in the result are positions in the gate's own operand list. The
    rewrite is done once per gate name and basis, with symbolic angles, and
    the angles of each use are filled in afterwards.
    """
    template = _template(name, n_qubits, len(params), basis)
    if template is None:
        return None
    symbols, instructions = template
    binding = dict(zip(symbols, params, strict=True))

    result = []
    for gate, positions, expressions in instructions:
        values = []
        for expr in expressions:
            if hasattr(expr, "parameters"):
                expr = expr.bind({sym: binding[sym] for sym in expr.parameters})
            try:
                values.append(float(expr))
            except (TypeError, ValueError):
                return None
        result.append((gate, positions, tuple(values)))
    return tuple(result)


def _wrap(angle: float) -> float:
    """*angle* brought into ``(-pi, pi]``."""
    wrapped = math.remainder(angle, _TWO_PI)
    return math.pi if abs(wrapped + math.pi) < _TOL else wrapped


def _is_zero_rotation(angle: float) -> bool:
    return abs(math.remainder(angle, _TWO_PI)) < 1e-9


# Primitives of the intermediate form, as tuples:
#   ("rz", q, angle)            Z rotation
#   ("eq", q, theta, phi)       R(theta, phi), an axis rotation in the XY plane
#   ("xx", q0, q1, p0, p1, th)  exp(-i pi th A0 A1) with axes at p0, p1 (radians)
#   ("cz", q0, q1)


def _lower(name: str, qubits: tuple[int, ...], params: tuple[float, ...], family: str) -> Any:
    """Primitives for one gate, or ``None`` if the gate cannot be translated."""
    half_pi = math.pi / 2

    # Native gates given as input.
    if name == "gpi":
        return [("eq", qubits[0], math.pi, _TWO_PI * params[0])]
    if name == "gpi2":
        return [("eq", qubits[0], half_pi, _TWO_PI * params[0])]
    if name == "ms":
        theta = params[2] if len(params) > 2 else 0.25
        return [("xx", qubits[0], qubits[1], _TWO_PI * params[0], _TWO_PI * params[1], theta)]
    if name in ("prx", "u1q"):
        return [("eq", qubits[0], params[0], params[1])]
    if name == "zz":
        return [("zz", qubits[0], qubits[1])]

    two_qubit = "cx" if family == "ionq" else "cz"
    lowered = _through_qiskit(name, len(qubits), params, ("rz", "sx", "x", two_qubit))
    if lowered is None:
        return None

    out: list[Any] = []
    for gate, positions, values in lowered:
        q = tuple(qubits[p] for p in positions)
        if gate == "rz":
            out.append(("rz", q[0], values[0]))
        elif gate == "sx":
            out.append(("eq", q[0], half_pi, 0.0))
        elif gate == "x":
            out.append(("eq", q[0], math.pi, 0.0))
        elif gate == "cz":
            out.append(("cz", q[0], q[1]))
        else:  # cx, IonQ only: ry(pi/2) c, xx(pi/2), rx(-pi/2) c, rx(-pi/2) t, ry(-pi/2) c
            control, target = q
            out.append(("eq", control, half_pi, half_pi))
            out.append(("xx", control, target, 0.0, 0.0, 0.25))
            out.append(("eq", control, half_pi, math.pi))
            out.append(("eq", target, half_pi, math.pi))
            out.append(("eq", control, half_pi, -half_pi))
    return out


def translate_to_native(
    ops: Sequence[_Op],
    basis: Iterable[str],
    make: Callable[[str, tuple[int, ...], tuple[float, ...], Any], Any],
) -> tuple[list[Any], list[str]]:
    """Rewrite *ops* in the native gates named by *basis*.

    Parameters
    ----------
    ops :
        Operations with ``name``, ``qubits``, ``params`` and ``condition``.
        Measurements, resets, barriers and delays are passed through.
    basis :
        The backend's native gate names.
    make :
        ``make(name, qubits, params, condition)`` builds one output operation.

    Returns
    -------
    (operations, untranslated)
        The rewritten list, and the names of gates that could not be
        translated and were left as they are. The second list is empty when
        every gate in the result is native.
    """
    basis_names = {b.lower() for b in basis}
    family = basis_family(basis_names)
    in_basis = basis_names | _PASS_THROUGH

    if family is None:
        left = sorted({op.name for op in ops if op.name not in in_basis})
        return list(ops), left

    if family == "standard":
        return _translate_standard(ops, basis_names, in_basis, make)
    if family == "quantinuum":
        return _translate_quantinuum(ops, in_basis, make)
    return _translate_with_frames(ops, family, make)


def _translate_standard(
    ops: Sequence[_Op],
    basis_names: set[str],
    in_basis: set[str],
    make: Callable[[str, tuple[int, ...], tuple[float, ...], Any], Any],
) -> tuple[list[Any], list[str]]:
    target = tuple(sorted(basis_names - _NOT_GATES))
    out: list[Any] = []
    left: set[str] = set()
    for op in ops:
        if op.name in in_basis:
            out.append(op)
            continue
        rewritten = _through_qiskit(op.name, len(op.qubits), tuple(op.params), target)
        if rewritten is None:
            left.add(op.name)
            out.append(op)
            continue
        for name, positions, values in rewritten:
            out.append(make(name, tuple(op.qubits[p] for p in positions), values, op.condition))
    return out, sorted(left)


def _translate_quantinuum(
    ops: Sequence[_Op],
    in_basis: set[str],
    make: Callable[[str, tuple[int, ...], tuple[float, ...], Any], Any],
) -> tuple[list[Any], list[str]]:
    half_pi = math.pi / 2
    out: list[Any] = []
    left: set[str] = set()
    for op in ops:
        if op.name in in_basis:
            out.append(op)
            continue
        primitives = _lower(op.name, tuple(op.qubits), tuple(op.params), "quantinuum")
        if primitives is None:
            left.add(op.name)
            out.append(op)
            continue
        cond = op.condition
        for prim in primitives:
            if prim[0] == "rz":
                if not _is_zero_rotation(prim[2]):
                    out.append(make("rz", (prim[1],), (_wrap(prim[2]),), cond))
            elif prim[0] == "eq":
                out.append(make("u1q", (prim[1],), (prim[2], _wrap(prim[3])), cond))
            else:  # cz = zz after rz(-pi/2) on both qubits
                out.append(make("rz", (prim[1],), (-half_pi,), cond))
                out.append(make("rz", (prim[2],), (-half_pi,), cond))
                out.append(make("zz", (prim[1], prim[2]), (), cond))
    return out, sorted(left)


def _translate_with_frames(
    ops: Sequence[_Op],
    family: str,
    make: Callable[[str, tuple[int, ...], tuple[float, ...], Any], Any],
) -> tuple[list[Any], list[str]]:
    """IonQ and IQM: carry Z rotations forward as per-qubit frame angles.

    Invariant: the true state is ``Rz(frame)`` applied to the state the
    emitted gates produce. An axis rotation ``R(theta, phi)`` after a pending
    ``Rz(f)`` equals ``Rz(f)`` after ``R(theta, phi - f)``.
    """
    frame: dict[int, float] = {}
    out: list[Any] = []
    left: set[str] = set()

    def axis_gate(q: int, theta: float, phi: float, cond: Any) -> None:
        if family == "iqm":
            out.append(make("prx", (q,), (theta, _wrap(phi)), cond))
            return
        turns = _wrap(phi) / _TWO_PI
        if abs(theta - math.pi) < 1e-9:
            out.append(make("gpi", (q,), (turns,), cond))
        elif abs(theta - math.pi / 2) < 1e-9:
            out.append(make("gpi2", (q,), (turns,), cond))
        else:
            # Only pi and pi/2 pulses exist. Rx(theta) is Ry(-pi/2), Rz(theta),
            # Ry(pi/2) in time order, with the Z rotation as two pi pulses;
            # turning every axis by phi gives R(theta, phi).
            for th, ph in (
                (math.pi / 2, phi - math.pi / 2),
                (math.pi, phi),
                (math.pi, phi + theta / 2),
                (math.pi / 2, phi + math.pi / 2),
            ):
                axis_gate(q, th, ph, cond)

    def physical_rz(q: int, angle: float, cond: Any) -> None:
        """Rz(angle) as two pi pulses: R(pi, angle/2) after R(pi, 0)."""
        if _is_zero_rotation(angle):
            return
        axis_gate(q, math.pi, 0.0, cond)
        axis_gate(q, math.pi, angle / 2, cond)

    def emit(primitives: list[Any], angles: dict[int, float], cond: Any) -> None:
        for prim in primitives:
            kind = prim[0]
            if kind == "rz":
                angles[prim[1]] = angles.get(prim[1], 0.0) + prim[2]
            elif kind == "eq":
                axis_gate(prim[1], prim[2], prim[3] - angles.get(prim[1], 0.0), cond)
            elif kind == "cz":
                out.append(make("cz", (prim[1], prim[2]), (), cond))  # commutes with Rz
            elif kind == "xx":
                _, q0, q1, p0, p1, theta = prim
                out.append(
                    make(
                        "ms",
                        (q0, q1),
                        (
                            _wrap(p0 - angles.get(q0, 0.0)) / _TWO_PI,
                            _wrap(p1 - angles.get(q1, 0.0)) / _TWO_PI,
                            theta,
                        ),
                        cond,
                    )
                )
            else:  # zz has no place in these families
                raise ValueError(f"cannot write {kind!r} in the {family} basis")

    for op in ops:
        if op.name in _PASS_THROUGH:
            if op.name in ("measure", "reset"):
                # A Z rotation before either changes nothing that can be seen.
                for q in op.qubits:
                    frame.pop(q, None)
            out.append(op)
            continue

        primitives = _lower(op.name, tuple(op.qubits), tuple(op.params), family)
        if primitives is None:
            # Left as it is. Its qubits' frames are made physical first, so
            # the gates around it still mean what they did.
            for q in op.qubits:
                physical_rz(q, frame.pop(q, 0.0), None)
            left.add(op.name)
            out.append(op)
            continue

        if op.condition is None:
            emit(primitives, frame, None)
            continue

        # A conditional gate cannot change the frame, which is fixed when the
        # circuit is written. Any Z rotation it leaves is made physical, under
        # the same condition.
        local = {q: frame.get(q, 0.0) for q in op.qubits}
        emit(primitives, local, op.condition)
        for q in op.qubits:
            physical_rz(q, local[q] - frame.get(q, 0.0), op.condition)

    for q in sorted(frame):
        physical_rz(q, frame[q], None)
    return out, sorted(left)


def native_definition(name: str, params: Sequence[float]) -> Any:
    """A Qiskit circuit equal to native gate *name*, or ``None`` if it is not one.

    Equal up to a global phase. Used to give the native gates a meaning when
    a circuit is handed to Qiskit.
    """
    if name not in NATIVE_GATES:
        return None
    from qiskit import QuantumCircuit

    n_qubits, n_params = NATIVE_GATES[name]
    values = [float(p) for p in params]
    if name == "ms" and len(values) == 2:
        values.append(0.25)
    if len(values) != n_params:
        return None

    qc = QuantumCircuit(n_qubits, name=name)
    if name == "gpi":
        qc.r(math.pi, _TWO_PI * values[0], 0)
    elif name == "gpi2":
        qc.r(math.pi / 2, _TWO_PI * values[0], 0)
    elif name in ("prx", "u1q"):
        qc.r(values[0], values[1], 0)
    elif name == "zz":
        qc.rzz(math.pi / 2, 0, 1)
    else:  # ms: turn both axes to X, rotate about XX, turn back
        p0, p1 = _TWO_PI * values[0], _TWO_PI * values[1]
        qc.rz(-p0, 0)
        qc.rz(-p1, 1)
        qc.rxx(_TWO_PI * values[2], 0, 1)
        qc.rz(p0, 0)
        qc.rz(p1, 1)
    return qc
