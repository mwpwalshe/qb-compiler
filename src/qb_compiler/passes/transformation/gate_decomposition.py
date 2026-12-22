"""Gate decomposition transformation pass.

Decomposes gates into a target native basis gate set, applying known
decomposition rules for standard gates.
"""

from __future__ import annotations

import math

from qb_compiler.ir.circuit import QBCircuit
from qb_compiler.ir.operations import QBBarrier, QBGate, QBMeasure
from qb_compiler.passes.base import PassResult, TransformationPass


class GateDecompositionPass(TransformationPass):
    """Decompose gates into a target native basis gate set.

    Parameters
    ----------
    target_basis : tuple[str, ...]
        Gate names in the target native basis (e.g. ``("cx", "rz", "sx", "x", "id")``
        for IBM Eagle, or ``("cz", "rx", "rz")`` for Rigetti).
    """

    def __init__(self, target_basis: tuple[str, ...]) -> None:
        self._target_basis = frozenset(target_basis)

    @property
    def name(self) -> str:
        return "gate_decomposition"

    # ── decomposition rules ────────────────────────────────────────────

    def _decompose_h(self, qubits: tuple[int, ...]) -> list[QBGate]:
        """H -> rz(pi/2) sx rz(pi/2)  [IBM-style] or rx(pi/2) rz(pi/2) rx(pi/2) [Rigetti].

        Both are equal to H up to a global phase.
        """
        q = qubits[0]
        if "sx" in self._target_basis and "rz" in self._target_basis:
            # IBM decomposition: H = Rz(pi/2) . SX . Rz(pi/2), up to global phase.
            # The angle is pi/2, not pi: Rz(pi) . SX . Rz(pi) is SX-dagger.
            return [
                QBGate(name="rz", qubits=(q,), params=(math.pi / 2,)),
                QBGate(name="sx", qubits=(q,), params=()),
                QBGate(name="rz", qubits=(q,), params=(math.pi / 2,)),
            ]
        elif "rx" in self._target_basis and "rz" in self._target_basis:
            # Rigetti decomposition: H = Rx(pi/2) . Rz(pi/2) . Rx(pi/2)
            return [
                QBGate(name="rx", qubits=(q,), params=(math.pi / 2,)),
                QBGate(name="rz", qubits=(q,), params=(math.pi / 2,)),
                QBGate(name="rx", qubits=(q,), params=(math.pi / 2,)),
            ]
        raise ValueError(
            f"Cannot decompose 'h' into basis {set(self._target_basis)}: need (sx, rz) or (rx, rz)"
        )

    def _decompose_cx(self, qubits: tuple[int, ...]) -> list[QBGate]:
        """CX -> ECR + single-qubit gates (for ECR-native backends).

        In circuit order: x on control, sx on target, ecr(control, target),
        rz(pi/2) on control. Equal to CX up to a global phase.
        """
        basis = self._target_basis
        if "ecr" in basis and "sx" in basis and "rz" in basis:
            ctrl, tgt = qubits
            # X on the control, written as two SX when the basis has no X.
            x_ctrl = (
                [QBGate(name="x", qubits=(ctrl,), params=())]
                if "x" in basis
                else [
                    QBGate(name="sx", qubits=(ctrl,), params=()),
                    QBGate(name="sx", qubits=(ctrl,), params=()),
                ]
            )
            return [
                *x_ctrl,
                QBGate(name="sx", qubits=(tgt,), params=()),
                QBGate(name="ecr", qubits=(ctrl, tgt), params=()),
                QBGate(name="rz", qubits=(ctrl,), params=(math.pi / 2,)),
            ]
        raise ValueError(
            f"Cannot decompose 'cx' into basis {set(basis)}: need 'ecr', 'sx' and 'rz' in basis"
        )

    def _can_reach_cx(self) -> bool:
        """True when CX is native or can be rewritten through ECR.

        Rules that emit CX rely on ``_decompose_gate`` translating it
        afterwards when it is not itself in the basis.
        """
        basis = self._target_basis
        return "cx" in basis or ("ecr" in basis and "sx" in basis and "rz" in basis)

    def _decompose_swap(self, qubits: tuple[int, ...]) -> list[QBGate]:
        """SWAP -> CX CX CX."""
        a, b = qubits
        if not self._can_reach_cx():
            raise ValueError(
                f"Cannot decompose 'swap' into basis {set(self._target_basis)}: "
                "need 'cx', or 'ecr' with 'sx' and 'rz'"
            )
        return [
            QBGate(name="cx", qubits=(a, b), params=()),
            QBGate(name="cx", qubits=(b, a), params=()),
            QBGate(name="cx", qubits=(a, b), params=()),
        ]

    def _decompose_ccx(self, qubits: tuple[int, ...]) -> list[QBGate]:
        """Toffoli (CCX) decomposition into CX + single-qubit gates.

        Uses the standard 6-CX decomposition with H and T/Tdg gates,
        further decomposable if needed.
        """
        a, b, c = qubits  # control1, control2, target

        if not self._can_reach_cx():
            raise ValueError(
                f"Cannot decompose 'ccx' into basis {set(self._target_basis)}: "
                "need 'cx', or 'ecr' with 'sx' and 'rz'"
            )

        # Standard Toffoli decomposition: H, CX, T, Tdg gates
        # We'll use the basis-compatible version with rz for T/Tdg and
        # the H decomposition from above if h is not in basis
        pi4 = math.pi / 4
        gates: list[QBGate] = []

        def _h(q: int) -> list[QBGate]:
            if "h" in self._target_basis:
                return [QBGate(name="h", qubits=(q,), params=())]
            return self._decompose_h((q,))

        def _t(q: int) -> QBGate:
            return QBGate(name="rz", qubits=(q,), params=(pi4,))

        def _tdg(q: int) -> QBGate:
            return QBGate(name="rz", qubits=(q,), params=(-pi4,))

        # Toffoli = sequence of H, CNOT, T, Tdg
        gates.extend(_h(c))
        gates.append(QBGate(name="cx", qubits=(b, c), params=()))
        gates.append(_tdg(c))
        gates.append(QBGate(name="cx", qubits=(a, c), params=()))
        gates.append(_t(c))
        gates.append(QBGate(name="cx", qubits=(b, c), params=()))
        gates.append(_tdg(c))
        gates.append(QBGate(name="cx", qubits=(a, c), params=()))
        gates.append(_t(b))
        gates.append(_t(c))
        gates.extend(_h(c))
        gates.append(QBGate(name="cx", qubits=(a, b), params=()))
        gates.append(_t(a))
        gates.append(_tdg(b))
        gates.append(QBGate(name="cx", qubits=(a, b), params=()))

        return gates

    # ── main logic ─────────────────────────────────────────────────────

    def _decompose_gate(self, gate: QBGate) -> list[QBGate]:
        """Decompose a single gate. Returns list of basis gates."""
        if gate.name in self._target_basis:
            return [gate]

        decomposers = {
            "h": self._decompose_h,
            "cx": self._decompose_cx,
            "swap": self._decompose_swap,
            "ccx": self._decompose_ccx,
        }

        decomposer = decomposers.get(gate.name)
        if decomposer is None:
            raise ValueError(
                f"No decomposition rule for gate '{gate.name}' into basis {set(self._target_basis)}"
            )

        result = decomposer(gate.qubits)

        # Recursively decompose if any result gates are still not in basis
        final: list[QBGate] = []
        for g in result:
            if g.name in self._target_basis:
                final.append(g)
            else:
                final.extend(self._decompose_gate(g))

        if gate.condition is not None:
            # Every gate the rule emits runs under the original condition.
            final = [
                QBGate(name=g.name, qubits=g.qubits, params=g.params, condition=gate.condition)
                for g in final
            ]
        return final

    def transform(self, circuit: QBCircuit, context: dict) -> PassResult:
        new_circuit = QBCircuit(
            n_qubits=circuit.n_qubits,
            n_clbits=circuit.n_clbits,
            name=circuit.name,
        )
        decomposed_count = 0

        for op in circuit.iter_ops():
            if isinstance(op, QBGate):
                if op.name in self._target_basis:
                    new_circuit.add_gate(op)
                else:
                    decomposed_gates = self._decompose_gate(op)
                    for g in decomposed_gates:
                        new_circuit.add_gate(g)
                    decomposed_count += 1
            elif isinstance(op, QBMeasure):
                new_circuit.add_measurement(op.qubit, op.clbit)
            elif isinstance(op, QBBarrier):
                new_circuit.add_barrier(op.qubits)

        context["decomposed_gates"] = decomposed_count

        return PassResult(
            circuit=new_circuit,
            metadata={"decomposed_gates": decomposed_count},
            modified=decomposed_count > 0,
        )
