"""Qiskit transpiler integration for qb-compiler.

Provides :class:`QBCalibrationLayout`, a Qiskit ``AnalysisPass`` that uses
calibration data (T1, T2, readout error, gate error) to assign virtual qubits
to the best-scoring physical qubits.  Also provides a convenience function
:func:`qb_transpile` that wires everything together.

Usage::

    from qb_compiler.qiskit_plugin import QBCalibrationLayout, qb_transpile

    # Option A: Drop into a Qiskit pass manager
    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    pm.layout.append(QBCalibrationLayout(calibration_data))

    # Option B: One-liner
    compiled = qb_transpile(circuit, backend="ibm_fez", calibration_path="cal.json")
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qiskit.transpiler import CouplingMap
from qiskit.transpiler.basepasses import AnalysisPass
from qiskit.transpiler.layout import Layout

from qb_compiler.config import BACKEND_CONFIGS
from qb_compiler.exceptions import BackendNotSupportedError, QBCompilerError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from qiskit.circuit import QuantumCircuit

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Basis gates Qiskit can target by name
# ═══════════════════════════════════════════════════════════════════════


class QiskitBasisNotSupportedError(BackendNotSupportedError, ValueError):
    """Raised when a backend's native gates cannot be targeted by gate name.

    Qiskit only accepts its own standard gates through a list of gate names.
    A backend whose native set has other gates (IonQ ``gpi``/``gpi2``/``ms``,
    IQM ``prx``, Quantinuum ``u1q``/``zz``) needs a ``Target`` that defines
    them, which the name-based entry points here do not build.

    Also a ``ValueError``, which is what Qiskit raised for the same input
    before this check existed.
    """

    def __init__(self, backend: str | None, non_standard: list[str]) -> None:
        self.backend = backend or "backend"
        self.available = sorted(
            name
            for name, spec in BACKEND_CONFIGS.items()
            if not _non_standard_gates(spec.basis_gates)
        )
        self.non_standard = list(non_standard)
        gates = ", ".join(self.non_standard)
        subject = f"Backend '{backend}'" if backend else "This basis"
        QBCompilerError.__init__(
            self,
            f"{subject} is not supported through the Qiskit entry points: its native "
            f"gates ({gates}) are not standard Qiskit gates, and Qiskit cannot translate "
            f"a circuit into gates it only knows by name. Build the pass manager from "
            f"the vendor's Qiskit backend object, or from a Target that defines these "
            f"gates, with qb_compiler.passmanager(backend_or_target). To compile to "
            f"these gates without Qiskit's pipeline, use "
            f"QBCompiler.from_backend(name).compile(circuit). "
            f"Backend names that do work here: {', '.join(self.available)}.",
        )


def _non_standard_gates(basis_gates: Iterable[str] | None) -> list[str]:
    """Names in *basis_gates* that Qiskit will not accept as a basis by name."""
    if not basis_gates:
        return []
    from qiskit.circuit.controlflow import CONTROL_FLOW_OP_NAMES
    from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping

    known = set(get_standard_gate_name_mapping()) | {"measure", "delay", "reset"}
    known |= set(CONTROL_FLOW_OP_NAMES)
    return [g for g in basis_gates if g not in known]


def _require_qiskit_basis(basis_gates: Iterable[str] | None, backend: str | None = None) -> None:
    """Raise :class:`QiskitBasisNotSupportedError` for a basis Qiskit rejects.

    Called before any pass manager is built, so the caller gets one error
    that names the backend and says what to use instead. No other basis is
    substituted.
    """
    non_standard = _non_standard_gates(basis_gates)
    if non_standard:
        raise QiskitBasisNotSupportedError(backend, non_standard)


# ═══════════════════════════════════════════════════════════════════════
# Qubit scoring
# ═══════════════════════════════════════════════════════════════════════


# What a qubit is scored with when the snapshot says nothing for a field.
_MISSING_DEFAULTS: dict[str, float] = {
    "t1_us": 50.0,
    "t2_us": 25.0,
    "readout_error": 0.05,
    "gate_error_2q": 0.01,
    "gate_error_1q": 0.001,
}
# Score of a coupling-map edge with no two-qubit gate error in the snapshot.
_MISSING_EDGE_ERROR = 0.01
# A missing value is scored this much worse than the worst value the snapshot
# reports for the same field, so that it ranks behind every measured one.
_MISSING_MARGIN = 1.01


def _behind_worst_error(fixed: float, reported: Iterable[float]) -> float:
    """Error to assume for a missing value, given the errors that were reported."""
    worst = max(reported, default=0.0)
    return max(fixed, min(1.0, worst * _MISSING_MARGIN))


def _score_qubit(qubit_data: dict[str, Any], defaults: dict[str, float] | None = None) -> float:
    """Score a physical qubit: *lower* is better.

    Combines T1, T2, readout error, and gate errors into a single quality
    metric. Single-qubit and two-qubit gate errors are tracked separately
    and weighted differently because they contribute to circuit fidelity at
    very different scales (typical 2q error ~5e-3 to 2e-2, typical 1q error
    ~1e-4 to 1e-3: a 10-100x ratio). Pooling them into a single arithmetic
    mean (qb-compiler ≤0.5.0) caused the 1q signal to dilute the 2q signal
    when full-coverage calibration data was supplied, regressing chain
    selection on dense-1q workloads (UCCSD, HEA) by ~5-7% estimated fidelity
    on IBM Fez. v0.5.1 separates the tracks; weights tuned empirically against
    ``experiments/qb_compiler_v0_5_benchmarks/bench_layout_quality.py``.

    Missing values (``None`` or an absent key) fall through to pessimistic
    defaults so qubits with incomplete calibration are deprioritised;
    *defaults* overrides those per key. A reported zero is a value, not a
    missing one: a readout error of 0.0 scores as 0.0, and a T1 or T2 of 0
    scores as the worst coherence there is. Backward-compatible with the
    legacy ``gate_error`` key (treated as 2-qubit) for v0.4-fixture inputs.

    Score formula (v0.5.1)::

        score = w_ro  * readout_error
              + w_t1  * (1 / T1)
              + w_t2  * (1 / T2)
              + w_2q  * avg_2q_gate_error
              + w_1q  * avg_1q_gate_error

    Default weights: w_ro=0.35, w_t1=0.10, w_t2=0.10, w_2q=0.40, w_1q=0.05.
    """
    # Weights (v0.5.1): 2q error is the only gate-error term that contributes
    # to chain selection. The 1q error track is captured but weighted at zero
    # because the current chain selector is connectivity-blind: it picks the
    # N best-scoring qubits regardless of whether they form a connected
    # subgraph on the device topology, and giving the 1q signal any weight
    # at all reduces the score's discrimination on the 2q dimension that
    # actually matters for chain choice. A connectivity-aware scorer that
    # can productively consume the 1q signal is scheduled for v0.6.
    w_ro = 0.40
    w_t1 = 0.10
    w_t2 = 0.10
    w_2q = 0.40
    w_1q = 0.00

    missing = {**_MISSING_DEFAULTS, **(defaults or {})}

    def _value(key: str) -> float:
        value = qubit_data.get(key)
        return missing[key] if value is None else float(value)

    t1 = _value("t1_us")
    t2 = _value("t2_us")
    readout_err = _value("readout_error")

    # Backward compat: if caller passes legacy "gate_error" (single track,
    # v0.5.0 interface), treat it as a 2-qubit signal because that's what the
    # v0.4 fixture path supplied.
    err_2q = qubit_data.get("gate_error_2q")
    err_1q = qubit_data.get("gate_error_1q")
    if err_2q is None and "gate_error" in qubit_data:
        err_2q = qubit_data.get("gate_error")
    if err_2q is None:
        err_2q = missing["gate_error_2q"]
    if err_1q is None:
        err_1q = missing["gate_error_1q"]

    # Normalise T1/T2 into error-like quantities (larger T → smaller contribution).
    # Anything at or below 1 us, zero included, takes the full penalty.
    t1_contribution = 1.0 / max(t1, 1.0)
    t2_contribution = 1.0 / max(t2, 1.0)

    return (
        w_ro * readout_err
        + w_t1 * t1_contribution
        + w_t2 * t2_contribution
        + w_2q * err_2q
        + w_1q * err_1q
    )


def _load_calibration_dict(source: dict | str | Path) -> dict:
    """Normalise *source* into a parsed calibration dict."""
    if isinstance(source, (str, Path)):
        with open(source) as fh:
            return json.load(fh)  # type: ignore[no-any-return]
    if isinstance(source, dict):
        return source
    raise TypeError(f"calibration_data must be a dict or path, got {type(source)}")


def _resolve_backend(
    backend: object | None,
) -> tuple[list[str] | None, CouplingMap | None, str | None]:
    """Resolve a *backend* arg to ``(basis_gates, coupling_map, name)``.

    Accepts ``None``, a string registered in :data:`BACKEND_CONFIGS`, or
    a Qiskit ``BackendV1`` / ``BackendV2`` instance. The object path
    queries ``.configuration()`` / ``.target`` / ``.basis_gates`` at
    runtime so the registry's cached gate set can't go stale on the
    real device (e.g. a registry basis-gate staleness incident
        (Heron's native two-qubit gate is ``cz``)).

    The returned ``name`` is forwarded to :func:`_provider_to_dict` for
    snapshot labelling when a calibration provider is also passed.
    """
    if backend is None:
        return None, None, None

    if isinstance(backend, str):
        if backend in BACKEND_CONFIGS:
            spec = BACKEND_CONFIGS[backend]
            return list(spec.basis_gates), None, backend
        # Unknown string. Return it as the name so the calibration provider
        # still gets a label, but skip backend-aware targeting.
        return None, None, backend

    # Duck-typed object path. Tolerates BackendV1, BackendV2, IBM-runtime
    # backends, and minimal test stubs without pinning a Qiskit class.
    name_attr = getattr(backend, "name", None)
    name: str | None
    if callable(name_attr):
        # BackendV1 exposes name as a method.
        try:
            name = str(name_attr())
        except Exception:
            name = None
    elif isinstance(name_attr, str):
        name = name_attr
    else:
        name = None

    basis_gates: list[str] | None = None
    coupling_map: CouplingMap | None = None

    # .configuration() covers BackendV1 and qiskit-ibm-runtime BackendV2
    # (which keeps it for back-compat).
    config_fn = getattr(backend, "configuration", None)
    if callable(config_fn):
        try:
            cfg = config_fn()
        except Exception:
            cfg = None
        if cfg is not None:
            bg = getattr(cfg, "basis_gates", None)
            if bg is not None:
                basis_gates = list(bg)
            cm = getattr(cfg, "coupling_map", None)
            if cm is not None:
                try:
                    coupling_map = CouplingMap(couplinglist=list(cm))
                except Exception:
                    coupling_map = None

    # Modern BackendV2 fallback when .configuration() did not yield a basis.
    if basis_gates is None:
        target = getattr(backend, "target", None)
        if target is not None:
            op_names = getattr(target, "operation_names", None)
            if op_names is not None:
                basis_gates = list(op_names)
            build_cm = getattr(target, "build_coupling_map", None)
            if coupling_map is None and callable(build_cm):
                try:
                    coupling_map = build_cm()
                except Exception:
                    coupling_map = None

    # Bare .basis_gates attr, mostly for test stubs.
    if basis_gates is None:
        bg = getattr(backend, "basis_gates", None)
        if bg is not None:
            basis_gates = list(bg)

    if basis_gates is None:
        raise TypeError(
            f"backend object of type {type(backend).__name__} does not expose "
            "basis_gates via .configuration(), .target, or .basis_gates. "
            "Pass a string backend name registered in BACKEND_CONFIGS, "
            "or a Qiskit BackendV1/V2 instance."
        )

    return basis_gates, coupling_map, name


def _provider_to_dict(provider: object, backend_hint: str | None = None) -> dict:
    """Materialise a CalibrationProvider snapshot into the dict format
    consumed by :class:`QBCalibrationLayout`.

    Used internally by :func:`qb_transpile` when called with
    ``calibration_provider=...``. Walks the provider's ``get_all_*``
    methods and emits a qb-compiler-compatible calibration dict
    (top-level ``qubit_properties``, ``gate_properties``,
    ``coupling_map``, ``basis_gates``).

    The provider's underlying ``BackendProperties`` (when accessible
    via ``_props`` per :class:`StaticCalibrationProvider`) is preferred
    because it preserves the coupling_map exactly. Otherwise we
    reconstruct from per-qubit / per-gate getters.
    """
    # Preferred path: provider wraps a BackendProperties (e.g. StaticCalibrationProvider).
    # LiveCalibrationProvider wraps a StaticCalibrationProvider in turn, so drill
    # one level deeper if needed.
    underlying = getattr(provider, "_props", None)
    if underlying is None:
        snapshot = getattr(provider, "_snapshot", None)
        if snapshot is not None:
            underlying = getattr(snapshot, "_props", None)
    if underlying is None:
        # IBMRuntimeCalibrationProvider (and other live providers) wrap a
        # StaticCalibrationProvider under ``_delegate``; its ``_props`` carries the
        # coupling_map. Without this the live path fell through to the fallback below
        # and dropped the topology, silently disabling calibration-aware layout.
        delegate = getattr(provider, "_delegate", None)
        if delegate is not None:
            underlying = getattr(delegate, "_props", None)
    if underlying is not None:
        return {
            "backend_name": getattr(underlying, "backend", backend_hint or "unknown"),
            "n_qubits": getattr(underlying, "n_qubits", None),
            "timestamp": getattr(underlying, "timestamp", None),
            "basis_gates": list(getattr(underlying, "basis_gates", [])),
            "coupling_map": [list(e) for e in getattr(underlying, "coupling_map", [])],
            "qubit_properties": [
                {
                    "qubit": q.qubit_id,
                    "T1": q.t1_us,
                    "T2": q.t2_us,
                    "frequency": q.frequency_ghz,
                    "readout_error": q.readout_error,
                    "readout_error_0to1": q.readout_error_0to1,
                    "readout_error_1to0": q.readout_error_1to0,
                }
                for q in underlying.qubit_properties
            ],
            "gate_properties": [
                {
                    "gate": g.gate_type,
                    "qubits": list(g.qubits),
                    "parameters": {
                        "gate_error": g.error_rate,
                        "gate_length": g.gate_time_ns,
                    },
                }
                for g in underlying.gate_properties
            ],
        }

    # Fallback path: walk the abstract provider interface
    gate_props = [
        {
            "gate": g.gate_type,
            "qubits": list(g.qubits),
            "parameters": {
                "gate_error": g.error_rate,
                "gate_length": g.gate_time_ns,
            },
        }
        for g in provider.get_all_gate_properties()  # type: ignore[attr-defined]
    ]
    # Reconstruct the coupling map from 2Q gate pairs so a provider that exposes no
    # underlying BackendProperties still yields topology; without it VF2 layout has no
    # connectivity and calibration-aware placement silently degrades to the default.
    coupling = sorted({tuple(g["qubits"]) for g in gate_props if len(g["qubits"]) == 2})
    return {
        "backend_name": getattr(provider, "backend_name", backend_hint or "unknown"),
        "timestamp": str(getattr(provider, "timestamp", "")),
        "coupling_map": [list(e) for e in coupling],
        "qubit_properties": [
            {
                "qubit": q.qubit_id,
                "T1": q.t1_us,
                "T2": q.t2_us,
                "readout_error": q.readout_error,
                "readout_error_0to1": getattr(q, "readout_error_0to1", None),
                "readout_error_1to0": getattr(q, "readout_error_1to0", None),
            }
            for q in provider.get_all_qubit_properties()  # type: ignore[attr-defined]
        ],
        "gate_properties": gate_props,
    }


def _build_qubit_scores(cal_data: dict) -> dict[int, float]:
    """Build ``{physical_qubit: score}`` from a QubitBoost calibration dict.

    v0.5.1: separates single-qubit (1q) and two-qubit (2q) gate-error tracks
    so :func:`_score_qubit` can weight them at appropriate magnitudes. v0.4
    fixture format (2q-only ``gate_properties``) populates the 2q track only;
    1q track stays empty and falls through to default. v0.5 live-fetch format
    (full coverage) populates both. Either way the layout-selection ranking
    is dominated by the 2q signal, which is the load-bearing signal for
    chain selection on every benchmarked NISQ workload class.
    """
    qubit_props = cal_data.get("qubit_properties", [])

    # Track 1q and 2q gate errors separately
    gate_errors_1q: dict[int, list[float]] = {}
    gate_errors_2q: dict[int, list[float]] = {}
    for gp in cal_data.get("gate_properties", []):
        err = (gp.get("parameters") or {}).get("gate_error")
        if err is None:
            continue
        qubits = gp.get("qubits", [])
        if len(qubits) == 1:
            gate_errors_1q.setdefault(qubits[0], []).append(err)
        elif len(qubits) >= 2:
            for q in qubits:
                gate_errors_2q.setdefault(q, []).append(err)

    per_qubit: dict[int, dict[str, float | None]] = {}
    for qp in qubit_props:
        qid = qp["qubit"]
        err_01 = qp.get("readout_error_0to1")
        err_10 = qp.get("readout_error_1to0")
        ro_err = qp.get("readout_error")
        if err_01 is not None and err_10 is not None:
            ro_err = (err_01 + err_10) / 2.0
        elif ro_err is None:
            ro_err = err_01 if err_01 is not None else err_10

        avg_2q = None
        if gate_errors_2q.get(qid):
            avg_2q = sum(gate_errors_2q[qid]) / len(gate_errors_2q[qid])
        avg_1q = None
        if gate_errors_1q.get(qid):
            avg_1q = sum(gate_errors_1q[qid]) / len(gate_errors_1q[qid])

        per_qubit[qid] = {
            "t1_us": qp.get("T1"),
            "t2_us": qp.get("T2"),
            "readout_error": ro_err,
            "gate_error_2q": avg_2q,
            "gate_error_1q": avg_1q,
        }

    defaults = _missing_value_defaults(per_qubit.values())
    return {qid: _score_qubit(data, defaults) for qid, data in per_qubit.items()}


def _missing_value_defaults(rows: Iterable[dict[str, float | None]]) -> dict[str, float]:
    """Defaults for fields a qubit does not report, given the rest of the snapshot.

    A missing value takes the fixed default or a value just behind the worst
    any other qubit reports for that field, whichever is worse. That way a
    qubit with no data is never scored ahead of one that was measured.
    """
    rows = list(rows)
    defaults = dict(_MISSING_DEFAULTS)
    for key, fixed in _MISSING_DEFAULTS.items():
        reported = [float(v) for v in (row.get(key) for row in rows) if v is not None]
        if key in ("t1_us", "t2_us"):
            # Shorter is worse. A zero marks a dead qubit, not a typical one.
            alive = [v for v in reported if v > 0.0]
            if alive:
                defaults[key] = min(fixed, min(alive) / _MISSING_MARGIN)
        else:
            defaults[key] = _behind_worst_error(fixed, reported)
    return defaults


def _edge_errors(gate_properties: Iterable[dict[str, Any]]) -> dict[tuple[int, int], float]:
    """Two-qubit gate error per undirected edge: the better of the two directions."""
    edge_err: dict[tuple[int, int], float] = {}
    for gp in gate_properties:
        qubits = gp.get("qubits", [])
        if len(qubits) != 2:
            continue
        err = (gp.get("parameters") or {}).get("gate_error")
        if err is None:
            continue
        a, b = sorted((int(qubits[0]), int(qubits[1])))
        edge_err[(a, b)] = min(edge_err.get((a, b), float("inf")), float(err))
    return edge_err


def _two_qubit_interactions(dag: Any) -> dict[tuple[int, int], int]:
    """Count the two-qubit gates between each pair of virtual qubits in *dag*.

    Barriers and other directives are skipped: they span qubits without
    coupling them, so they place no demand on the layout.
    """
    interactions: dict[tuple[int, int], int] = {}
    for node in dag.op_nodes():
        if getattr(node.op, "_directive", False) or len(node.qargs) != 2:
            continue
        a, b = sorted(dag.find_bit(q).index for q in node.qargs)
        interactions[(a, b)] = interactions.get((a, b), 0) + 1
    return interactions


# Upper bound on the work one layout search does, counted as candidate
# layouts times the qubits and gate pairs scored for each. Every embedding of
# a small circuit fits well inside it on a device of a few hundred qubits.
_VF2_WORK_BUDGET = 2_000_000


def _best_embedding(
    n_virtual: int,
    interactions: dict[tuple[int, int], int],
    coupling: Iterable[Any],
    scores: dict[int, float],
    edge_err: dict[tuple[int, int], float],
) -> list[int] | None:
    """Best-scoring placement of the interaction graph on the coupling map.

    Enumerates the ways the circuit's two-qubit interaction graph fits on the
    device (``rustworkx.vf2_mapping``) and scores each as the sum of its
    qubit scores plus, for every interacting pair, the edge's two-qubit error
    times the number of gates on it. Returns the physical qubit for each
    virtual qubit, or ``None`` when there is nothing to place: no coupling
    map, no two-qubit gates, no embedding, or no rustworkx.

    The search covers every embedding unless there are more than
    ``_VF2_WORK_BUDGET`` allows, in which case it stops there, logs a
    warning, and returns the best one seen.
    """
    try:
        import rustworkx as rx
    except ImportError:
        return None

    # Undirected device edges, each once, in the order the coupling map lists them.
    edges = list(
        dict.fromkeys((min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1]))) for e in coupling)
    )
    if not edges or not interactions:
        return None

    nodes = sorted({q for edge in edges for q in edge})
    node_to_idx = {q: i for i, q in enumerate(nodes)}
    device = rx.PyGraph()
    device.add_nodes_from(nodes)
    for a, b in edges:
        device.add_edge(node_to_idx[a], node_to_idx[b], None)

    circuit_graph = rx.PyGraph()
    circuit_graph.add_nodes_from(list(range(n_virtual)))
    for a, b in interactions:
        circuit_graph.add_edge(a, b, None)

    # An edge the snapshot has no error for is scored behind the worst edge
    # it does report.
    missing_edge = _behind_worst_error(_MISSING_EDGE_ERROR, edge_err.values())

    # rustworkx convention: vf2_mapping(big, small, subgraph=True) yields
    # {big_node_idx: small_node_idx}. The device is "big", the circuit "small".
    try:
        mappings = rx.vf2_mapping(
            device,
            circuit_graph,
            subgraph=True,
            induced=False,
            id_order=False,
        )
    except Exception:
        return None

    max_inspect = max(256, _VF2_WORK_BUDGET // (n_virtual + len(interactions)))
    best_score = float("inf")
    best_layout: list[int] | None = None
    exhausted = True
    for n_inspected, m in enumerate(mappings, start=1):
        if n_inspected > max_inspect:
            exhausted = False
            break
        inv = {circuit_v: device_node_idx for device_node_idx, circuit_v in m.items()}
        phys = [nodes[inv[v]] for v in range(n_virtual)]
        score = sum(scores.get(p, 1.0) for p in phys)
        for (la, lb), count in interactions.items():
            pa, pb = sorted((phys[la], phys[lb]))
            score += edge_err.get((pa, pb), missing_edge) * count
        if score < best_score:
            best_score = score
            best_layout = phys

    if not exhausted:
        logger.warning(
            "calibration layout: stopped after %d candidate placements of a %d-qubit "
            "circuit; the layout is the best of those, not of every placement on the device",
            max_inspect,
            n_virtual,
        )
    return best_layout


def _choose_physical_qubits(
    dag: Any,
    scores: dict[int, float],
    coupling: Iterable[Any],
    edge_err: dict[tuple[int, int], float],
) -> tuple[list[int], bool]:
    """Physical qubit for each virtual qubit of *dag*, and whether it needs no SWAPs.

    Uses :func:`_best_embedding` when the circuit's interaction graph fits on
    the device. Otherwise takes the best-scoring qubits without regard to
    which of them are coupled, staying inside one connected piece of the
    device when it is big enough: a qubit with no couplers cannot be routed
    to. The caller checks that *scores* covers the circuit.

    The flag is ``True`` when the placement can run as it stands: an
    embedding, or any placement of a circuit with no two-qubit gates. It is
    ``False`` for best-scoring qubits chosen one by one for a circuit that
    does have two-qubit gates. Those are scattered over the device, so the
    layout passes do not use them.
    """
    n_virtual = dag.num_qubits()
    coupling = list(coupling)
    interactions = _two_qubit_interactions(dag)
    embedded = _best_embedding(n_virtual, interactions, coupling, scores, edge_err)
    if embedded is not None:
        return embedded, True

    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    connected = _largest_connected_component(coupling)
    if len(connected) >= n_virtual:
        ranked = [(qid, score) for qid, score in ranked if qid in connected]
    return [qid for qid, _ in ranked[:n_virtual]], not interactions


# ═══════════════════════════════════════════════════════════════════════
# QBCalibrationLayout: Qiskit AnalysisPass
# ═══════════════════════════════════════════════════════════════════════


# Set by the calibration layout passes when they placed the circuit.
_PLACED_KEY = "qb_calibration_layout_placed"


def _record_calibration_layout(property_set: Any, layout: Any) -> None:
    """Record a layout the calibration search placed without needing SWAPs.

    Besides the layout itself this marks the search as having found a full
    embedding, in the form Qiskit's preset stages read: they then skip their
    own post-routing re-layout, which would otherwise move the circuit off
    the qubits the calibration chose.
    """
    from qiskit.transpiler.passes.layout.vf2_layout import VF2LayoutStopReason

    property_set["layout"] = layout
    property_set[_PLACED_KEY] = True
    property_set["VF2Layout_stop_reason"] = VF2LayoutStopReason.SOLUTION_FOUND


def calibration_layout_stage(layout_pass: Any, coupling_map: Any, fallback: Any = None) -> Any:
    """Build a complete Qiskit layout stage around *layout_pass*.

    A layout stage has to do more than choose qubits: it must also widen the
    circuit with ancillas and rewrite it onto physical qubits. Setting
    ``property_set["layout"]`` before Qiskit's own stage does not work,
    because that stage starts by clearing it, and setting it after does not
    work either, because the circuit has already been rewritten. So the whole
    stage is replaced. In order:

    1. *layout_pass* looks for a placement of the circuit on coupled qubits.
    2. If it found one:
       :class:`~qiskit.transpiler.passes.FullAncillaAllocation`,
       :class:`~qiskit.transpiler.passes.EnlargeWithAncilla` and
       :class:`~qiskit.transpiler.passes.ApplyLayout`.
    3. If it did not, because the circuit cannot be placed without SWAPs or
       the calibration does not cover it, *fallback* runs in its place. Pass
       the layout stage of the preset pass manager being modified, so such
       a circuit is laid out exactly as Qiskit would lay it out. With no
       *fallback* a trivial layout is used.

    *coupling_map* is a ``CouplingMap`` or a ``Target``.
    """
    from qiskit.passmanager import ConditionalController
    from qiskit.transpiler import PassManager as QiskitPM
    from qiskit.transpiler.passes import (
        ApplyLayout,
        EnlargeWithAncilla,
        FullAncillaAllocation,
        TrivialLayout,
    )

    def _placed(property_set: Any) -> bool:
        return bool(property_set[_PLACED_KEY])

    def _not_placed(property_set: Any) -> bool:
        return not property_set[_PLACED_KEY]

    def embed() -> list[Any]:
        return [FullAncillaAllocation(coupling_map), EnlargeWithAncilla(), ApplyLayout()]

    if fallback is not None:
        fallback_tasks: Any = fallback.to_flow_controller()
    else:
        fallback_tasks = [TrivialLayout(coupling_map), *embed()]

    return QiskitPM(
        [
            layout_pass,
            ConditionalController(embed(), condition=_placed),
            ConditionalController(fallback_tasks, condition=_not_placed),
        ]
    )


def _largest_connected_component(edges: list[Any]) -> set[int]:
    """Qubits of the largest connected piece of an edge list (empty if no edges)."""
    neighbours: dict[int, set[int]] = {}
    for edge in edges:
        a, b = int(edge[0]), int(edge[1])
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)

    best: set[int] = set()
    seen: set[int] = set()
    for start in neighbours:
        if start in seen:
            continue
        component = {start}
        frontier = [start]
        while frontier:
            for nxt in neighbours[frontier.pop()]:
                if nxt not in component:
                    component.add(nxt)
                    frontier.append(nxt)
        seen |= component
        if len(component) > len(best):
            best = component
    return best


class QBCalibrationLayout(AnalysisPass):
    """Calibration-aware layout pass for Qiskit.

    Scores every physical qubit using combined T1/T2/readout/gate-error
    metrics from a QubitBoost calibration snapshot, then maps virtual
    qubits to the best physical qubits.

    Parameters
    ----------
    calibration_data:
        Either a parsed calibration dict (matching the QubitBoost
        ``calibration_hub`` JSON schema) or a filesystem path to one.
    """

    def __init__(self, calibration_data: dict | str | Path) -> None:
        super().__init__()
        self._cal_data = _load_calibration_dict(calibration_data)
        self._scores = _build_qubit_scores(self._cal_data)

    def run(self, dag: Any) -> None:
        """Set ``property_set["layout"]`` to a calibration-optimal mapping.

        v0.5.1: connectivity-aware. Extracts the circuit's 2q interaction
        graph from the DAG, then uses ``rustworkx.vf2_mapping`` to enumerate
        candidate subgraph isomorphisms onto the device coupling map. Each
        candidate is scored as ``sum(per-qubit scores) + sum(per-edge gate
        errors weighted by interaction count)``; lowest-scoring layout wins.
        Falls back to topology-blind top-N selection if VF2 finds nothing
        (e.g. circuit interaction graph isn't a subgraph of the device
        coupling map, or rustworkx is unavailable).

        v0.5.0 used a topology-blind selector that picked the N best-scoring
        qubits regardless of connectivity. On dense-2q circuits (UCCSD, HEA)
        this often picked qubits scattered across the chip, forcing the
        downstream router to insert many SWAPs and crashing the post-routing
        fidelity. v0.5.1 closes that gap.
        """
        n_virtual = dag.num_qubits()

        if not self._scores:
            logger.warning("QBCalibrationLayout: no qubit scores available, skipping layout")
            return

        if len(self._scores) < n_virtual:
            logger.warning(
                "QBCalibrationLayout: circuit needs %d qubits but calibration "
                "only covers %d: skipping layout",
                n_virtual,
                len(self._scores),
            )
            return

        coupling = self._cal_data.get("coupling_map") or []
        edge_err = _edge_errors(self._cal_data.get("gate_properties", []))
        layout_phys, embedded = _choose_physical_qubits(dag, self._scores, coupling, edge_err)
        if not embedded:
            # The best qubits one by one are scattered over the device, and
            # bringing them together costs far more in SWAPs than their
            # calibration saves. Set nothing and let the stage fall back.
            logger.info(
                "QBCalibrationLayout: the circuit cannot be placed on coupled qubits "
                "without SWAPs; leaving the layout to the fallback"
            )
            return
        logger.info("QBCalibrationLayout: VF2 calibration-aware layout: %s", layout_phys)

        layout_dict = {v_qubit: layout_phys[v_idx] for v_idx, v_qubit in enumerate(dag.qubits)}
        _record_calibration_layout(self.property_set, Layout(layout_dict))

    def _vf2_calibration_aware(self, dag: Any, n_virtual: int) -> list[int] | None:
        """VF2-based connectivity-aware layout selection. Returns None on failure."""
        return _best_embedding(
            n_virtual,
            _two_qubit_interactions(dag),
            self._cal_data.get("coupling_map") or [],
            self._scores,
            _edge_errors(self._cal_data.get("gate_properties", [])),
        )


# ═══════════════════════════════════════════════════════════════════════
# QBCalibrationLayoutPlugin: Qiskit transpiler-stage plugin
# ═══════════════════════════════════════════════════════════════════════


class QBCalibrationLayoutPlugin:
    """Qiskit transpiler stage plugin for calibration-aware layout.

    Registered in ``pyproject.toml`` under
    ``[project.entry-points."qiskit.transpiler.layout"]`` as
    ``qb_calibration``.  Invoke via::

        pm = generate_preset_pass_manager(
            optimization_level=2,
            backend=backend,
            layout_method="qb_calibration",
        )

    At plugin-invoke time the calibration snapshot is loaded from the
    ``QB_CALIBRATION_PATH`` environment variable.  If the variable is
    unset, the plugin returns an empty ``PassManager`` (passthrough),
    which lets the preset pass manager fall through to its default
    layout finder.
    """

    def pass_manager(
        self,
        pass_manager_config: Any,  # qiskit.transpiler.PassManagerConfig
        optimization_level: int | None = None,
    ) -> Any:
        """Return a ``PassManager`` implementing the full layout stage.

        A layout-stage plugin must replace Qiskit's entire default layout
        stage, which finds a layout AND dilates the circuit with ancillas
        so that subsequent routing/translation passes have the correct
        number of physical qubits.  This plugin runs, in order:

        1. :class:`QBCalibrationLayout`: set ``property_set["layout"]``
           from calibration-aware scoring.  Falls back to
           :class:`~qiskit.transpiler.passes.TrivialLayout` if
           ``QB_CALIBRATION_PATH`` is not set, or if the calibration does
           not cover the circuit.
        2. :class:`~qiskit.transpiler.passes.FullAncillaAllocation` -
           reserve physical qubits not touched by the layout.
        3. :class:`~qiskit.transpiler.passes.EnlargeWithAncilla` -
           extend the circuit with those ancillas.
        4. :class:`~qiskit.transpiler.passes.ApplyLayout`: rewrite
           the DAG onto physical qubits.
        """
        import os

        from qiskit.transpiler import PassManager as QiskitPM
        from qiskit.transpiler.passes import (
            ApplyLayout,
            EnlargeWithAncilla,
            FullAncillaAllocation,
            TrivialLayout,
        )

        coupling_map = pass_manager_config.coupling_map
        cal_path = os.environ.get("QB_CALIBRATION_PATH")

        if cal_path:
            layout_pass: Any = QBCalibrationLayout(cal_path)
        else:
            # Passthrough: behave like the default trivial layout so the
            # stage still produces a valid ancilla-dilated circuit when
            # no calibration is available.
            layout_pass = TrivialLayout(coupling_map)

        if coupling_map is None:
            return QiskitPM([layout_pass])
        if not cal_path:
            # No calibration: the trivial layout above, then the usual embedding.
            return QiskitPM(
                [
                    layout_pass,
                    FullAncillaAllocation(coupling_map),
                    EnlargeWithAncilla(),
                    ApplyLayout(),
                ]
            )
        return calibration_layout_stage(layout_pass, coupling_map)


class QBTranspilerPlugin(QBCalibrationLayoutPlugin):
    """Deprecated alias kept for backward compatibility.

    .. deprecated:: 0.3.0
        Use :class:`QBCalibrationLayoutPlugin` with
        ``generate_preset_pass_manager(layout_method="qb_calibration")``
        and ``QB_CALIBRATION_PATH`` env var, or call :func:`qb_transpile`
        directly.  ``QBTranspilerPlugin.get_pass_manager()`` will be
        removed in 0.4.0.
    """

    def get_pass_manager(
        self,
        *,
        calibration_data: dict | str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        """Return a ``PassManager`` with calibration-aware layout (legacy API)."""
        warnings.warn(
            "QBTranspilerPlugin.get_pass_manager() is deprecated; use "
            "generate_preset_pass_manager(layout_method='qb_calibration') "
            "with QB_CALIBRATION_PATH set, or call qb_transpile() directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        from qiskit.transpiler import PassManager as QiskitPM

        if calibration_data is not None:
            return QiskitPM([QBCalibrationLayout(calibration_data)])
        return QiskitPM()


# ═══════════════════════════════════════════════════════════════════════
# Convenience function
# ═══════════════════════════════════════════════════════════════════════


def qb_transpile(
    circuit: QuantumCircuit,
    backend: object | None = None,
    calibration_path: str | Path | None = None,
    calibration_data: dict | None = None,
    calibration_provider: object | None = None,
    optimization_level: int = 2,
    n_seeds: int = 1,
    return_candidates: bool = False,
) -> QuantumCircuit | tuple[QuantumCircuit, list[dict[str, Any]]]:
    """Transpile a Qiskit circuit with calibration-aware layout.

    This is the easiest way to use qb-compiler from Qiskit.  It builds a
    :func:`~qiskit.compiler.transpile`-compatible pass manager with
    :class:`QBCalibrationLayout` inserted as the layout stage.

    Parameters
    ----------
    circuit:
        The Qiskit ``QuantumCircuit`` to transpile.
    backend:
        Either a string backend name (e.g. ``"ibm_fez"``) registered in
        :data:`BACKEND_CONFIGS`, or a Qiskit ``BackendV1`` / ``BackendV2``
        instance. The object path reads ``basis_gates`` and
        ``coupling_map`` from the live backend at runtime via
        ``.configuration()`` / ``.target``, so the registry can't go
        stale on the real device (added in v0.5.2 after a registry
        basis-gate staleness incident).
    calibration_path:
        Path to a QubitBoost ``calibration_hub`` JSON file.
    calibration_data:
        Pre-parsed calibration dict (alternative to *calibration_path*).
    calibration_provider:
        v0.5+. A :class:`~qb_compiler.calibration.provider.CalibrationProvider`
        instance (typically a
        :class:`~qb_compiler.calibration.live_provider.LiveCalibrationProvider`).
        Takes precedence over *calibration_path* / *calibration_data* if
        provided. Use this when you want fresh-fetched calibration data
        from :mod:`qubitboost_sdk.calibration.CalibrationHub` rather than
        a static fixture file.
    optimization_level:
        Qiskit optimization level (0-3).  Default is 2.
    n_seeds:
        When greater than 1, the pipeline is run once per transpiler seed
        and the candidate with the best score is returned: scored by the
        calibration-aware fidelity estimate when calibration data is
        available, else by fewest two-qubit gates.  Deletes seed-to-seed
        variance for the cost of N transpiles; the estimate carries the
        validated typical-error band documented in
        :mod:`qb_compiler.viability`.
    return_candidates:
        When True, returns ``(best_circuit, candidates)`` where candidates
        is a per-seed list of ``{"seed", "two_q", "depth", "score"}``
        dicts (the evidence trail for a compilation receipt).

    Returns
    -------
    QuantumCircuit or (QuantumCircuit, list of dict)
        The transpiled circuit; with ``return_candidates=True`` a tuple of the
        best circuit and the per-seed candidate evidence (a single
        ``{"fallback": True}`` entry when the custom pipeline degraded).
    """
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    # Resolve backend first so the calibration provider gets the right name.
    basis_gates, backend_coupling, backend_name = _resolve_backend(backend)
    # Checked here, outside the fallback below: the fallback would hit the
    # same wall and report it as a Qiskit internals error.
    _require_qiskit_basis(basis_gates, backend_name)

    # Resolve calibration. Provider takes precedence; we materialise its
    # snapshot to a dict so the existing QBCalibrationLayout pass (which
    # consumes a dict, not a provider) can be reused unchanged.
    cal_dict: dict | None = None
    if calibration_provider is not None:
        cal_dict = _provider_to_dict(calibration_provider, backend_name)
    elif calibration_path is not None:
        cal_dict = _load_calibration_dict(calibration_path)
    elif calibration_data is not None:
        cal_dict = calibration_data

    # Prefer the calibration snapshot's coupling_map when present (live and
    # window-matched), else whatever the backend object reported, else None.
    # A snapshot with no edges says nothing about topology, so it does not
    # replace what the backend reported.
    coupling_map = backend_coupling
    if cal_dict and cal_dict.get("coupling_map"):
        edges = cal_dict["coupling_map"]
        coupling_map = CouplingMap(couplinglist=edges)

    use_calibration_layout = cal_dict is not None and coupling_map is not None
    preset_kwargs: dict[str, Any] = {}

    try:
        pm = generate_preset_pass_manager(
            optimization_level=optimization_level,
            basis_gates=basis_gates,
            coupling_map=coupling_map,
            **preset_kwargs,
        )

        # Use the calibration-aware layout when there is calibration data and
        # a topology to lay out on. The whole layout stage is replaced; see
        # calibration_layout_stage for why seeding or appending does not work.
        if use_calibration_layout:
            assert cal_dict is not None
            pm.layout = calibration_layout_stage(
                QBCalibrationLayout(cal_dict), coupling_map, fallback=pm.layout
            )

        def _score(tc: QuantumCircuit) -> tuple[float, dict[str, Any]]:
            two_q = sum(
                1
                for inst in tc.data
                if len(inst.qubits) == 2
                and inst.operation.name not in ("barrier", "measure", "reset")
            )
            entry: dict[str, Any] = {"two_q": two_q, "depth": tc.depth()}
            if cal_dict is not None:
                try:
                    from qb_compiler.calibration.models.backend_properties import (
                        BackendProperties,
                    )
                    from qb_compiler.viability import _estimate_routed_fidelity

                    props = BackendProperties.from_qubitboost_dict(cal_dict)
                    fid = _estimate_routed_fidelity(tc, props, 0.005, 0.01)
                    entry["score"] = fid
                    return fid, entry
                except Exception:  # estimator unavailable: fall through to 2q count
                    pass
            entry["score"] = -float(two_q)
            return -float(two_q), entry

        if n_seeds <= 1:
            result = pm.run(circuit)
            if return_candidates:
                _, entry = _score(result)
                entry["seed"] = None
                return result, [entry]
            return result

        best: QuantumCircuit | None = None
        best_score = -float("inf")
        candidates: list[dict[str, Any]] = []
        for seed in range(n_seeds):
            pm_seed = generate_preset_pass_manager(
                optimization_level=optimization_level,
                basis_gates=basis_gates,
                coupling_map=coupling_map,
                seed_transpiler=seed,
                **preset_kwargs,
            )
            if use_calibration_layout:
                assert cal_dict is not None
                pm_seed.layout = calibration_layout_stage(
                    QBCalibrationLayout(cal_dict), coupling_map, fallback=pm_seed.layout
                )
            tc = pm_seed.run(circuit)
            score, entry = _score(tc)
            entry["seed"] = seed
            candidates.append(entry)
            if score > best_score:
                best_score, best = score, tc
        assert best is not None
        if return_candidates:
            return best, candidates
        return best

    except Exception as exc:
        # Graceful fallback: if anything goes wrong with the custom pipeline,
        # fall back to standard Qiskit transpile
        warnings.warn(
            f"qb_transpile: custom pipeline failed ({exc}), "
            f"falling back to standard qiskit.transpile",
            RuntimeWarning,
            stacklevel=2,
        )
        from qiskit.compiler import transpile

        kwargs: dict[str, Any] = {"optimization_level": optimization_level}
        if basis_gates is not None:
            kwargs["basis_gates"] = basis_gates
        if coupling_map is not None:
            kwargs["coupling_map"] = coupling_map
        fallback_circuit = transpile(circuit, **kwargs)
        if return_candidates:
            return fallback_circuit, [{"seed": None, "fallback": True, "score": None}]
        return fallback_circuit
