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

if TYPE_CHECKING:
    from qiskit.circuit import QuantumCircuit

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Qubit scoring
# ═══════════════════════════════════════════════════════════════════════


def _score_qubit(qubit_data: dict[str, Any]) -> float:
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

    Missing values fall through to pessimistic defaults so qubits with
    incomplete calibration are deprioritised. Backward-compatible with the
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

    t1 = qubit_data.get("t1_us") or 50.0
    t2 = qubit_data.get("t2_us") or 25.0
    readout_err = qubit_data.get("readout_error") or 0.05

    # Backward compat: if caller passes legacy "gate_error" (single track,
    # v0.5.0 interface), treat it as a 2-qubit signal because that's what the
    # v0.4 fixture path supplied.
    err_2q = qubit_data.get("gate_error_2q")
    err_1q = qubit_data.get("gate_error_1q")
    if err_2q is None and "gate_error" in qubit_data:
        err_2q = qubit_data.get("gate_error")
    if err_2q is None:
        err_2q = 0.01
    if err_1q is None:
        err_1q = 0.001

    # Normalise T1/T2 into error-like quantities (larger T → smaller contribution)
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

    scores: dict[int, float] = {}
    for qp in qubit_props:
        qid = qp["qubit"]
        err_01 = qp.get("readout_error_0to1")
        err_10 = qp.get("readout_error_1to0")
        if err_01 is not None and err_10 is not None:
            ro_err = (err_01 + err_10) / 2.0
        else:
            ro_err = err_01 or err_10 or qp.get("readout_error") or None

        avg_2q = None
        if gate_errors_2q.get(qid):
            avg_2q = sum(gate_errors_2q[qid]) / len(gate_errors_2q[qid])
        avg_1q = None
        if gate_errors_1q.get(qid):
            avg_1q = sum(gate_errors_1q[qid]) / len(gate_errors_1q[qid])

        scores[qid] = _score_qubit(
            {
                "t1_us": qp.get("T1"),
                "t2_us": qp.get("T2"),
                "readout_error": ro_err,
                "gate_error_2q": avg_2q,
                "gate_error_1q": avg_1q,
            }
        )
    return scores


# ═══════════════════════════════════════════════════════════════════════
# QBCalibrationLayout: Qiskit AnalysisPass
# ═══════════════════════════════════════════════════════════════════════


def calibration_layout_stage(layout_pass: Any, coupling_map: Any) -> Any:
    """Build a complete Qiskit layout stage around *layout_pass*.

    A layout stage has to do more than choose qubits: it must also widen the
    circuit with ancillas and rewrite it onto physical qubits. Setting
    ``property_set["layout"]`` before Qiskit's own stage does not work,
    because that stage starts by clearing it, and setting it after does not
    work either, because the circuit has already been rewritten. So the whole
    stage is replaced. In order:

    1. *layout_pass* sets ``property_set["layout"]``.
    2. :class:`~qiskit.transpiler.passes.TrivialLayout`, only when the pass
       above set nothing (calibration missing or too small for the circuit).
    3. :class:`~qiskit.transpiler.passes.FullAncillaAllocation`,
       :class:`~qiskit.transpiler.passes.EnlargeWithAncilla` and
       :class:`~qiskit.transpiler.passes.ApplyLayout`.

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

    def _no_layout_set(property_set: Any) -> bool:
        return property_set["layout"] is None

    return QiskitPM(
        [
            layout_pass,
            ConditionalController([TrivialLayout(coupling_map)], condition=_no_layout_set),
            FullAncillaAllocation(coupling_map),
            EnlargeWithAncilla(),
            ApplyLayout(),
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

        # Try connectivity-aware VF2 search. Falls through to topology-blind
        # selection on any failure (missing rustworkx, no isomorphism, etc.).
        layout_phys = self._vf2_calibration_aware(dag, n_virtual)
        if layout_phys is None:
            ranked = sorted(self._scores.items(), key=lambda kv: kv[1])
            # Stay inside one connected piece of the device when it is big
            # enough: a qubit with no couplers cannot be routed to.
            connected = _largest_connected_component(self._cal_data.get("coupling_map") or [])
            if len(connected) >= n_virtual:
                ranked = [(qid, score) for qid, score in ranked if qid in connected]
            layout_phys = [qid for qid, _ in ranked[:n_virtual]]
            logger.info(
                "QBCalibrationLayout: VF2 didn't find an isomorphism: falling "
                "back to topology-blind top-%d. Layout: %s",
                n_virtual,
                layout_phys,
            )
        else:
            logger.info(
                "QBCalibrationLayout: VF2 calibration-aware layout: %s",
                layout_phys,
            )

        layout_dict = {v_qubit: layout_phys[v_idx] for v_idx, v_qubit in enumerate(dag.qubits)}
        self.property_set["layout"] = Layout(layout_dict)

    def _vf2_calibration_aware(self, dag: Any, n_virtual: int) -> list[int] | None:
        """VF2-based connectivity-aware layout selection. Returns None on failure."""
        try:
            import rustworkx as rx
        except ImportError:
            return None

        coupling = self._cal_data.get("coupling_map") or []
        if not coupling:
            return None

        # Build per-edge 2q gate error map (best across both directions)
        edge_err: dict[tuple[int, int], float] = {}
        for gp in self._cal_data.get("gate_properties", []):
            qubits = gp.get("qubits", [])
            if len(qubits) != 2:
                continue
            err = (gp.get("parameters") or {}).get("gate_error")
            if err is None:
                continue
            a, b = sorted((int(qubits[0]), int(qubits[1])))
            cur = edge_err.get((a, b), float("inf"))
            edge_err[(a, b)] = min(cur, float(err))

        # Build the device coupling graph (rustworkx undirected)
        nodes = sorted({int(q) for edge in coupling for q in edge})
        node_to_idx = {q: i for i, q in enumerate(nodes)}
        device = rx.PyGraph()
        device.add_nodes_from(nodes)
        seen_edges: set[tuple[int, int]] = set()
        for edge in coupling:
            a, b = int(edge[0]), int(edge[1])
            key = (min(a, b), max(a, b))
            if key in seen_edges:
                continue
            seen_edges.add(key)
            device.add_edge(node_to_idx[a], node_to_idx[b], None)

        # Build the circuit's 2q interaction graph from the DAG
        interactions: dict[tuple[int, int], int] = {}
        for node in dag.op_nodes():
            qubits = [dag.find_bit(q).index for q in node.qargs]
            if len(qubits) == 2:
                a, b = sorted(qubits)
                interactions[(a, b)] = interactions.get((a, b), 0) + 1

        circuit_graph = rx.PyGraph()
        circuit_nodes = list(range(n_virtual))
        circuit_graph.add_nodes_from(circuit_nodes)
        for (a, b), _ in interactions.items():
            circuit_graph.add_edge(a, b, None)

        # If circuit has no 2q interactions, fall through to topology-blind
        # (no connectivity constraint to satisfy)
        if circuit_graph.num_edges() == 0:
            return None

        # Enumerate VF2 isomorphisms (subgraph isomorphism, undirected).
        # rustworkx convention: vf2_mapping(big, small, subgraph=True) returns
        # mappings {big_node_idx: small_node_idx}. We want to find circuit_graph
        # as a subgraph of device, so device is "big", circuit is "small".
        # Limit work; we want the best of a reasonable number of candidates.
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

        best_score = float("inf")
        best_layout: list[int] | None = None
        max_inspect = 256  # bound runtime
        for n_inspected, m in enumerate(mappings, start=1):
            # m: dict[device_node_idx -> circuit_node_idx]. Invert to
            # circuit_node_idx -> physical qubit (via the nodes lookup).
            inv = {circuit_v: device_node_idx for device_node_idx, circuit_v in m.items()}
            phys = [nodes[inv[v]] for v in range(n_virtual)]
            # Per-qubit score sum
            score = sum(self._scores.get(p, 1.0) for p in phys)
            # Per-edge score
            for (la, lb), count in interactions.items():
                pa, pb = sorted((phys[la], phys[lb]))
                edge_e = edge_err.get((pa, pb))
                if edge_e is None:
                    score += 0.01 * count  # penalty for missing edge data
                else:
                    score += edge_e * count
            if score < best_score:
                best_score = score
                best_layout = phys
            if n_inspected >= max_inspect:
                break

        return best_layout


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
        from qiskit.transpiler.passes import TrivialLayout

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
    # Naming a layout method tells Qiskit the layout is chosen on purpose, so
    # it does not add its own post-routing re-layout, which would move the
    # circuit off the qubits the calibration picked. The stage itself is
    # replaced below.
    preset_kwargs: dict[str, Any] = {"layout_method": "trivial"} if use_calibration_layout else {}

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
            pm.layout = calibration_layout_stage(QBCalibrationLayout(cal_dict), coupling_map)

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
                    QBCalibrationLayout(cal_dict), coupling_map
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
