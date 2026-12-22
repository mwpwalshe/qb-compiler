"""Strategies must price a job as the package prices it, and read real errors.

Before 0.14.1:

* ``budget_aware`` compared the budget with shots times the per-shot price
  and left out the flat per-task fee (0.30 USD on Amazon Braket), so it
  accepted jobs that ``VendorPricing.job_cost`` puts over the budget;
* ``fidelity_optimal`` took a two-qubit error for real only when it was under
  1.9%, so on a ``cx`` or ``ecr`` device a 50% edge and a 2.1% edge both got
  the default weight.
"""

from __future__ import annotations

import math

import pytest

from qb_compiler.calibration.models.backend_properties import BackendProperties
from qb_compiler.calibration.static_provider import StaticCalibrationProvider
from qb_compiler.config import CompilerConfig
from qb_compiler.cost.pricing import get_pricing
from qb_compiler.exceptions import BudgetExceededError
from qb_compiler.noise.empirical_model import EmpiricalNoiseModel
from qb_compiler.strategies import get_strategy
from qb_compiler.strategies.fidelity_optimal import _compute_edge_weights

pytestmark = pytest.mark.filterwarnings("ignore")


def _job_cost(backend: str, shots: int) -> float:
    pricing = get_pricing(backend)
    assert pricing is not None
    return pricing.job_cost(shots)


# ── budget_aware ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("backend", "budget"),
    [
        ("iqm_garnet", 1.00),
        ("rigetti_ankaa", 1.00),
        ("ionq_forte", 5.00),
        ("ionq_aria", 10.00),
        ("ibm_fez", 0.05),
    ],
)
def test_accepted_shots_cost_no_more_than_the_budget(backend: str, budget: float) -> None:
    strategy = get_strategy("budget_aware", budget_usd=budget, shots=1024)
    strategy.build_pass_manager(CompilerConfig(backend=backend))
    shots = strategy.effective_shots
    assert 1 <= shots < 1024
    assert _job_cost(backend, shots) <= budget + 1e-9
    # And it is the most the budget buys: one more shot goes over.
    assert _job_cost(backend, shots + 1) > budget


def test_shots_that_fit_only_without_the_task_fee_are_reduced() -> None:
    """1024 shots on Ankaa are 0.92 USD in shots and 1.22 USD with the fee."""
    strategy = get_strategy("budget_aware", budget_usd=1.00, shots=1024)
    strategy.build_pass_manager(CompilerConfig(backend="rigetti_ankaa"))
    assert strategy.effective_shots == 777


def test_a_budget_under_the_task_fee_is_refused() -> None:
    """0.10 USD buys 68 shots at Garnet's per-shot price, but not the 0.30 fee."""
    strategy = get_strategy("budget_aware", budget_usd=0.10, shots=1024)
    with pytest.raises(BudgetExceededError) as excinfo:
        strategy.build_pass_manager(CompilerConfig(backend="iqm_garnet"))
    assert excinfo.value.shots == 1
    assert excinfo.value.estimated_usd == pytest.approx(_job_cost("iqm_garnet", 1))


def test_a_job_that_fits_with_the_fee_keeps_its_shots() -> None:
    strategy = get_strategy("budget_aware", budget_usd=100.0, shots=1024)
    strategy.build_pass_manager(CompilerConfig(backend="ionq_forte"))
    assert strategy.effective_shots == 1024
    assert _job_cost("ionq_forte", 1024) <= 100.0


def test_the_budget_pass_reports_the_reduced_shots() -> None:
    strategy = get_strategy("budget_aware", budget_usd=10.0, shots=1000)
    pm = strategy.build_pass_manager(CompilerConfig(backend="ionq_aria"))
    options = next(p for p in pm if p.name == "budget_constraint").options
    assert options["effective_shots"] == strategy.effective_shots == 323


# ── fidelity_optimal edge weights ────────────────────────────────────


def _noise_model(gates: list[dict]) -> EmpiricalNoiseModel:
    cal = {
        "backend_name": "three_qubit_line",
        "n_qubits": 3,
        "timestamp": "2026-12-22T00:00:00Z",
        "basis_gates": sorted({g["gate"] for g in gates}),
        "coupling_map": [[0, 1], [1, 2]],
        "qubit_properties": [
            {"qubit": q, "T1": 100.0, "T2": 100.0, "readout_error": 0.01} for q in range(3)
        ],
        "gate_properties": gates,
    }
    provider = StaticCalibrationProvider(BackendProperties.from_qubitboost_dict(cal))
    return EmpiricalNoiseModel.from_calibration(provider)


def _gate(name: str, a: int, b: int, error: float) -> dict:
    return {"gate": name, "qubits": [a, b], "parameters": {"gate_error": error, "gate_length": 300}}


@pytest.mark.parametrize("gate", ["cz", "cx", "ecr", "rzz", "ms"])
def test_a_fifty_percent_edge_weighs_more_than_a_two_percent_edge(gate: str) -> None:
    model = _noise_model([_gate(gate, 0, 1, 0.5), _gate(gate, 1, 2, 0.021)])
    weights = _compute_edge_weights([(0, 1), (1, 2)], model)
    assert weights[(0, 1)] == pytest.approx(-math.log(0.5))
    assert weights[(1, 2)] == pytest.approx(-math.log(1 - 0.021))


def test_edge_weights_reach_the_routing_pass_of_the_strategy() -> None:
    model = _noise_model([_gate("ecr", 0, 1, 0.5), _gate("ecr", 1, 2, 0.021)])
    cal_provider = None
    pm = get_strategy("fidelity_optimal").build_pass_manager(
        CompilerConfig(coupling_map=[(0, 1), (1, 2)]), cal_provider, model
    )
    weights = next(p for p in pm if p.name == "swap_routing").options["edge_weights"]
    assert weights[(0, 1)] > weights[(1, 2)]


def test_an_edge_with_two_calibrated_gates_takes_the_better_one() -> None:
    model = _noise_model([_gate("cz", 0, 1, 0.5), _gate("cx", 0, 1, 0.03)])
    weights = _compute_edge_weights([(0, 1)], model)
    assert weights[(0, 1)] == pytest.approx(-math.log(1 - 0.03))


def test_an_edge_with_no_data_gets_the_noise_model_default() -> None:
    model = _noise_model([_gate("cz", 0, 1, 0.004)])
    weights = _compute_edge_weights([(0, 1), (1, 2)], model)
    assert weights[(0, 1)] == pytest.approx(-math.log(1 - 0.004))
    assert weights[(1, 2)] == pytest.approx(-math.log(1 - model.gate_error("cz", (1, 2))))
    assert weights[(1, 2)] > weights[(0, 1)]
