"""A measured single-qubit error above the default must not be ignored.

``EmpiricalNoiseModel`` started from its 0.5% default and took the minimum,
so a qubit whose gate was measured at 40% error scored as 0.5% and could be
ranked first.
"""

from __future__ import annotations

from qb_compiler.calibration.models.coupling_properties import GateProperties
from qb_compiler.calibration.models.qubit_properties import QubitProperties
from qb_compiler.noise.empirical_model import EmpiricalNoiseModel


def _model(sx_errors: dict[int, float | None]) -> EmpiricalNoiseModel:
    qubits = {
        q: QubitProperties(qubit_id=q, t1_us=100.0, t2_us=80.0, readout_error=0.01)
        for q in sx_errors
    }
    gates = {
        ("sx", (q,)): GateProperties(gate_type="sx", qubits=(q,), error_rate=err)
        for q, err in sx_errors.items()
        if err is not None
    }
    return EmpiricalNoiseModel(qubits, gates)


def test_a_qubit_with_a_forty_percent_gate_scores_worse_than_a_good_one() -> None:
    model = _model({0: 0.40, 1: 0.001})

    assert model.qubit_error(0) > model.qubit_error(1)
    assert model.qubit_error(0) > 0.40


def test_a_qubit_with_no_measured_gate_still_uses_the_default() -> None:
    measured, unmeasured = _model({0: 0.005}), _model({0: None})

    assert measured.qubit_error(0) == unmeasured.qubit_error(0)
