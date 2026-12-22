"""Backend names whose native gates Qiskit does not know must fail clearly.

Before 0.14.1 ``passmanager("ionq_aria")``, ``qb_transpile(qc, "ionq_aria")``
and ``QBPassManager.from_backend("ionq_aria")`` (and the IQM and Quantinuum
names) died inside Qiskit with "Providing non-standard gates (gpi2) through
the basis_gates argument is not allowed", which names neither the backend
nor a way out. ``qb_transpile`` reported it twice over, because its fallback
hit the same wall.
"""

from __future__ import annotations

import warnings

import pytest
from qiskit import QuantumCircuit

from qb_compiler import passmanager
from qb_compiler.config import BACKEND_CONFIGS
from qb_compiler.exceptions import BackendNotSupportedError
from qb_compiler.qiskit_plugin import QBPassManager, QiskitBasisNotSupportedError, qb_transpile

NON_QISKIT = ["ionq_aria", "ionq_forte", "iqm_garnet", "iqm_emerald", "quantinuum_h2"]
QISKIT = ["ibm_fez", "ibm_torino", "ibm_marrakesh", "rigetti_ankaa"]

ENTRY_POINTS = {
    "passmanager": lambda name, qc: passmanager(name).run(qc),
    "qb_transpile": lambda name, qc: qb_transpile(qc, name),
    "QBPassManager.from_backend": lambda name, qc: QBPassManager.from_backend(name).run(qc),
}


def _bell() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def test_the_two_lists_cover_every_registered_backend() -> None:
    assert sorted(NON_QISKIT + QISKIT) == sorted(BACKEND_CONFIGS)


@pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
@pytest.mark.parametrize("name", NON_QISKIT)
def test_non_qiskit_backend_name_raises_one_clear_error(name: str, entry: str) -> None:
    with warnings.catch_warnings():
        # No "falling back to standard qiskit.transpile" warning on the way.
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(QiskitBasisNotSupportedError) as excinfo:
            ENTRY_POINTS[entry](name, _bell())

    err = excinfo.value
    message = str(err)
    assert f"Backend '{name}'" in message
    assert "not supported through the Qiskit entry points" in message
    assert "passmanager(backend_or_target)" in message
    # It names the offending gates and the backend names that do work.
    assert err.non_standard
    assert all(gate in message for gate in err.non_standard)
    assert err.available == sorted(QISKIT)
    assert err.backend == name


def test_the_error_is_both_a_backend_error_and_a_value_error() -> None:
    """Qiskit raised ValueError for this input; code that caught that still does."""
    with pytest.raises(ValueError):
        passmanager("iqm_garnet")
    with pytest.raises(BackendNotSupportedError):
        passmanager("iqm_garnet")


@pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
@pytest.mark.parametrize("name", QISKIT)
def test_qiskit_backend_name_still_compiles_to_its_own_basis(name: str, entry: str) -> None:
    out = ENTRY_POINTS[entry](name, _bell())
    assert set(out.count_ops()) <= set(BACKEND_CONFIGS[name].basis_gates) | {"measure"}


def test_backend_object_with_non_standard_gates_is_rejected_by_qb_transpile() -> None:
    class Stub:
        name = "vendor_device"
        basis_gates = ("prx", "cz")

    with pytest.raises(QiskitBasisNotSupportedError, match="prx"):
        qb_transpile(_bell(), Stub())


def test_explicit_non_standard_basis_is_rejected_by_qbpassmanager() -> None:
    with pytest.raises(QiskitBasisNotSupportedError, match="gpi2"):
        QBPassManager(basis_gates=["gpi", "gpi2", "ms"])
