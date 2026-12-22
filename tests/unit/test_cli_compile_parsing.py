"""``qbc compile`` must read a file the way every other command does.

Before 0.14.1 it had a parser of its own that ignored register names, dropped
angles written as expressions, and skipped register-wide statements and any
second statement on a line. The numbers it printed then described a
different circuit. Each pair below is one circuit written two ways.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from click.testing import CliRunner

from qb_compiler.cli.main import cli

if TYPE_CHECKING:
    from pathlib import Path

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'

PAIRS = {
    "two_registers": (
        "qreg q[2];\nh q[0];\ncx q[0],q[1];\nh q[1];",
        "qreg a[1];\nqreg b[1];\nh a[0];\ncx a[0],b[0];\nh b[0];",
    ),
    "register_wide": (
        "qreg q[2];\nh q[0];\nh q[1];\ncx q[0],q[1];\nt q[0];",
        "qreg q[2];\nh q;\ncx q[0],q[1];\nt q[0];",
    ),
    "one_line": (
        "qreg q[2];\nh q[0];\ncx q[0],q[1];",
        "qreg q[2];\nh q[0]; cx q[0],q[1];",
    ),
    "nested_parentheses": (
        "qreg q[1];\nh q[0];\nrx(0.785398163397448) q[0];",
        "qreg q[1];\nh q[0];\nrx(2*(pi/8)) q[0];",
    ),
}


def _compile(tmp_path: Path, name: str, body: str) -> tuple[int, list[str], str]:
    source = tmp_path / f"{name}.qasm"
    source.write_text(HEADER + body + "\n", encoding="utf-8")
    out = tmp_path / f"{name}.out"
    result = CliRunner().invoke(cli, ["compile", str(source), "-o", str(out)])
    summary = [line for line in result.output.splitlines() if line.startswith("Compiled:")]
    gates = (
        [line for line in out.read_text().splitlines() if "Gates:" in line] if out.exists() else []
    )
    return result.exit_code, summary, "".join(gates)


@pytest.mark.parametrize("case", sorted(PAIRS))
def test_two_spellings_of_one_circuit_compile_the_same(tmp_path: Path, case: str) -> None:
    explicit, variant = PAIRS[case]

    a = _compile(tmp_path, "explicit", explicit)
    b = _compile(tmp_path, "variant", variant)

    assert a[0] == 0 and b[0] == 0
    assert a[1] == b[1]
    assert a[2] == b[2]


def test_an_angle_written_as_an_expression_is_kept(tmp_path: Path) -> None:
    """rx(pi/2) twice is X; with the angle dropped it merged to nothing useful."""
    code, _summary, gates = _compile(
        tmp_path, "angle", "qreg q[1];\nrx(pi/2) q[0];\nrz(pi/4) q[0];"
    )

    assert code == 0
    assert "Gates: 2" in gates


def test_compile_reads_openqasm3(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_qasm3_import")
    source = tmp_path / "bell.qasm3"
    source.write_text(
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n',
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["compile", str(source)])

    assert result.exit_code == 0, result.output
    assert "Compiled:" in result.output


def test_compile_refuses_a_file_it_cannot_parse(tmp_path: Path) -> None:
    source = tmp_path / "bad.qasm"
    source.write_text(HEADER + "qreg q[1];\nnot_a_gate q[0];\n", encoding="utf-8")

    result = CliRunner().invoke(cli, ["compile", str(source)])

    assert result.exit_code == 1
    assert "Error" in result.output
