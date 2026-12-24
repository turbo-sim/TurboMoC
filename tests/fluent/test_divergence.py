"""Divergence check on Fluent transcripts (no Fluent installation needed)."""

import json
import time
from unittest.mock import MagicMock

import pytest

from turbo_moc.fluent import divergence

HEADER = "  iter  continuity  x-velocity  y-velocity           k       omega     time/iter"


def table(continuity, start=1, header_every=11):
    """Fluent-like residual table: header every few rows, other residuals fixed."""
    lines = []
    for offset, value in enumerate(continuity):
        if offset % header_every == 0:
            lines += ["", HEADER]
        lines.append(f"{start + offset:6d}  {value}  1.0e-05  2.0e-05  3.0e-03  4.0e-03  0:01:{offset % 60:02d}  {99 - offset}")
    return "\n".join(lines) + "\n"


def decay(count, first=1.0, factor=0.9):
    return [f"{first * factor ** k:.4e}" for k in range(count)]


def test_healthy_run_with_reprints_order_switch_and_amg_messages():
    rows = decay(40) + [f"{0.9 ** 39 * 500:.4e}"] + decay(30, 0.9 ** 39 * 400)
    text = table(rows)
    # Fluent reprints the last row with a header after an autosave, and prints recoverable AMG warnings.
    text += HEADER + "\n" + text.strip().splitlines()[-1] + "\n"
    text += "Divergence detected in AMG solver: pressure coupled\nDivergence detected in AMG solver: k\n"
    result = divergence.check_transcript(text)
    assert not result["diverged"] and result["warnings"] == []
    assert result["iterations"] == 71 and result["restarts"] == 0
    assert result["amg_messages"] == 2
    assert result["peak_rise"] == pytest.approx(500, rel=1e-3) and result["peak_iteration"] == 41


def test_restart_spike_warns_without_diverging():
    rows = decay(20, 1e-3) + ["5.0e+00"] + decay(20, 5e-1, 0.5)
    result = divergence.check_transcript(table(rows))
    assert not result["diverged"]
    assert any("running minimum" in warning for warning in result["warnings"])


def test_blow_up_is_divergence_even_when_the_residual_falls_back():
    # stage_80: the solver returned with a frozen, finite field after the residuals passed 1e40.
    rows = decay(15) + ["3.2e+40", "8.0e+12"] + decay(10, 1e-1)
    result = divergence.check_transcript(table(rows))
    assert result["diverged"]
    assert result["peak_iteration"] == 16 and result["peak_rise"] > 1e40
    assert "rose" in result["reasons"][0]


@pytest.mark.parametrize("token", ["nan", "-nan(ind)", "1.#QNAN", "inf"])
def test_non_finite_residuals(token):
    result = divergence.check_transcript(table(decay(10) + [token] + decay(3)))
    assert result["diverged"] and result["non_finite_iterations"] == [11]


def test_failed_initialization_followed_by_a_good_run_is_a_restart():
    failed = table(decay(5)) + "Error at host: floating point exception\n\nInitialize using the hybrid method.\n"
    result = divergence.check_transcript(failed + table(decay(30)))
    assert not result["diverged"]
    assert result["restarts"] == 1 and result["iterations"] == 30
    ended = divergence.check_transcript(table(decay(30)) + "Error: floating point exception\n")
    assert ended["diverged"] and ended["reasons"] == ["floating point exception after the last iteration"]


def test_mesh_listing_lines_are_not_residual_rows():
    # An inviscid table has four residual columns, as many words as this mesh line.
    text = "\n".join(["  iter  continuity  x-velocity  y-velocity  z-velocity     time/iter",
                      "   384  6.9006e-02  5.8e-06  6.4e-06  2.4e-05  1:40:45 1454",
                      "            386 quadrilateral periodic faces,  zone id: 18",
                      "   385  6.9646e-02  5.7e-06  6.3e-06  2.3e-05  1:39:55 1453"])
    result = divergence.check_transcript(text)
    assert result["iterations"] == 2 and result["restarts"] == 0 and not result["diverged"]


@pytest.mark.parametrize("pressure, diverged", [(-3.8e6, True), (0.0, True), (float("nan"), True), (5.0e4, False)])
def test_minimum_absolute_pressure(pressure, diverged):
    result = divergence.check_transcript(table(decay(10)), min_pressure=pressure)
    assert result["diverged"] is diverged


def test_transcript_without_residuals_is_reported():
    result = divergence.check_transcript("Welcome to ANSYS Fluent\n")
    assert not result["diverged"] and "no residual table" in result["warnings"][0]


@pytest.mark.parametrize("healthy", [True, False])
def test_save_checked_keeps_a_diverged_solution_apart(tmp_path, healthy):
    since = time.time() - 1
    rows = decay(20) if healthy else decay(15) + ["1.0e+30"]
    (tmp_path / "fluent-20261224-120000-1.trn").write_text(table(rows), encoding="utf-8")
    solver = MagicMock()
    solver.settings.setup.cell_zone_conditions.fluid.get_object_names.return_value = ["stator", "rotor"]
    solver.settings.solution.report_definitions.compute.return_value = [
        {"turbomoc-min-absolute-pressure": [4.2e4, 0]}]
    case_file = tmp_path / "stage_fluent.cas.h5"
    if healthy:
        divergence.save_checked(solver, case_file, since)
        saved = case_file
    else:
        with pytest.raises(RuntimeError, match="Fluent diverged"):
            divergence.save_checked(solver, case_file, since)
        saved = tmp_path / "stage_fluent_diverged.cas.h5"
    solver.settings.file.write_case_data.assert_called_once_with(file_name=str(saved))
    record = json.loads((tmp_path / "divergence_check.json").read_text(encoding="utf-8"))
    assert record["diverged"] is not healthy and record["min_absolute_pressure"] == 4.2e4
    definition = solver.settings.solution.report_definitions.volume.__setitem__.call_args[0][1]
    assert definition["field"] == "absolute-pressure" and definition["cell_zones"] == ["stator", "rotor"]


def test_save_checked_saves_when_the_pressure_report_fails(tmp_path, capsys):
    since = time.time() - 1
    (tmp_path / "fluent-20261224-120000-1.trn").write_text(table(decay(20)), encoding="utf-8")
    solver = MagicMock()
    solver.settings.solution.report_definitions.compute.side_effect = RuntimeError("no such field")
    case_file = tmp_path / "stage_fluent.cas.h5"
    result = divergence.save_checked(solver, case_file, since)
    solver.settings.file.write_case_data.assert_called_once_with(file_name=str(case_file))
    assert not result["diverged"] and result["min_absolute_pressure"] is None
    assert "minimum absolute pressure not computed" in result["warnings"][-1]
    assert "not computed" in capsys.readouterr().out


def test_command_line_exit_status(tmp_path, capsys):
    good, bad = tmp_path / "good.trn", tmp_path / "bad.trn"
    good.write_text(table(decay(20)), encoding="utf-8")
    bad.write_text(table(decay(5)) + "Error: floating point exception\n", encoding="utf-8")
    assert divergence.main([str(good)]) == 0
    assert divergence.main([str(good), str(bad)]) == 1
    assert "DIVERGED" in capsys.readouterr().out
