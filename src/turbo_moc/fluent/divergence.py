"""Divergence check on a Fluent transcript, run once after the iterations of a workflow.

Fluent can return normally after a blow-up: in stage_80 the mass flow froze at a finite value after the
residuals reached 1e40, and the solution looked healthy. The check reads the residual table of the last
initialization and flags

- a residual that rises more than ``BLOW_UP`` above its running minimum,
- any non-finite residual,
- a floating point exception with no residual row after it (a fatal error, not a recovered start),
- a minimum absolute pressure that is not positive (when the caller supplies it).

A rise above ``SPIKE`` only gives a warning. The thresholds come from 489 transcripts of the TurboExpo 2027
runs (2026-12-24). Healthy runs rise up to 5.3e3 above their running minimum: 1e2 to 1e3 at order and time-scale
switches, 5e3 at off-design restarts from a converged field. Every blow-up rose 1.6e5 or more (up to 1e89).
"Divergence detected in AMG solver" is only counted: Fluent recovers from it in healthy runs, and a fatal one
ends in a floating point exception.

The check does not need PyFluent. Run it on any transcript with
``python -m turbo_moc.fluent.divergence <file.trn> [...]`` (exit status 1 when one diverged).
"""

import json
import math
import re
import sys
from pathlib import Path

BLOW_UP = 1e5
SPIKE = 1e3
EXCEPTION = "floating point exception"
AMG = "divergence detected in amg"
TIME = re.compile(r"\d+:\d\d(:\d\d)?$")  # time/iter column, e.g. 1:39:14


def _value(token):
    """Fluent residual token as float; NaN spellings such as ``-nan(ind)`` or ``1.#QNAN`` become NaN."""
    try:
        return float(token)
    except ValueError:
        return math.nan


def residual_table(text):
    """Residual rows of the last initialization and the transcript facts the check needs.

    Fluent prints the table header every few rows and reprints the last row after an autosave, so a repeated
    iteration replaces the previous row. A lower iteration number starts a new history (a re-initialization).
    Returns ``(names, rows, facts)``: equation names, ``[(iteration, [values])]`` and a dict with
    ``restarts``, ``exception_at_end`` and ``amg_messages``.
    """
    names, histories, last = None, [], None
    exception_at_end = False
    for line in text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "iter" and words[-1] == "time/iter":
            names = words[1:-1]
        elif (names and len(words) == len(names) + 3 and words[0].isdigit() and words[-1].isdigit()
              and TIME.match(words[-2])):
            iteration = int(words[0])
            row = (iteration, [_value(word) for word in words[1:1 + len(names)]])
            if last is not None and iteration == last:
                histories[-1][1][-1] = row
            else:
                if last is None or iteration < last:
                    histories.append((names, []))
                histories[-1][1].append(row)
            last = iteration
            exception_at_end = False
        elif EXCEPTION in line.lower():
            exception_at_end = True
    facts = {"restarts": max(len(histories) - 1, 0), "exception_at_end": exception_at_end,
             "amg_messages": text.lower().count(AMG)}
    if not histories:
        return names or [], [], facts
    names, rows = histories[-1]
    return names, rows, facts


def negative_pressure(min_pressure):
    """Reason when the minimum absolute pressure [Pa] is not positive or not finite, else None."""
    if min_pressure is None:
        return None
    if not math.isfinite(min_pressure) or min_pressure <= 0:
        return f"minimum absolute pressure {min_pressure:.4g} Pa"
    return None


def check_transcript(text, *, equation="continuity", min_pressure=None, blow_up=BLOW_UP, spike=SPIKE):
    """Divergence verdict for the transcript ``text``; see the module docstring for the criteria.

    ``min_pressure``: minimum absolute pressure [Pa] of the final field, when known.
    Returns a JSON-ready dict with ``diverged``, ``reasons``, ``warnings`` and the measured values.
    """
    names, rows, facts = residual_table(text)
    result = {"diverged": False, "reasons": [], "warnings": [], "equation": equation, "iterations": len(rows),
              **facts, "minimum": None, "final": None, "peak_rise": None, "peak_iteration": None,
              "final_rise": None, "non_finite_iterations": [], "min_absolute_pressure": min_pressure,
              "thresholds": {"blow_up": blow_up, "spike": spike}}
    if facts["exception_at_end"]:
        result["reasons"].append("floating point exception after the last iteration")
    reason = negative_pressure(min_pressure)
    if reason:
        result["reasons"].append(reason)
    if not rows:
        result["warnings"].append("no residual table in the transcript: residuals not checked")
    elif equation not in names:
        result["warnings"].append(f"no {equation} column in the residual table {names}: residuals not checked")
    else:
        column = names.index(equation)
        minimum, peak, peak_iteration = math.inf, 0.0, None
        for iteration, values in rows:
            value = values[column]
            if not math.isfinite(value):
                result["non_finite_iterations"].append(iteration)
                continue
            if value <= 0:
                continue
            if minimum < math.inf and value / minimum > peak:
                peak, peak_iteration = value / minimum, iteration
            minimum = min(minimum, value)
        final = rows[-1][1][column]
        result.update(minimum=minimum if minimum < math.inf else None, final=final,
                      peak_rise=peak, peak_iteration=peak_iteration,
                      final_rise=final / minimum if minimum < math.inf and math.isfinite(final) else None)
        if result["non_finite_iterations"]:
            first = result["non_finite_iterations"][0]
            result["reasons"].append(f"non-finite {equation} residual from iteration {first}")
        if peak > blow_up:
            result["reasons"].append(f"{equation} residual rose {peak:.3g} times above its running minimum "
                                     f"at iteration {peak_iteration} (limit {blow_up:g})")
        elif peak > spike:
            result["warnings"].append(f"{equation} residual rose {peak:.3g} times above its running minimum "
                                      f"at iteration {peak_iteration} (divergence limit {blow_up:g})")
        if result["final_rise"] is not None and result["final_rise"] > spike and peak <= blow_up:
            result["warnings"].append(f"the last {equation} residual is {result['final_rise']:.3g} times "
                                      f"its minimum")
    result["diverged"] = bool(result["reasons"])
    return result


def check_file(path, **options):
    """``check_transcript`` on a transcript file, with its path in the result."""
    path = Path(path)
    result = check_transcript(path.read_text(encoding="utf-8", errors="replace"), **options)
    return {"transcript": str(path), **result}


def session_transcript(fluent_dir, since):
    """The newest ``*.trn`` in ``fluent_dir`` written at or after ``since`` (``time.time()``), else None.

    Fluent writes an automatic transcript into its working directory; this finds the one of the current session.
    """
    found = [path for path in Path(fluent_dir).glob("*.trn") if path.stat().st_mtime >= since]
    return max(found, key=lambda path: path.stat().st_mtime, default=None)


def minimum_absolute_pressure(solver):
    """Minimum absolute pressure [Pa] over all fluid cell zones, from a Fluent volume report definition."""
    reports = solver.settings.solution.report_definitions
    zones = solver.settings.setup.cell_zone_conditions.fluid.get_object_names()
    name = "turbomoc-min-absolute-pressure"
    reports.volume[name] = {"report_type": "volume-min", "field": "absolute-pressure", "cell_zones": zones}
    for item in reports.compute(report_defs=[name]):
        if name in item:
            return float(item[name][0])
    raise RuntimeError(f"Fluent did not compute the report definition {name}.")


def save_checked(solver, case_file, since):
    """Check the finished iterations, then save the case and data; raise if the solution diverged.

    The verdict goes to ``divergence_check.json`` next to ``case_file``. A diverged solution is saved as
    ``<name>_diverged.cas.h5`` (for inspection) and never under ``case_file``. Warnings are printed.
    """
    case_file = Path(case_file)
    transcript = session_transcript(case_file.parent, since)
    try:
        min_pressure, failure = minimum_absolute_pressure(solver), None
    except Exception as exc:  # A failed report must not lose a long solution: check without it, with a warning
        min_pressure, failure = None, f"minimum absolute pressure not computed ({type(exc).__name__}: {exc})"
    if transcript is None:
        result = check_transcript("", min_pressure=min_pressure)
        result["warnings"].append(f"no Fluent transcript in {case_file.parent} from this session")
    else:
        result = check_file(transcript, min_pressure=min_pressure)
    if failure:
        result["warnings"].append(failure)
    (case_file.parent / "divergence_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for warning in result["warnings"]:
        print(f"    warning: {warning}", flush=True)
    if result["diverged"]:
        diverged = case_file.with_name(case_file.name.removesuffix(".cas.h5") + "_diverged.cas.h5")
        solver.settings.file.write_case_data(file_name=str(diverged))
        raise RuntimeError(f"Fluent diverged ({'; '.join(result['reasons'])}); the solution is saved as "
                           f"{diverged}, not as {case_file.name}")
    solver.settings.file.write_case_data(file_name=str(case_file))
    return result


def main(argv=None):
    """Check transcripts from the command line; print one verdict line each, exit 1 if any diverged."""
    paths = sys.argv[1:] if argv is None else argv
    if not paths:
        print("usage: python -m turbo_moc.fluent.divergence <transcript.trn> [...]")
        return 2
    diverged = False
    for path in paths:
        result = check_file(path)
        diverged |= result["diverged"]
        rise = "-" if result["peak_rise"] is None else f"{result['peak_rise']:.3g}"
        print(f"{'DIVERGED' if result['diverged'] else 'ok'}: {path} | {result['iterations']} iterations, "
              f"{result['restarts']} restarts, peak rise {rise}")
        for line in result["reasons"] + [f"warning: {warning}" for warning in result["warnings"]]:
            print(f"    {line}")
    return 1 if diverged else 0


if __name__ == "__main__":
    sys.exit(main())

