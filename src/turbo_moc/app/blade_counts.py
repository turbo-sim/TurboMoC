"""Natural passage pitch and annular blade count, before pitch overrides."""
from math import ceil, isfinite, pi

import numpy as np

from turbo_moc.geometry import passage_2d as planar
from turbo_moc.geometry.meridional_channel import MeridionalChannel, geometry_from_machine


def native_passage(config, solution, *, template=None):
    """Extract pitch and meridional chord in the solver's own length units."""
    if "rotor_design" in config:
        chord = float(solution.get("axial_chord") or np.ptp(solution["blade"]["x"]))  # Camber chord if declared
        # Reaction blades: the drawn pitch is the row's own (from its blade count); the natural one comes from
        # the true-chord solidity, as in TurboDash
        pitch = float(solution["natural_pitch_to_chord"] * chord if "natural_pitch_to_chord" in solution
                      else solution["pitch"])
    else:
        if not solution.get("converged"):
            raise ValueError("A converged stator solution is required for natural blade sizing.")
        if template is None:
            from turbo_moc.geometry.stator_blade import parametrize_stator
            wall = solution["wall_final"]
            template = parametrize_stator(wall["x"], wall["y"], nozzle=solution, **config["blade_geometry"])
        pitch = float(template["pitch"])
        chord = float(np.ptp(planar.blade_contour(template)[:, 1]))
    if not all(isfinite(x) and x > 0 for x in (pitch, chord)):
        raise ValueError("Natural blade sizing requires a positive native pitch and chord.")
    return {"pitch": pitch, "chord": chord}


def sizing(config, native):
    """Size at midspan using the same conformal chord as the blade adapters."""
    ratio = native["pitch"] / native["chord"]
    dimensions = config["meridional_channel"]
    if dimensions["type"] == "linear":
        return {"native": native, "pitch_chord": ratio,
                "natural_pitch_mm": ratio * dimensions["meridional_chord"],
                "natural_num_blades": None, "suggested_num_blades": None}
    mapping = MeridionalChannel(geometry_from_machine(dimensions))
    count = 2 * pi / (ratio * mapping.prime_chord(.5))
    return {"native": native, "pitch_chord": ratio,
            "natural_pitch_mm": ratio * mapping.reference_chord,
            "natural_num_blades": count, "suggested_num_blades": max(2, ceil(count))}


def from_reference(config, reference):
    """Use only the selected current solve; reuse the stator fitting cache."""
    from turbo_moc.app import workflow as flow
    solution = flow.load_nozzle(reference, config)
    template = None if "rotor_design" in config else flow.get_stator_template(config, reference, solution)
    return sizing(config, native_passage(config, solution, template=template))


PITCH_TOLERANCE = 0.01


class NaturalPitchWarning(UserWarning):
    """The blade count and chord place the blade away from its own natural pitch-to-chord ratio."""


def pitch_deviation(config, natural):
    """Placed midspan pitch against the natural pitch of the (edited) blade, and the chords that restore it.

    Control-point edits change the blade's own pitch-to-chord ratio. A fixed chord and blade count then pack it at
    another pitch, and the throat opens or closes (IMPROVEMENTS item 5: +29 % throat on w400n100). Returns None for
    linear cascades, which keep the natural pitch."""
    count = natural.get("natural_num_blades")
    if count is None:
        return None
    channel = config["meridional_channel"]
    actual = int(channel["num_blades"])
    factor = count / actual  # Placed pitch / natural pitch = the chord scale that restores the natural ratio
    restore = {name: float(channel[name]) * factor for name in ("hub_chord", "tip_chord") if name in channel}
    return {"num_blades": actual, "natural_num_blades": float(count), "deviation": factor - 1,
            "restoring_chords": restore}


def check_pitch(row_id, config, natural, tolerance=PITCH_TOLERANCE):
    """Warn (``NaturalPitchWarning``) when the placed pitch differs from the natural pitch by more than tolerance."""
    import warnings
    result = pitch_deviation(config, natural)
    if result is not None and abs(result["deviation"]) > tolerance:
        chords = ", ".join(f"{name} {value:.4g} mm" for name, value in result["restoring_chords"].items())
        warnings.warn(f"{row_id}: placed pitch differs from the natural pitch of the blade by "
                      f"{100 * result['deviation']:+.2f}% ({result['num_blades']} blades, natural "
                      f"{result['natural_num_blades']:.3f}); the throat-to-pitch ratio changes with it. "
                      f"Chords that restore it at this blade count: {chords}.", NaturalPitchWarning, stacklevel=2)
    return result
