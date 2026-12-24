"""Vortex-family rotor blade of one section, as the app's rotor job builds it (midspan and spanwise sections)."""

import warnings

from turbo_moc.configuration.fluid_inputs import solver_parameters
from turbo_moc.configuration.rotor import vortex_parameters


def build_rotor(design, incidence=None):
    """The rotor blade at metal angle beta_inlet - incidence (the configured incidence when None)."""
    from turbo_moc.core.vortex_blade import design_rotor_vortex_blade
    values = dict(design) if incidence is None else dict(design, incidence=incidence)
    inputs = vortex_parameters(solver_parameters(values, rotor=True))
    blade_type = inputs.pop("blade_type", "vortex")
    thickness = inputs.pop("impulse_thickness", None)  # t_max / chord of impulse_thin_arc
    inputs.pop("section_profiles", None)  # Mesh-only input (3D section-wise blades)
    rotor = design_rotor_vortex_blade(**inputs)
    if blade_type == "impulse_constant_passage":
        from turbo_moc.core.impulse_blade import constant_passage_blade
        rotor = constant_passage_blade(rotor, **inputs)
    elif blade_type == "impulse_thin_arc":
        from turbo_moc.core.impulse_blade import thin_arc_blade
        rotor = thin_arc_blade(rotor, thickness, **inputs)
    elif blade_type in ("vortex_straight_transition", "vortex_arc_transition"):
        from turbo_moc.core.impulse_blade import straight_transition_blade
        rotor = straight_transition_blade(rotor, transition=blade_type.split("_")[1], **inputs)
    rotor.update(P0_rel=inputs["P0_rel"], T0_rel=inputs["T0_rel"], Q0_rel=inputs.get("Q0_rel", float("nan")))
    return rotor


def design_rotor(design, progress=None):
    """Rotor blade with the configured incidence model; unique incidence solves the blade angle for the inflow.

    Returns the rotor result with ``incidence`` (and ``unique_incidence`` for the unique model). Unique-incidence
    warnings are reported through ``progress`` and kept in ``unique_incidence["warnings"]``.
    """
    if design.get("incidence_model", "manual") != "unique":
        rotor = build_rotor(design)
        rotor["incidence"] = float(design.get("incidence", 0.0))
        return rotor
    # IMPROVEMENTS item 19: the blade angle that makes the unique incidence equal the design inflow
    from turbo_moc.core.unique_incidence import solve_blade_incidence
    if progress:
        progress("Rotor: unique incidence (blade angle for the design inflow)")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rotor, incidence = solve_blade_incidence(
            lambda value: build_rotor(design, value), float(design["M_inlet"]), float(design["beta_inlet"]),
            ellipse_ratio=design.get("le_ellipse_ratio"), wedge=design.get("le_wedge_half_angle") is not None)
    incidence["warnings"] = [str(item.message) for item in caught]
    for message in incidence["warnings"]:
        if progress:
            progress(f"Rotor: {message}")
    rotor.update(incidence=float(incidence["incidence"]), unique_incidence=incidence)
    return rotor
