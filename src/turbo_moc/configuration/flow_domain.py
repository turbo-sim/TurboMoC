"""Nested flow-domain inputs and adapters for the curvilinear periodic geometry routines."""
from copy import deepcopy
import logging
import warnings

from turbo_moc.geometry.periodic_boundaries import PERIODIC_METHODS, validate_periodic_method

logger = logging.getLogger("turbo_moc.configuration.flow_domain")

FIELDS = {"extension_type": "extension_type", "extension_length": "chords",
          "axial_tangent": "axial_tangent", "blade_tangent": "blade_tangent"}
DEFAULTS = {
    "periodic_method": "curvature", "number_of_points": 120,
    "inlet": {"extension_type": "bspline", "extension_length": 1.5,
              "axial_tangent": 0.35, "blade_tangent": 0.35},
    "outlet": {"extension_type": "straight", "extension_length": 2.0,
               "axial_tangent": 0.55, "blade_tangent": 0.15},
}
_DEPRECATED_SHIFT_KEYS = ("domain_shift_mode", "domain_shift_value", "domain_shift")


def normalize(domain, *, defaults=None):
    """Upgrade flat/smooth/legacy-shift inputs without mutating the caller's data."""
    if not isinstance(domain, dict):
        raise ValueError("flow_domain must be a mapping.")
    source = deepcopy(domain)
    smooth = source.pop("smooth", {})
    if not isinstance(smooth, dict):
        raise ValueError("flow_domain.smooth must be a mapping.")
    for name, value in smooth.items():
        source.setdefault(name, value)
    if "domain_shift" in source and "domain_shift_value" in source:
        raise ValueError("Use flow_domain.periodic_method; legacy domain_shift and domain_shift_value are deprecated.")
    removed_shift = {k: source.pop(k) for k in _DEPRECATED_SHIFT_KEYS if k in source}
    if removed_shift:
        mode = removed_shift.get("domain_shift_mode", "auto")
        val = removed_shift.get("domain_shift_value", removed_shift.get("domain_shift", 0.0))
        if mode == "manual" and isinstance(val, (int, float)) and not isinstance(val, bool) and abs(val) > 1e-12:
            msg = (
                f"flow_domain legacy keys {sorted(removed_shift)} (manual shift={val}) are deprecated "
                "and ignored; curvilinear periodic boundaries are intrinsically centered "
                "(default periodic_method='curvature')."
            )
        else:
            msg = (
                f"flow_domain legacy keys {sorted(removed_shift)} are deprecated and ignored; "
                "use flow_domain.periodic_method ('curvature' or 'euclidean')."
            )
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        logger.warning(msg)
        source.setdefault("periodic_method", "curvature")
    if "num_points" in source:
        if "number_of_points" in source:
            raise ValueError("Use flow_domain.number_of_points or legacy num_points, not both.")
        source["number_of_points"] = source.pop("num_points")
    for side in ("inlet", "outlet"):
        values = source.setdefault(side, {})
        if not isinstance(values, dict):
            raise ValueError(f"flow_domain.{side} must be a mapping.")
        for new, suffix in FIELDS.items():
            old = f"{side}_{suffix}"
            if old in source:
                if new in values:
                    raise ValueError(f"Use flow_domain.{side}.{new} or legacy {old}, not both.")
                values[new] = source.pop(old)
        for name, value in (defaults or {}).get(side, {}).items():
            values.setdefault(name, deepcopy(value))
        values.setdefault("extension_type", "bspline" if side == "inlet" else "straight")
        unknown = values.keys() - FIELDS.keys()
        if unknown:
            raise ValueError(f"Unknown flow_domain.{side} options: {sorted(unknown)}.")
        source[side] = {name: values[name] for name in FIELDS if name in values}
    for name, value in (defaults or {}).items():
        source.setdefault(name, deepcopy(value))
    if "periodic_method" in source:
        validate_periodic_method(source["periodic_method"])
    unknown = source.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown flow_domain options: {sorted(unknown)}.")
    return {name: source[name] for name in DEFAULTS if name in source}


def to_flat(domain):
    """Provide the flat numerical arguments for new or saved old inputs."""
    domain = normalize(domain)
    result = {old: domain[new] for new, old in (
        ("periodic_method", "periodic_method"),
        ("number_of_points", "num_points")) if new in domain}
    result.setdefault("periodic_method", "curvature")
    for side in ("inlet", "outlet"):
        result.update({f"{side}_{suffix}": domain[side][name]
                       for name, suffix in FIELDS.items() if name in domain[side]})
    return result


def to_passage(domain):
    """Adapt to the historical passage/smooth contract used by planar geometry."""
    result = to_flat(domain)
    result["smooth"] = {name: result.pop(name) for name in list(result)
                        if name not in {"periodic_method", "inlet_chords", "outlet_chords"}}
    return result
