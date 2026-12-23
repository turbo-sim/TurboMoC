"""General meridional geometry and conformal blade mapping; lengths are mm.

The Gmsh plane uses q = (Rref*theta, -Rref*m'), so existing stator meshing
functions retain their pitchwise-x, downstream-negative-y convention.
Theta increases clockwise; physical azimuth = -q_x/Rref about global Z.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import BSpline

from turbo_moc.geometry import passage_2d as planar
from turbo_moc.geometry.stator_blade import parametrize_stator

# =============================================================================
# 1. Thin input adapters: axial/radial dimensions -> common geometry definition
# =============================================================================


def validate_machine(machine):
    """Validate independent dimensions; radii/chords refer to blade LE and TE."""
    if machine.get("type") == "linear":
        for name in ("meridional_chord", "blade_height"):
            value = machine.get(name)
            if (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value <= 0
            ):
                raise ValueError(f"meridional_channel.{name} must be finite and positive [mm].")
        return
    if machine.get("type") not in ("axial", "radial"):
        raise ValueError("meridional_channel.type must be linear, axial or radial.")
    if type(machine.get("num_blades")) is not int or machine["num_blades"] < 2:
        raise ValueError("machine.num_blades must be an integer >= 2.")
    names = (
        ("hub_radius", "blade_height", "hub_chord", "tip_chord")
        if machine["type"] == "axial"
        else ("inlet_radius", "outlet_radius", "blade_height")
    )
    for name in names:
        if not np.isfinite(machine[name]) or machine[name] <= 0:
            raise ValueError(f"machine.{name} must be finite and positive [mm].")
    diffuser = machine.get("diffuser")
    if diffuser is not None:
        angles = diffuser_angles(diffuser) if machine["type"] == "axial" else None
        if angles is None or not all(0 <= a < 30 for a in angles):
            raise ValueError("machine.diffuser (axial only) requires half_angle, or hub_angle and shroud_angle, "
                             "in [0, 30) deg.")
    flare = machine.get("flare")
    if flare is not None:
        if machine["type"] != "axial" or not {"ratio", "end"} <= set(flare) <= {"ratio", "end", "start"}:
            raise ValueError("machine.flare (axial only) requires ratio and end (optional start).")
        if not -0.5 < flare["ratio"] < 1.5 or not 0.0 <= flare.get("start", 0.0) < flare["end"] <= 1.0:
            raise ValueError("machine.flare requires -0.5 < ratio < 1.5 and 0 <= start < end <= 1.")
    if (
        machine["type"] == "radial"
        and machine["inlet_radius"] == machine["outlet_radius"]
    ):
        raise ValueError("Radial inlet and outlet radii must differ.")


@dataclass(frozen=True)
class GeometryDefinition:
    """Hub/shroud B-splines in (r, z), with blade LE at u=0 and TE at u=1.

    Corresponding curve stations are interpolated from hub (eta=0) to shroud
    (eta=1). This defines the stream surfaces and blade meridional placement.
    Rotation is about global Z. Radius and axial coordinates are in mm.
    """

    hub: BSpline
    shroud: BSpline
    num_blades: int
    exit_slope: tuple = None  # (hub, shroud) dr/dz of the walls downstream of the TE (exhaust diffuser), None: TE tangent

    def to_dict(self):
        """Record the common geometry definition alongside the exported mesh."""
        return {
            "num_blades": self.num_blades,
            "hub": {
                "knots": self.hub.t.tolist(),
                "control_points_rz_mm": self.hub.c.tolist(),
                "degree": self.hub.k,
            },
            "shroud": {
                "knots": self.shroud.t.tolist(),
                "control_points_rz_mm": self.shroud.c.tolist(),
                "degree": self.shroud.k,
            },
            **({"exit_slope": list(self.exit_slope)} if self.exit_slope else {}),
        }


def meridional_line(start, end):
    """Represent a straight meridional wall segment as a normalized B-spline."""
    return BSpline([0, 0, 1, 1], np.asarray([start, end], dtype=float), 1)


def flared_wall(radius, shift, chord, end, start=0.0):
    """Clamped cubic wall: radius at the LE, radius + shift from u = end to the TE, zero slope at both ends.

    The wall stays exactly at radius + shift on [end, 1] (only equal control points act there), and the zero end
    slopes keep the linear extensions of meridional_points at constant radius upstream and downstream. With
    ``start`` > 0 the wall stays exactly at ``radius`` on [0, start] and opens over [start, end] only (a rear flare,
    e.g. on the outlet transition of a constant-axial-velocity reaction rotor).
    """
    if start > 0:
        inner = start + (end - start) * np.asarray([0, 1 / 3, 2 / 3, 1])
        knots = np.concatenate([[0, 0, 0, 0], inner, [1, 1, 1, 1]])
        steps = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    else:
        knots = np.asarray([0, 0, 0, 0, end / 2, end, 1, 1, 1, 1], dtype=float)
        steps = np.asarray([0, 0, 1, 1, 1, 1], dtype=float)
    greville = np.asarray([knots[i + 1:i + 4].mean() for i in range(len(steps))])
    radii = radius + shift * steps
    return BSpline(knots, np.column_stack([radii, greville * chord]), 3)


def diffuser_angles(diffuser):
    """(hub, shroud) opening angles [deg] of the exhaust diffuser walls: {half_angle} (symmetric, 2026-11-15) or
    {hub_angle, shroud_angle} (each wall opening outward from the channel, 2026-11-16); None if malformed."""
    if set(diffuser) == {"half_angle"}:
        return float(diffuser["half_angle"]), float(diffuser["half_angle"])
    if set(diffuser) == {"hub_angle", "shroud_angle"}:
        return float(diffuser["hub_angle"]), float(diffuser["shroud_angle"])
    return None


def axial_geometry(machine):
    """Convert cylindrical walls and hub/tip chords to meridional curves.

    Optional flare {ratio, end}: blade height (1 + ratio) x blade_height from u = end to the TE, opened
    symmetrically about midspan (midspan radius and blade speed unchanged)."""
    hub, tip = machine["hub_radius"], machine["hub_radius"] + machine["blade_height"]
    flare = machine.get("flare")
    if flare is not None:
        shift = 0.5 * flare["ratio"] * machine["blade_height"]
        hub_wall = flared_wall(hub, -shift, machine["hub_chord"], flare["end"], flare.get("start", 0.0))
        shroud_wall = flared_wall(tip, shift, machine["tip_chord"], flare["end"], flare.get("start", 0.0))
    else:
        hub_wall = meridional_line((hub, 0), (hub, machine["hub_chord"]))
        shroud_wall = meridional_line((tip, 0), (tip, machine["tip_chord"]))
    diffuser = machine.get("diffuser")
    if diffuser is not None:  # Exhaust diffuser (2026-11-15): walls open from the TE onwards; with a flare
        hub_angle, shroud_angle = diffuser_angles(diffuser)  # (2026-11-17) they open from the flared TE radii
        return GeometryDefinition(
            hub=hub_wall, shroud=shroud_wall, num_blades=machine["num_blades"],
            exit_slope=(-float(np.tan(np.radians(hub_angle))), float(np.tan(np.radians(shroud_angle)))))
    if flare is not None:
        return GeometryDefinition(hub=hub_wall, shroud=shroud_wall, num_blades=machine["num_blades"])
    return GeometryDefinition(
        hub=meridional_line((hub, 0), (hub, machine["hub_chord"])),
        shroud=meridional_line((tip, 0), (tip, machine["tip_chord"])),
        num_blades=machine["num_blades"],
    )


def radial_geometry(machine):
    """Convert inlet/outlet radii and parallel endwalls to meridional curves."""
    inlet, outlet, height = (
        machine["inlet_radius"],
        machine["outlet_radius"],
        machine["blade_height"],
    )
    return GeometryDefinition(
        hub=meridional_line((inlet, 0), (outlet, 0)),
        shroud=meridional_line((inlet, height), (outlet, height)),
        num_blades=machine["num_blades"],
    )


def geometry_from_machine(machine):
    """Convert annular YAML dimensions to a common hub/shroud definition."""
    validate_machine(machine)
    if machine["type"] == "linear":
        raise ValueError("A linear cascade uses LinearCascadeMapping, without hub/shroud radii.")
    return {"axial": axial_geometry, "radial": radial_geometry}[machine["type"]](
        machine
    )


# =============================================================================
# 2. General stream surfaces: meridional curves -> m' -> physical XYZ
# =============================================================================


class MeridionalChannel:
    """Map a common hub/shroud definition without axial/radial specialization.

    P(u, eta) = (1-eta)*hub(u) + eta*shroud(u), with P = (r, z).
    ``m'(u, eta) = integral_0^u |dP/du|/r du``. Blade sections share the MoC
    template and are scaled by their conformal LE-to-TE length. Extensions
    follow wall endpoint tangents beyond u=0 and u=1.
    """

    is_linear = False

    def __init__(self, definition):
        if not isinstance(definition, GeometryDefinition):
            raise TypeError(
                "MeridionalChannel requires a GeometryDefinition, not machine inputs."
            )
        if type(definition.num_blades) is not int or definition.num_blades < 2:
            raise ValueError("The geometry must specify an integer blade count >= 2.")
        self.definition = definition
        self.num_blades = definition.num_blades
        self.pitch_angle = 2 * np.pi / self.num_blades
        self._curves = (definition.hub, definition.shroud)
        for curve in self._curves:
            if (
                not isinstance(curve, BSpline)
                or curve.c.ndim != 2
                or curve.c.shape[1] != 2
                or not np.isfinite(curve.c).all()
                or curve.t[curve.k] != 0
                or curve.t[-curve.k - 1] != 1
            ):
                raise ValueError(
                    "Hub/shroud must be finite (r, z) B-splines on [0, 1]."
                )
        self._derivatives = tuple(curve.derivative() for curve in self._curves)
        self._exit_slope = definition.exit_slope
        self._straight = not self._exit_slope and all(
            curve.k == 1 and len(curve.c) == 2 for curve in self._curves
        )
        self._chords = {}

        # Curve orientation, rather than a machine label, sets cell winding.
        stations = np.linspace(0, 1, 33)
        orientations = []
        for eta in np.linspace(0, 1, 5):
            points = self.meridional_points(stations, eta)
            tangent = self.meridional_points(stations, eta, derivative=True)
            across = definition.shroud(stations) - definition.hub(stations)
            determinant = tangent[:, 0] * across[:, 1] - tangent[:, 1] * across[:, 0]
            if np.any(points[:, 0] <= 0) or np.any(
                np.linalg.norm(tangent, axis=1) == 0
            ):
                raise ValueError(
                    "Meridional curves require positive radius and nonzero tangents."
                )
            if np.any(
                np.abs(determinant)
                <= 1e-12
                * np.linalg.norm(tangent, axis=1)
                * np.linalg.norm(across, axis=1)
            ):
                raise ValueError("Hub/shroud curves define a degenerate meridional channel.")
            orientations.extend(np.sign(determinant))
        if not np.all(np.asarray(orientations) == orientations[0]):
            raise ValueError("Hub/shroud station correspondence folds the meridional channel.")
        self.orientation = -int(orientations[0])

        # The midspan radius at half the conformal chord reproduces the previous
        # axial midspan radius and radial geometric-mean radius automatically.
        prime = self.prime_chord(0.5)
        midpoint = self.parameter_from_prime(np.asarray(prime / 2), 0.5)
        self.reference_radius = float(self.meridional_points(midpoint, 0.5)[0])
        self.pitch = self.reference_radius * self.pitch_angle
        self.reference_chord = self.reference_radius * prime

    @property
    def characteristic_length(self):
        """A physical length scale for periodic-coordinate validation."""
        return self.reference_radius

    def meridional_points(self, u, eta, *, derivative=False):
        """Interpolate wall curves; extend them linearly along endpoint tangents."""
        u = np.asarray(u, dtype=float)
        clipped = np.clip(u, 0, 1)
        values = []
        for k, (curve, tangent) in enumerate(zip(self._curves, self._derivatives)):
            slope = tangent(clipped)
            if self._exit_slope:  # Downstream of the TE the wall turns to dr/dz = exit_slope (diffuser)
                downstream = (u > 1)[..., None]
                turned = np.stack((slope[..., 0] + self._exit_slope[k] * slope[..., 1], slope[..., 1]), axis=-1)
                slope = np.where(downstream, turned, slope)
            values.append(
                slope
                if derivative
                else curve(clipped) + (u - clipped)[..., None] * slope
            )
        return (1 - eta) * values[0] + eta * values[1]

    def prime_chord(self, eta):
        """Integrate dimensionless meridional distance between blade LE and TE."""
        if eta not in self._chords:
            if self._straight:
                start, end = self.meridional_points(np.array([0, 1]), eta)
                dr = end[0] - start[0]
                speed = np.linalg.norm(end - start)
                value = (
                    speed / start[0]
                    if dr == 0
                    else speed * np.log1p(dr / start[0]) / dr
                )
            else:

                def integrand(u):
                    return (
                        np.linalg.norm(self.meridional_points(u, eta, derivative=True))
                        / self.meridional_points(u, eta)[0]
                    )

                value = quad(integrand, 0, 1, epsabs=1e-12, epsrel=1e-11)[0]
            self._chords[eta] = float(value)
        return self._chords[eta]

    def parameter_from_prime(self, prime, eta):
        """Invert the conformal integral with one formula for every meridional channel."""
        prime = np.asarray(prime, dtype=float)
        if self._straight:
            start, end = self.meridional_points(np.array([0, 1]), eta)
            dr = end[0] - start[0]
            speed = np.linalg.norm(end - start)
            return (
                prime * start[0] / speed
                if dr == 0
                else start[0] * np.expm1(prime * dr / speed) / dr
            )

        # du/dm' = r/|dP/du|. Dense ODE output evaluates every mesh node without
        # per-node root solves, including upstream and downstream extensions.
        def derivative(_, u):
            point = self.meridional_points(u[0], eta)
            tangent = self.meridional_points(u[0], eta, derivative=True)
            return [point[0] / np.linalg.norm(tangent)]

        result = np.zeros_like(prime)
        for mask in (prime < 0, prime > 0):
            if not np.any(mask):
                continue
            end = float(
                prime[mask].min() if np.any(prime[mask] < 0) else prime[mask].max()
            )
            solution = solve_ivp(
                derivative,
                (0, end),
                [0],
                method="DOP853",
                dense_output=True,
                rtol=1e-12,
                atol=1e-13,
            )
            if not solution.success:
                raise ValueError("Could not invert the meridional conformal mapping.")
            result[mask] = solution.sol(prime[mask])[0]
        return result

    def prime_from_parameter(self, parameter, eta):
        """Evaluate m'(u), including the same tangent extensions as its inverse."""
        parameter = np.asarray(parameter, dtype=float)
        if self._straight:
            start, end = self.meridional_points(np.array([0., 1.]), eta)
            dr = end[0] - start[0]
            speed = np.linalg.norm(end - start)
            if np.any(start[0] + dr * parameter <= 0):
                raise ValueError("The interface mapping requires positive radii.")
            return (parameter * speed / start[0] if dr == 0 else
                    speed * np.log1p(dr * parameter / start[0]) / dr)

        def integrate(u):
            def integrand(station):
                point = self.meridional_points(station, eta)
                if point[0] <= 0:
                    raise ValueError("The interface mapping requires positive radii.")
                tangent = self.meridional_points(station, eta, derivative=True)
                return np.linalg.norm(tangent) / point[0]
            return quad(integrand, 0., float(u), epsabs=1e-12, epsrel=1e-11,
                        points=[value for value in (0., 1.) if min(0., u) < value < max(0., u)])[0]
        return np.asarray([integrate(u) for u in parameter.ravel()]).reshape(parameter.shape)

    def section_scale(self, eta):
        """Isotropic scale in the conformal plane, preserving section angles."""
        return self.prime_chord(eta) / self.prime_chord(0.5)

    def map_points(self, q, eta):
        """Map conformal nodes onto an interpolated surface of revolution."""
        q = np.asarray(q, dtype=float)
        theta = -q[..., 0] / self.reference_radius
        prime = -q[..., 1] / self.reference_radius
        u = self.parameter_from_prime(prime, eta)
        points = self.meridional_points(u, eta)
        radius, axial = points[..., 0], points[..., 1]
        if not np.isfinite(points).all() or np.any(radius <= 0):
            raise ValueError(
                "The mapped domain requires finite coordinates and positive radii."
            )
        return np.stack(
            (radius * np.cos(theta), radius * np.sin(theta), axial), axis=-1
        )

    def periodic_transform(self):
        """Homogeneous transform from periodic_left to periodic_right."""
        c, s = np.cos(-self.pitch_angle), np.sin(-self.pitch_angle)
        result = np.eye(4)
        result[:2, :2] = [[c, -s], [s, c]]
        return result

    def rotation(self):
        """Compatibility name for the annular periodic rotation."""
        return self.periodic_transform()


# =============================================================================
# 3. MoC section fitting and pitch-controlled, smoothly extended passage
# =============================================================================


def scale_blade(blade, scale, origin):
    """Apply one similarity transform to the fitted profile and its metadata."""
    result = deepcopy(blade)
    for value in result.values():
        if isinstance(value, dict) and {"x", "y"} <= value.keys():
            points = (np.column_stack((value["x"], value["y"])) - origin) * scale
            value["x"], value["y"] = points.T.tolist()
    if "control_points" in result:
        result["control_points"] = (np.asarray(result["control_points"]) - origin) * scale
    if "boundary_splines" in result:
        result["boundary_splines"] = [
            BSpline(spline.t, (spline.c - origin) * scale, spline.k)
            for spline in result["boundary_splines"]
        ]
    for name in (
        "pitch",
        "throat_opening",
        "inlet_opening",
        "axial_chord_convergent",
        "axial_chord_divergent",
        "r_trailing",
        "natural_pitch",
        "throat_moc",
        "throat_fitted",
        "le_thickness",             # passage stators (geometry.stator_passage)
        "r_leading",
        "moc_wall_fit_deviation",
    ):
        if name in result:
            result[name] *= scale
    return result


def scale_flow_domain(domain, scale, origin):
    """Transform all sampled and spline passage curves by one similarity map."""
    curves = {}
    for name, value in domain.items():
        if isinstance(value, BSpline):
            curves[name] = BSpline(value.t, (value.c - origin) * scale, value.k)
        elif isinstance(value, np.ndarray) and value.ndim == 2 and value.shape[1] == 2:
            curves[name] = (value - origin) * scale
        else:
            curves[name] = value
    if "shift_mm" in domain:
        curves["shift_mm"] = domain["shift_mm"] * scale
    return curves


def build_section(nozzle, config, meridional_channel, eta=0.5, *, template=None, assembly=None):
    """Fit the MoC blade and build an intrinsically centered curvilinear passage.

    Both coordinates share a scale; independent 0–1 normalization is avoided.
    Conformal chord fraction xi=-q_y/conformal_chord is 0–1 over the blade.
    The wall-curve station u is obtained separately by the inverse map. Pitch comes
    from N and Rref, independent of the nozzle's original design pitch.
    """
    if not nozzle.get("converged"):
        raise ValueError("A converged MoC nozzle solution is required.")
    wall = nozzle["wall_final"]
    raw = (
        parametrize_stator(wall["x"], wall["y"], nozzle=nozzle, **config["blade"])
        if template is None
        else deepcopy(template)
    )
    contour = planar.blade_contour(raw)
    origin = contour[np.argmax(contour[:, 1])]
    chord = np.ptp(contour[:, 1])
    scale = meridional_channel.reference_radius * meridional_channel.prime_chord(eta) / chord
    blade = scale_blade(raw, scale, origin)
    blade["pitch"] = meridional_channel.pitch
    passage = config["passage"]
    interfaces = (assembly or {}).get("interfaces") or {}
    section_scales = tuple(float(meridional_channel.section_scale(e)) for e in (0.0, 0.5, 1.0))
    curves = planar.generate_flow_domain(
        blade,
        wall,
        inlet_chords=passage["inlet_chords"],
        outlet_chords=passage["outlet_chords"],
        smooth=passage.get("smooth", {}),
        periodic_method=passage.get("periodic_method", "curvature"),
        section_scales=section_scales,
        max_inlet_lead_mm=0.0 if "inlet" in interfaces else None,
    )
    clearance = planar.assess_clearance(blade, curves)
    if not clearance["contained"]:
        raise ValueError(
            "Blade does not fit the selected pitch. Reduce num_blades or chord."
        )
    curves["blade_curve"] = planar.xy(blade["blade_curve"])
    curves["trailing_edge"] = planar.xy(blade["trailing_edge"])
    return blade, curves


def span_stations(numerics):
    """Use uniform or symmetric tanh clustering at the two endwalls."""
    count, stretch = numerics["span_layers"], numerics["span_stretch"]
    if type(count) is not int or count < 1:
        raise ValueError("mesh.numerics.span_layers must be an integer >= 1.")
    if not np.isfinite(stretch) or not 0 <= stretch <= 8:
        raise ValueError("mesh.numerics.span_stretch must be between 0 and 8.")
    t = np.linspace(0, 1, count + 1)
    return (
        t
        if stretch < 1e-8
        else (1 + np.tanh(stretch * (2 * t - 1)) / np.tanh(stretch)) / 2
    )


def corresponding_boundary(points, name, reference, target):
    """Preserve meridional station and cap pitch fraction during core deformation."""
    points = np.asarray(points)
    ref, new = reference[name], target[name]
    if name in ("inlet", "outlet"):
        fraction = (points[:, 0] - ref[0, 0]) / (ref[-1, 0] - ref[0, 0])
        return new[0] + fraction[:, None] * (new[-1] - new[0])
    # A single conformal template gives similar periodic curves at every
    # span station. Transform their actual CAD mesh nodes exactly: projecting
    # them onto the sampled plotting polyline would perturb even an unchanged
    # section and can fold small cells near a strongly curved periodic side.
    scale = (new[-1, 1] - new[0, 1]) / (ref[-1, 1] - ref[0, 1])
    translation = new[0] - scale * ref[0]
    if ref.shape == new.shape and np.allclose(new, ref * scale + translation, rtol=1e-12, atol=1e-10):
        return points * scale + translation
    # Moving a physical cap changes only its extension; stretching the whole
    # reference would move the blade-adjacent joins. Preserve native CAD
    # parameters within each extension/middle segment instead. y is monotone,
    # so vectorized bisection finds those parameters without a nearest-polyline
    # projection, which can otherwise fold very small boundary cells.
    names = reference.get("reference_spline_names") or (
        "inlet_spline", "convergent_spline", "divergent", "outlet_spline")
    if all(key in reference and key in target for key in names):
        result = np.empty_like(points, dtype=float)
        assigned = np.zeros(len(points), dtype=bool)
        offset = new[0, 0] - target["passage_reference"][0, 0]
        for key in names:
            source, destination = reference[key], target[key]
            if isinstance(source, BSpline):
                a, b = source.t[source.k], source.t[-source.k - 1]
                upper, lower = source(np.array([a, b]))[:, 1]
            else:
                a, b = 0., 1.
                upper, lower = source[[0, -1], 1]
            selected = (~assigned & (points[:, 1] <= upper + 1e-9)
                        & (points[:, 1] >= lower - 1e-9))
            if not np.any(selected):
                continue
            if isinstance(source, BSpline):
                low = np.full(selected.sum(), a)
                high = np.full(selected.sum(), b)
                for _ in range(44):
                    middle = (low + high) / 2
                    upstream = source(middle)[:, 1] > points[selected, 1]
                    low = np.where(upstream, middle, low)
                    high = np.where(upstream, high, middle)
                parameter = (low + high) / 2
                result[selected] = destination(parameter)
            else:
                parameter = np.clip((upper - points[selected, 1]) / (upper - lower), 0., 1.)
                result[selected] = destination[0] + parameter[:, None] * (destination[-1] - destination[0])
            result[selected, 0] += offset
            assigned[selected] = True
        if not np.all(assigned):
            raise ValueError("Periodic mesh nodes lie outside the reference CAD segments.")
        return result
    lo, hi = reference["outlet"][0, 1], reference["inlet"][0, 1]
    fraction = (points[:, 1] - lo) / (hi - lo)
    y = target["outlet"][0, 1] + fraction * (
        target["inlet"][0, 1] - target["outlet"][0, 1]
    )
    x = np.interp(y, new[::-1, 1], new[::-1, 0])
    return np.column_stack((x, y))
