# Section-wise design of axial stages

The planar methods design one blade section. An axial stage with a finite blade
height needs the section at each radius. TurboMoC designs a few sections along
the span with the same planar methods, each at its local flow conditions, and
blends them into the 3D blade. This follows the design of the three-dimensional
stage in the TurboExpo 2027 paper: MoC stator sections and vortex rotor sections
at the hub, midspan and tip, connected along the span. The alternative,
extruding the midspan design, matches the design flow only at midspan.

## Stator exit under simple radial equilibrium

Every stator section expands from the same inlet state without losses, so the
stagnation enthalpy $h_0$ and the entropy $s_0$ are uniform at the stator exit.
Simple radial equilibrium balances the radial pressure gradient with the swirl,

$$
\frac{1}{\rho}\frac{\mathrm{d}p}{\mathrm{d}r} = \frac{c_\theta^2}{r}.
$$

On the isentrope $\mathrm{d}h = \mathrm{d}p/\rho$, and with $h = h_0 - c^2/2$
this becomes a relation between velocities only,

$$
\frac{\mathrm{d}}{\mathrm{d}r}\left(\frac{c^2}{2}\right) = -\frac{c_\theta^2}{r}.
$$

The velocity distribution therefore follows from the swirl law alone, for any
equation of state. The fluid model only maps the local speed to the static
state, $(p, T, \rho) = f(h_0 - c^2/2,\ s_0)$. The same relations hold for perfect
gases, real gases and the homogeneous equilibrium mixture.

Three swirl laws are available. Here $\alpha$ is the exit angle from the axial
direction and the subscript $\mathrm{m}$ denotes midspan, where $\alpha_\mathrm{m}$
is the stator metal angle.

| Law | Definition | Velocity distribution |
| --- | --- | --- |
| Constant angle (default) | $\alpha(r) = \alpha_\mathrm{m}$ | $c / c_\mathrm{m} = (r / r_\mathrm{m})^{-\sin^2\alpha_\mathrm{m}}$ |
| Free vortex | $r\, c_\theta$ constant | uniform meridional velocity $c_x$ |
| Vortex exponent | $r^n c_\theta$ constant | $c_x^2 / c_{x,\mathrm{m}}^2 = 1 - \frac{n-1}{n}\tan^2\alpha_\mathrm{m}\left[(r_\mathrm{m}/r)^{2n} - 1\right]$ |

For $n = 0$ (constant swirl) the last relation becomes
$c_x^2 / c_{x,\mathrm{m}}^2 = 1 - 2\tan^2\alpha_\mathrm{m}\ln(r/r_\mathrm{m})$. The
exponent $n = 1$ reproduces the free vortex. If a law gives no real meridional
velocity within the span, the design stops with an error.

One pressure fixes the level of the distribution. With the **hub** anchor, the
stator outlet input is the hub exit pressure. The rotor exit pressure is set to
the same value at every span, which gives an impulse hub section and a reaction
that increases towards the tip but is never negative. With the **midspan**
anchor, the outlet input is the midspan exit pressure and the rotor keeps its
own exit pressure.

## Stator sections

Each stator section is an MoC nozzle designed for its local exit pressure and
exit angle, with the blade settings of the row. The trailing-edge radius of the
hub and tip sections is adjusted so that their physical trailing-edge thickness
equals the midspan value. Each section takes its natural pitch-to-chord ratio at
the row pitch $2\pi r/N$, so the chord varies along the span.

The stator passes the mass flow its throat allows. The throat flux $(\rho V)^*$
is the same at every span, because every section expands along the same
isentrope. The 3D throat mass flow is therefore

$$
\dot m^* = (\rho V)^* N \int_{r_\mathrm{h}}^{r_\mathrm{t}} o(r)\,\mathrm{d}r,
$$

with the throat width $o(r) = (o/s)(r)\, 2\pi r / N$ of the fitted sections. The
throat-to-pitch ratio $o/s$ is interpolated linearly in span between the
sections, as the mesh blends them. The app compares this value with the
same integral over the MoC throat widths, with the midspan extrusion
$(\rho V)^* o_\mathrm{m} N h$, and with exit continuity
$\int 2\pi r \rho c_x\,\mathrm{d}r$, which does not account for the blade
blockage.

## Rotor sections

Each rotor section sits at the same span fraction of the rotor channel. Its
inflow is the exit state of the stator section at that span fraction,
transformed to the relative frame with the local blade speed $U = \Omega r$.
The section is a vortex blade with the wall Mach numbers of the row (or
per-section overrides), the incidence model of the row, and the uniform exit
pressure described above. The leading-edge radius is adjusted so that the
physical leading-edge thickness equals the midspan value. Each section takes
its natural pitch-to-chord ratio at the row pitch. The Kantrowitz starting
check is evaluated for every section.

With the unique-incidence model, a blade cannot impose an inflow angle below
a floor. Below some metal angle, the limiting characteristic starts on the
leading edge, and the imposed angle stops falling with the metal angle: it
stays constant on a circular leading edge and has a shallow minimum on an
elliptic one. A section whose design inflow angle lies below this floor has
no unique incidence. It is built at the floor incidence, the closest match to
the design inflow, and the **Checks** list gives the floor, its mismatch and
the metal angle used. On a circular leading edge this is the largest metal
angle on the constant part. A thinner leading
edge per unit pitch, or a lower relative Mach number, lowers the floor.

## Blending into the 3D blade

The 3D mesh blends the hub, midspan and tip sections piecewise linearly in span
fraction (``meshing.section_morph``). With five sections, the quarter-span
sections are designed and checked, and the mesh still uses three.
