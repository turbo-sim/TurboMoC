"""App view of the section-wise 3D design (``workflows.spanwise``): sidebar settings and the results panel."""
import plotly.graph_objects as go
from dash import dcc, html
from plotly.subplots import make_subplots

from turbo_moc.app import plots
from turbo_moc.app import workflow as flow
from turbo_moc.app.design_statistics import _number, badge
from turbo_moc.configuration import project as projects
from turbo_moc.core import spanwise as law
from turbo_moc.workflows import spanwise

LAW_OPTIONS = [{"label": "Constant exit angle (radial equilibrium)", "value": "constant_angle"},
               {"label": "Free vortex (r c_θ constant)", "value": "free_vortex"},
               {"label": "Vortex exponent (rⁿ c_θ constant)", "value": "vortex_exponent"}]
ANCHOR_OPTIONS = [{"label": "Hub (hub impulse)", "value": "hub"}, {"label": "Midspan", "value": "midspan"}]
# Categorical slots 1-3 of the validated reference palette (hub, midspan, tip); quarter spans are grey and dashed
SECTION_STYLE = {"hub": ("#257de0", "solid"), "mid": ("#f47230", "solid"), "tip": ("#00b894", "solid"),
                 "quarter": ("#8a9aa1", "dash"), "three_quarter": ("#8a9aa1", "dot")}
LABELS = {"hub": "Hub", "quarter": "Quarter span", "mid": "Midspan", "three_quarter": "Three-quarter span",
          "tip": "Tip"}
ASSUMPTIONS = [
    "Simple radial equilibrium at the stator exit with uniform stagnation enthalpy and entropy (isentropic MoC "
    "sections from one inlet state). The swirl law sets the velocities; the fluid model only maps them to states.",
    "The stator outlet input is the exit pressure at the anchor. Each stator section is an MoC nozzle at its local "
    "exit pressure and exit angle, with the row's blade settings and the midspan trailing-edge thickness.",
    "Rotor exit pressure uniform along the span. With the hub anchor it is the hub stator exit pressure (hub impulse, "
    "zero reaction at the hub, positive above), and it replaces the rotor outlet input.",
    "Each rotor section is a vortex blade at its local relative inflow (stator section exit at the same span fraction, "
    "blade speed proportional to radius), with the row's wall Mach numbers (or the overrides), its incidence model and "
    "the midspan leading-edge thickness.",
    "Variable chord: every section has its natural pitch-to-chord ratio at the row pitch 2πr/N.",
    "Throat mass flow (ρV)* N ∫o dr with the spline throat-to-pitch ratio o/s interpolated linearly in span between "
    "the sections, as the 3D mesh blends them; the midspan extrusion is (ρV)* o_mid N h. Exit continuity ∫2πrρc_m dr has no blade blockage.",
    "The 3D mesh blends the hub, midspan and tip sections piecewise linearly. Quarter-span sections (5 sections) are "
    "designed and checked but not meshed.",
]


def controls(project):
    """Machine-level settings group (axial stator or stage only)."""
    machine = project["machine"]
    if machine["geometry_type"] != "axial" or machine["design_mode"] not in ("stator", "stator_rotor"):
        return []
    block = machine.get("spanwise") or {**law.DEFAULTS, "enabled": False}
    ident = lambda path: {"type": "parameter", "row": "", "path": f"spanwise.{path}"}

    def dropdown(path, label, options, value, title):
        return html.Label([html.Span(label), dcc.Dropdown(id=ident(path), options=options, value=value,
                                                          clearable=False, searchable=False)],
                          title=title, className="control")

    def number(path, label, value, title, placeholder=None):
        return html.Label([html.Span(label), dcc.Input(id=ident(path), value=value, type="number", step="any",
                                                       debounce=True, placeholder=placeholder)],
                          title=title, className="control")

    children = [
        dropdown("enabled", "Section-wise design", [{"label": "Yes (hub, midspan, tip)", "value": True},
                                                     {"label": "No (midspan extruded)", "value": False}],
                 block["enabled"], "Yes: the stator (and rotor) jobs design MoC / vortex sections along the span and "
                 "the 3D mesh blends them. No: the midspan design is extruded."),
        dropdown("law", "Stator exit law", LAW_OPTIONS, block["law"],
                 "Swirl distribution at the stator exit under simple radial equilibrium. Constant angle: the stator "
                 "metal angle at every span (TurboExpo 2027). Free vortex: uniform meridional velocity."),
        number("exponent", "Vortex exponent n", block["exponent"],
               "Vortex exponent law only: rⁿ c_θ constant (1 free vortex, 0 constant swirl, −1 forced vortex)."),
        dropdown("anchor", "Pressure anchor", ANCHOR_OPTIONS, block["anchor"],
                 "Where the stator outlet input applies. Hub: the rotor exit pressure equals the hub stator exit "
                 "pressure (hub impulse, no negative reaction). Midspan: the outlet input is the midspan pressure."),
        dropdown("sections", "Designed sections", [{"label": "3 (hub, midspan, tip)", "value": 3},
                                                   {"label": "5 (with quarter spans)", "value": 5}],
                 block["sections"], "Quarter-span sections are designed and checked; the mesh blends three."),
    ]
    if machine["design_mode"] == "stator_rotor":
        overrides = block.get("rotor_wall_mach") or {}
        fields = []
        for name in ("hub", "tip", "quarter", "three_quarter"):
            for key in law.WALL_MACH:
                suffix = " (5 sections)" if name in ("quarter", "three_quarter") else ""
                fields.append(number(f"rotor_wall_mach.{name}.{key}", f"{LABELS[name]} {key}{suffix}",
                                     (overrides.get(name) or {}).get(key), "Empty: the rotor row's own value.",
                                     "rotor value"))
        children.append(html.Details([html.Summary("Rotor wall Mach numbers per section"), *fields,
                                      html.Small("Empty fields use the rotor row's M_lower / M_upper (midspan).")],
                                     open=bool(overrides), className="nested-field-group"))
    children.append(html.Small(
        "The stator outlet pressure is the exit pressure at the anchor; the midspan MoC uses the law's midspan "
        "pressure. With the hub anchor the rotor exit pressure is the hub stator exit pressure."))
    return [html.Details([html.Summary("Spanwise 3D design"), html.Details(
        [html.Summary("Section-wise design"), *children], open=True, className="field-group")],
        open=True, className="settings design spanwise-settings")]


def _table(head, rows):
    return html.Div(html.Table([
        html.Thead(html.Tr([html.Th([name, html.Br(), html.Small(unit)]) for name, unit in head])),
        html.Tbody([html.Tr([html.Td(cell if isinstance(cell, str) else _number(cell)) for cell in row])
                    for row in rows])], className="stats-table stations"), className="stats-scroll")


def _section(title, subtitle, body, status=None):
    return html.Section([html.Div([html.Div([html.H4(title), html.Small(subtitle)]), badge(status) if status else None],
                                  className="stats-card-header"), body], className="stats-card")


def distributions(stator, rotor):
    """Small multiples against span fraction: exit pressure, Mach numbers, flow angles, rotor starting margin."""
    figure = make_subplots(rows=2, cols=2, horizontal_spacing=0.12, vertical_spacing=0.16, subplot_titles=(
        "Stator exit pressure [kPa]", "Mach number [-]", "Flow angle [deg]", "Rotor starting margin [-]"))
    figure.update_layout(template="plotly_white", font=plots.APP_FONT, height=520, margin=dict(l=55, r=20, t=40, b=45),
                         legend=dict(orientation="h", y=-0.12), hovermode="x unified")
    figure.update_annotations(font=dict(size=12, color="#233c46"))

    def line(row, col, x, y, name, color, dash="solid"):
        figure.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers", line=dict(color=color, width=2,
                                    dash=dash), marker=dict(size=8, line=dict(color="white", width=2)),
                                    legendgroup=name, showlegend=name not in {t.name for t in figure.data}),
                         row=row, col=col)

    if stator:
        eta = [item["eta"] for item in stator["sections"]]
        line(1, 1, eta, [item["exit_state"]["p"] / 1e3 for item in stator["sections"]], "Stator exit", "#257de0")
        line(1, 2, eta, [item["exit_state"]["M"] for item in stator["sections"]], "Stator exit", "#257de0")
        line(2, 1, eta, [item["alpha_deg"] for item in stator["sections"]], "Stator exit", "#257de0")
    if rotor:
        eta = [item["eta"] for item in rotor["sections"]]
        line(1, 2, eta, [item["M_rel"] for item in rotor["sections"]], "Rotor inlet (relative)", "#f47230")
        line(2, 1, eta, [item["beta_rel_deg"] for item in rotor["sections"]], "Rotor inlet (relative)", "#f47230")
        line(2, 1, eta, [item["beta_metal_in"] for item in rotor["sections"]], "Rotor metal inlet", "#f47230", "dash")
        line(2, 2, eta, [item["starting_margin"] for item in rotor["sections"]], "Rotor inlet (relative)", "#f47230")
        figure.add_hline(y=1.0, line=dict(color="#9c3b2e", width=1, dash="dot"), row=2, col=2)
    for row in (1, 2):
        for col in (1, 2):
            figure.update_xaxes(title_text="Span fraction [-]" if row == 2 else None, range=[-0.04, 1.04],
                                showline=True, mirror=True, linecolor="#526d79", gridcolor="#e4ebee", row=row, col=col)
            figure.update_yaxes(showline=True, mirror=True, linecolor="#526d79", gridcolor="#e4ebee", row=row, col=col)
    return figure


def overlay(stator, rotor):
    """Hub, midspan and tip sections, LE at the origin, physical mm (blade-to-blade plane)."""
    panels = [(name, summary) for name, summary in (("Stator sections", stator), ("Rotor sections", rotor)) if summary]
    figure = make_subplots(rows=1, cols=len(panels), subplot_titles=[name for name, _ in panels],
                           horizontal_spacing=0.1)
    figure.update_layout(template="plotly_white", font=plots.APP_FONT, height=420, margin=dict(l=55, r=20, t=40, b=45),
                         legend=dict(orientation="h", y=-0.15))
    figure.update_annotations(font=dict(size=12, color="#233c46"))
    shown = set()
    for col, (_, summary) in enumerate(panels, start=1):
        for item in summary["sections"]:
            contour = item.get("contour_mm")
            if contour is None:
                try:
                    contour = spanwise.rotor_contour(item)
                except (OSError, ValueError, KeyError):
                    continue
            x, y = zip(*contour, contour[0])
            color, dash = SECTION_STYLE[item["name"]]
            label = LABELS[item["name"]]
            figure.add_trace(go.Scatter(x=x, y=y, mode="lines", name=label, legendgroup=label,
                                        showlegend=label not in shown, line=dict(color=color, width=2, dash=dash),
                                        hovertemplate=f"{label}<br>%{{x:.2f}}, %{{y:.2f}} mm<extra></extra>"),
                             row=1, col=col)
            shown.add(label)
        figure.update_xaxes(title_text="Tangential [mm]", showline=True, mirror=True, linecolor="#526d79",
                            gridcolor="#e4ebee", row=1, col=col)
        figure.update_yaxes(title_text="Meridional [mm]" if col == 1 else None, showline=True, mirror=True,
                            linecolor="#526d79", gridcolor="#e4ebee", scaleanchor=f"x{'' if col == 1 else col}",
                            row=1, col=col)
    return figure


def panel(project, registry):
    """Results of the section-wise design, or a short explanation."""
    if spanwise.settings(project) is None:
        return [html.Small("Section-wise design is off for this machine (Machine setup · Spanwise 3D design). "
                           "The 3D geometry extrudes the midspan design.", className="message")]
    stator = rotor = None
    notes, status = [], {}
    for row in projects.active_rows(project):
        reference = (registry or {}).get(row["id"], {}).get("nozzle")
        try:
            config = flow.resolved_configuration(project, row["id"], registry)
            current = flow.current(reference, flow.keys(config, reference)["nozzle"])
            if not current:
                raise ValueError("compute the blade design for the current inputs.")
            if row["role"] == "stator":
                stator = flow.get_spanwise_stator(config, reference)
                if stator is None:
                    raise ValueError("the job has no spanwise sections; compute the stator MoC again.")
            elif not (config.get("rotor_source") or {}).get("spanwise"):
                notes.append("Rotor: manual inlet, so the midspan rotor is extruded. Couple the rotor inlet to the "
                             "stator exit for section-wise rotor blades.")
                continue
            else:
                rotor = spanwise.read_summary(flow.directory(reference))
                if rotor is None:
                    raise ValueError("the job has no spanwise sections; compute the rotor blade again.")
                source = config["rotor_source"]["spanwise"]
                if source.get("replaced_outlet"):
                    notes.append(f"Rotor exit pressure {source['outlet_pressure'] / 1e3:.4g} kPa = hub stator exit "
                                 "pressure (hub impulse); the rotor outlet input is not used.")
            status[row["role"]] = "current"
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            notes.append(f"{row['role'].title()}: {exc}")
    content = []
    if stator:
        rule = {"constant_angle": "constant exit angle", "free_vortex": "free vortex",
                "vortex_exponent": f"vortex exponent n = {stator['law']['exponent']:g}"}[stator["law"]["law"]]
        flows = [("Exit continuity ∫2πrρc_m dr (no blockage) [kg/s]", stator["annulus_mass_flow"]),
                 ("Throat, MoC throat width [kg/s]", stator.get("throat_mass_flow_moc")),
                 ("Throat, spline sections [kg/s]", stator.get("throat_mass_flow")),
                 ("Throat, midspan extrusion [kg/s]", stator.get("midspan_extrusion_mass_flow")),
                 ("Anchor pressure [kPa]", stator["anchor_pressure"] / 1e3),
                 ("Exit pressure rise hub → tip [%]", 100 * stator["pressure_rise"])]
        rows = [(LABELS[item["name"]], item["radius_mm"], item["exit_state"]["p"] / 1e3, item["alpha_deg"],
                 item["exit_state"]["M"], item["pitch_chord"], item["chord_mm"], item["leading_edge_mm"],
                 item["trailing_edge_mm"], 100 * item["throat_fit_error"] if "throat_fit_error" in item else None)
                for item in stator["sections"]]
        content.append(html.Div([
            _section("Stator sections", f"MoC at each span · {rule} · {stator['law']['anchor']} anchor", _table(
                [("Section", ""), ("r", "mm"), ("p exit", "kPa"), ("α", "deg"), ("M exit", "–"), ("s/c", "–"),
                 ("Chord", "mm"), ("LE", "mm"), ("TE", "mm"), ("Throat fit", "%")], rows), status.get("stator")),
            _section("3D mass flow", "Choked stator throat vs exit continuity", html.Table(html.Tbody(
                [html.Tr([html.Td(name), html.Td(_number(value))]) for name, value in flows]),
                className="stats-table"))], className="stats-columns"))
    if rotor:
        rows = [(LABELS[item["name"]], item["radius_mm"], item["U"], item["M_rel"], item["beta_rel_deg"],
                 item["incidence"], item["beta_out"], item["M_lower"], item["M_upper"], item["pitch_chord"],
                 item["chord_mm"], item["leading_edge_mm"], item["trailing_edge_mm"], item["starting_margin"],
                 "yes" if item["starts"] else "no") for item in rotor["sections"]]
        content.append(_section("Rotor sections", f"Vortex blades at each span · exit pressure "
                                f"{rotor['outlet_pressure'] / 1e3:.4g} kPa", _table(
            [("Section", ""), ("r", "mm"), ("U", "m/s"), ("M_rel", "–"), ("β_rel", "deg"), ("Incidence", "deg"),
             ("β out", "deg"), ("M_lower", "–"), ("M_upper", "–"), ("s/c", "–"), ("Chord", "mm"), ("LE", "mm"),
             ("TE", "mm"), ("Margin", "–"), ("Starts", "")], rows), status.get("rotor")))
    messages = spanwise.checks(stator) + spanwise.checks(rotor) if (stator or rotor) else []
    if stator or rotor:
        graph = lambda figure, height: dcc.Graph(figure=figure, config={"displaylogo": False},
                                                 style={"height": f"{height}px"})
        content.append(html.Div([
            _section("Spanwise distributions", "Designed sections", graph(distributions(stator, rotor), 520)),
            _section("Sections", "Leading edge at the origin, physical mm", graph(overlay(stator, rotor), 420))],
            className="stats-columns even"))
    content.append(html.Section([
        html.Div(html.H4("Assumptions"), className="stats-card-header"),
        html.Ul([html.Li(text) for text in ASSUMPTIONS], className="stats-notes"),
        *([html.Ul([html.Li(text) for text in notes], className="stats-notes")] if notes else []),
        *([html.Div(html.H4("Checks"), className="stats-card-header stats-subheader"),
           html.Ul([html.Li(text) for text in messages], className="stats-notes warning")] if messages else []),
    ], className="stats-card"))
    return content
