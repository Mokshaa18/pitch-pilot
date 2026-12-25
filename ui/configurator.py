"""The Samsung-style configurator tab: inputs on the left, live result on the right."""
import pandas as pd
import streamlit as st

from engine.calculator import SPECS, allowed_pitches, fit_wall
from engine.specs import panels_per_cabinet

from ui.config_logic import (
    MODE_FIT, MODE_MANUAL, MODE_RESOLUTION, RESOLUTION_PRESETS,
    build_configuration, from_metres, spec_rows, to_metres,
)
from ui.preview import build_preview
from ui.report import build_pdf

MODES = {
    "Fit the wall": MODE_FIT,
    "Set columns × rows": MODE_MANUAL,
    "Target resolution": MODE_RESOLUTION,
}


def _length_input(label, default_m, unit, key):
    """A number box in the chosen unit; returns metres. Key includes the unit,
    so switching m <-> ft shows a converted default instead of a stale number."""
    value = st.number_input(f"{label} ({unit})", min_value=0.1, step=0.1, format="%.2f",
                            value=round(from_metres(default_m, unit), 2), key=f"{key}_{unit}")
    return to_metres(value, unit)


def _inputs():
    """Left panel. Returns everything build_configuration needs, plus the unit."""
    with st.container(border=True):
        st.markdown("##### 1 · Wall")
        unit = "m" if st.radio("Unit", ["Metre", "Feet"], horizontal=True) == "Metre" else "ft"
        wall_w = _length_input("Width", 15.0, unit, "wall_w")
        wall_h = _length_input("Height", 6.0, unit, "wall_h")

    with st.container(border=True):
        st.markdown("##### 2 · Viewing distance")
        known = st.toggle("I know the closest viewing distance", value=True)
        distance = _length_input("Closest viewer", 4.0, unit, "distance") if known else None

    with st.container(border=True):
        st.markdown("##### 3 · Display")
        cab = SPECS["cabinet"]
        across, down = panels_per_cabinet(SPECS)
        st.caption(f"Cabinet {cab['width_mm']:g} × {cab['height_mm']:g} mm ({across} × {down} panels)")
        pitches = [entry["pitch_mm"] for entry in SPECS["pitches"]]
        allowed = allowed_pitches(distance)
        default = pitches.index(max(allowed)) if allowed else len(pitches) - 1
        pitch = st.selectbox(
            "Pixel pitch", pitches, index=default,
            format_func=lambda p: f"P{p:g} mm" + ("" if p in allowed else "  (too coarse for this distance)"),
        )

        mode = MODES[st.radio("Screen size", list(MODES))]
        cols = rows = target = None
        if mode == MODE_MANUAL:
            try:
                fit_cols, fit_rows = fit_wall(wall_w, wall_h)
            except ValueError:
                fit_cols, fit_rows = 1, 1
            left, right = st.columns(2)
            cols = left.number_input("Columns", min_value=1, step=1, value=fit_cols)
            rows = right.number_input("Rows", min_value=1, step=1, value=fit_rows)
        elif mode == MODE_RESOLUTION:
            choice = st.selectbox("Resolution", list(RESOLUTION_PRESETS) + ["Custom"])
            if choice == "Custom":
                left, right = st.columns(2)
                target = (left.number_input("Width (px)", min_value=1, value=3840, step=10),
                          right.number_input("Height (px)", min_value=1, value=2160, step=10))
            else:
                target = RESOLUTION_PRESETS[choice]

    inputs = dict(wall_width_m=wall_w, wall_height_m=wall_h, pitch_mm=pitch, mode=mode,
                  cols=cols, rows=rows, target_px=target, viewing_distance_m=distance)
    return inputs, unit


def _results(config, unit):
    """Right panel: picture, headline numbers, warnings, full specs and the PDF."""
    st.plotly_chart(build_preview(config, unit), use_container_width=True,
                    config={"displayModeBar": False})

    grid, res = config["grid"], config["resolution"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Configuration", f"{grid['cols']} × {grid['rows']}")
    m2.metric("Resolution", f"{res['width']} × {res['height']}")
    m3.metric("Diagonal", f"{config['diagonal_inches']} in")
    m4.metric("Cabinets", grid["cabinets"])

    for warning in config["warnings"]:
        st.warning(warning)

    with st.container(border=True):
        st.markdown("##### Specifications")
        table = pd.DataFrame(spec_rows(config, unit), columns=["Item", "Value"])
        st.dataframe(table, hide_index=True, use_container_width=True)

    st.download_button("⬇ Download PDF spec sheet", data=build_pdf(config, unit),
                       file_name="pitchpilot-configuration.pdf", mime="application/pdf",
                       type="primary")


def render_configurator():
    """Draw the whole tab. Called from app.py."""
    left, right = st.columns([1, 2], gap="large")
    with left:
        inputs, unit = _inputs()
    with right:
        try:
            config = build_configuration(**inputs)
        except ValueError as error:
            st.error(str(error))
            return
        _results(config, unit)