import pandas as pd
import streamlit as st

from engine import calculator
from engine.specs import panels_per_cabinet

SIZES = range(2, 13)  # 2 x 2 up to 12 x 12 cabinets, as in the company's table

# Same colours as the company's table: Full HD green, 4K pink, 8K blue
STANDARD_COLOURS = {
    "1920 × 1080": "#D9EAD3",
    "3840 × 2160": "#F4CCE8",
    "7680 × 4320": "#CFE2F3",
}


def _pitches_coarse_first(specs):
    return sorted((entry for entry in specs["pitches"]), key=lambda e: e["pitch_mm"], reverse=True)


def pitch_table(specs):
    """One row per pitch: pixels per panel and per cabinet."""
    across, down = panels_per_cabinet(specs) if "panel" in specs else (None, None)
    rows = []
    for entry in _pitches_coarse_first(specs):
        row = {"Pitch (mm)": f"{entry['pitch_mm']:g}"}
        if across:
            row["Panel pixels (W × H)"] = f"{entry['pixels_w'] // across} × {entry['pixels_h'] // down}"
        row["Cabinet pixels (W × H)"] = f"{entry['pixels_w']} × {entry['pixels_h']}"
        rows.append(row)
    return pd.DataFrame(rows)


def size_table(specs, sizes=SIZES):
    """Columns are square screens (2 × 2 ...); rows are size, diagonal,
    the resolution at each pitch, and area."""
    columns = {}
    for n in sizes:
        grid = calculator.describe_grid(n, n, specs)
        column = {
            "Size W × H (mm)": f"{grid['size_mm']['width']:g} × {grid['size_mm']['height']:g}",
            "Diagonal (in)": f"{round(grid['diagonal_inches'])}",
        }
        for entry in _pitches_coarse_first(specs):
            width, height = calculator.resolution(n, n, entry["pitch_mm"], specs)
            column[f"P{entry['pitch_mm']:g} resolution"] = f"{width} × {height}"
        column["Area (m²)"] = f"{grid['area_m2']:.2f}"
        columns[f"{n} × {n}"] = column
    return pd.DataFrame(columns)


def _colour(value):
    colour = STANDARD_COLOURS.get(value)
    return f"background-color: {colour}; color: #1B2333; font-weight: 600" if colour else ""


def render_reference(specs):
    """Draw the tab. Called from app.py."""
    cabinet = specs["cabinet"]
    st.markdown("##### Cabinet reference data")
    if specs.get("source"):
        st.caption(specs["source"])

    facts = [f"**Cabinet:** {cabinet['width_mm']:g} × {cabinet['height_mm']:g} mm"]
    if "panel" in specs:
        across, down = panels_per_cabinet(specs)
        panel = specs["panel"]
        facts.append(f"**Panel:** {panel['width_mm']:g} × {panel['height_mm']:g} mm "
                     f"({across} × {down} panels per cabinet)")
    rule = specs["viewing_distance_rule"]["max_pitch_mm_per_metre"]
    facts.append(f"**Viewing rule:** largest pitch (mm) = closest viewer (m) × {rule:g}")
    st.markdown("  \n".join(facts))

    st.dataframe(pitch_table(specs), hide_index=True)

    st.markdown("##### Screen size in cabinets, size in mm, diagonal and resolution")
    st.dataframe(size_table(specs).style.map(_colour), use_container_width=True)
    st.caption("Green = Full HD (1920 × 1080) · Pink = 4K (3840 × 2160) · Blue = 8K (7680 × 4320). "
               "Every value is calculated by the same engine as the configurator and chat.")