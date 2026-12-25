import plotly.graph_objects as go

from ui.config_logic import from_metres

PERSON_HEIGHT_M = 1.7
WALL_COLOUR = "#E6E9EE"
SCREEN_COLOUR = "#16233A"
GRID_COLOUR = "#3C5A80"
OVERFLOW_COLOUR = "#C0392B"


def _add_person(fig, x_right_m):
    """A simple 1.7 m person standing on the floor, left of the wall."""
    h = PERSON_HEIGHT_M
    head = 0.12 * h
    x0 = x_right_m - 0.45
    fig.add_shape(type="circle", x0=x0 + 0.1, x1=x0 + 0.1 + head * 0.85,
                  y0=h - head, y1=h, fillcolor="#8A94A6", line_width=0)
    fig.add_shape(type="rect", x0=x0 + 0.05, x1=x0 + 0.1 + head * 0.85 + 0.05,
                  y0=0.45 * h, y1=h - head - 0.03, fillcolor="#8A94A6", line_width=0)
    fig.add_shape(type="rect", x0=x0 + 0.08, x1=x0 + 0.1 + head * 0.85 + 0.02,
                  y0=0, y1=0.45 * h, fillcolor="#A3ACBB", line_width=0)


def build_preview(config, unit="m"):
    """Front view: grey wall, dark screen centred on it, one line per cabinet edge."""
    wall_w = config["wall_mm"]["width"] / 1000
    wall_h = config["wall_mm"]["height"] / 1000
    screen_w = config["size_mm"]["width"] / 1000
    screen_h = config["size_mm"]["height"] / 1000
    cols, rows = config["grid"]["cols"], config["grid"]["rows"]

    x0 = (wall_w - screen_w) / 2
    y0 = (wall_h - screen_h) / 2
    fig = go.Figure()

    fig.add_shape(type="rect", x0=0, y0=0, x1=wall_w, y1=wall_h,
                  fillcolor=WALL_COLOUR, line=dict(color="#C5CBD3", width=1), layer="below")
    fig.add_shape(type="line", x0=-1.2, x1=wall_w + 0.3, y0=0, y1=0,
                  line=dict(color="#9AA3B2", width=2))
    fig.add_shape(type="rect", x0=x0, y0=y0, x1=x0 + screen_w, y1=y0 + screen_h,
                  fillcolor=SCREEN_COLOUR,
                  line=dict(color=OVERFLOW_COLOUR if not config["fits_wall"] else SCREEN_COLOUR, width=2))

    grid_line = dict(color=GRID_COLOUR, width=0.6)
    for c in range(1, cols):
        x = x0 + c * screen_w / cols
        fig.add_shape(type="line", x0=x, x1=x, y0=y0, y1=y0 + screen_h, line=grid_line)
    for r in range(1, rows):
        y = y0 + r * screen_h / rows
        fig.add_shape(type="line", x0=x0, x1=x0 + screen_w, y0=y, y1=y, line=grid_line)

    _add_person(fig, x_right_m=-0.15)

    def label(metres):
        return f"{from_metres(metres, unit):.2f} {unit}"

    fig.add_annotation(x=x0 + screen_w / 2, y=y0 + screen_h, yshift=14, showarrow=False,
                       text=f"Screen {label(screen_w)}", font=dict(size=13, color="#16233A"))
    fig.add_annotation(x=x0 + screen_w, y=y0 + screen_h / 2, xshift=12, showarrow=False,
                       textangle=-90, text=label(screen_h), font=dict(size=13, color="#16233A"))
    fig.add_annotation(x=wall_w / 2, y=0, yshift=-14, showarrow=False,
                       text=f"Wall {label(wall_w)} × {label(wall_h)}",
                       font=dict(size=12, color="#5B6B7C"))
    fig.add_annotation(x=x0 + screen_w / 2, y=y0 + screen_h / 2, showarrow=False,
                       text=f"{cols} × {rows} cabinets<br>"
                            f"{config['resolution']['width']} × {config['resolution']['height']} px",
                       font=dict(size=15, color="white"))

    left = min(-1.3, x0 - 0.3)
    right = max(wall_w, x0 + screen_w) + 0.6
    top = max(wall_h, y0 + screen_h, PERSON_HEIGHT_M) + 0.5
    bottom = min(-0.6, y0 - 0.3)
    fig.update_xaxes(range=[left, right], visible=False)
    fig.update_yaxes(range=[bottom, top], visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=10, b=0),
                      plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
    return fig