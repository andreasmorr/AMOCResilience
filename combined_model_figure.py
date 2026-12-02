"""
combined_model_figure.py  –  The four model figures in one page-width figure.

Each row shows one model, in the order of the manuscript (3-box, Boussinesq,
CLIMBER-X, PlaSim-LSG). The columns are the four panels of that model's own
figure: AMOC strength at the lower and at the higher CO2 level, then the
salinity plane at the same two levels. Row k thus holds panels (a)-(d) of the
individual model figure, relabelled consecutively ((a)-(d), (e)-(h), ...).

Nothing is recomputed here. Every model plotter writes a panel record beside
its paper figure (see "Panel records" in amoc_plot_style.py): the data,
colours and limits of everything it drew, and the SHA256 of the PNG it saved
with it. This script redraws the four records with the same drawing
primitives, with thinner lines and smaller markers to suit the smaller panels,
and keeps the fonts of all paper figures. A record that does not belong to
the PNG beside it, e.g. one left over from an earlier rendering, is refused.

Run from the workspace root after the four model figures are up to date:

    python AMOCBox/scripts/plotting_paper.py
    python AMOCBoussinesq/scripts/plotting_paper.py
    bash AMOCClimberX/scripts/regenerate_paper_figure_on_foote.sh
    python AMOCPlaSim/scripts/plotting_paper.py
    python combined_model_figure.py

Outputs plots/combined_model_figure.png (+ .pdf, + .json provenance) and its
copy in paper/figures/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from amoc_plot_style import (
    FONT_SIZE, FIGURE_WIDTH, LEGEND_HEIGHT, COL_ZERO, AMOC_LABEL, TIME_LABEL,
    PANEL_RECORD_SUFFIX, load_panel_record, draw_panel_record, png_pixels_sha256,
    add_panel_label, add_paper_legend, save_paper_figure,
)
from paper_figures import FIGURES, publish_paper_figure

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "plots" / "combined_model_figure.png"

# Row label and registered paper figure of each model, in manuscript order.
MODELS = (
    ("3-box", "amocbox_paper.png"),
    ("Boussinesq", "boussinesq_paper.png"),
    ("CLIMBER-X", "climberx_paper.png"),
    ("PlaSim-LSG", "plasim_paper.png"),
)

# ---------------------------------------------------------------------------
# Geometry (inches): the width of the model figures and about their height
# ---------------------------------------------------------------------------
ROW_HEIGHT  = 0.925  # height of every panel: cropped figure as high as a model figure (5.7 in)
PHASE_WIDTH = 1.04   # salinity-plane panels
LEFT        = 0.60   # model names, shared AMOC label and AMOC tick labels
TS_GAP      = 0.22   # between the time-series columns: "2000" | "0"
BLOCK_GAP   = 0.68   # "2000" overhang, shared salinity label, salinity tick labels
PHASE_GAP   = 0.12
RIGHT       = 0.24   # cropped away; sets the cropped width (see below)
TOP         = 0.19   # panel labels and CO2 levels above the first row
ROW_GAP     = 0.36   # x tick labels of one row + panel labels of the next
BOTTOM      = 0.36   # x tick labels and shared x labels below the last row
TS_WIDTH    = (FIGURE_WIDTH - LEFT - TS_GAP - BLOCK_GAP - 2 * PHASE_WIDTH - PHASE_GAP
               - RIGHT) / 2
# Figures are cropped to their content and included at \textwidth. With these
# margins the cropped combined figure is as wide as the model figures
# (6.18-6.24 in), so its 7-8 pt text appears at the same size on the page.

ROW_LABEL_X    = 0.07   # centre of the rotated model names
AMOC_LABEL_X   = 0.25   # centre of the shared AMOC label
PHASE_LABEL_DX = 0.455  # shared salinity label, left of the salinity panels
X_LABEL_DY     = 0.22   # top of the shared x labels, below the last row

# Panels are about half the size of those in the model figures, so lines are
# drawn thinner and markers smaller; fonts keep the sizes of all paper figures.
LINE_SCALE   = 0.7
MARKER_SCALE = 0.5     # marker area
# A 0.05 g/kg neighbourhood spans < 1 pt here; draw it as a ring of this radius.
MIN_NEIGHBOURHOOD_PT = 1.8

# Shared labels. The models' own figures name their readout depths, which
# differ (caption); colours mean the same state type in every row.
PHASE_XLABEL = "North Atlantic salinity (g/kg)"
PHASE_YLABEL = "Tropical Atlantic salinity (g/kg)"
STATE_ORDER = ("on", "off", "alt", "edge", "unresolved")
STATE_LABELS = {"on": "On state", "off": "Off state", "alt": "Two-cell state",
                "edge": "Edge state", "unresolved": "Unresolved"}
ELEMENT_ORDER = ("equilibrium", "neighbourhood", "initial", "region", "trajectory")
MAX_TICK_LABELS = 5    # per salinity axis; the recorded step is doubled until it fits
MAX_TIME_LABELS = 3    # per time axis (0, 1000, 2000 model years; PlaSim 0, 200, 400)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_records() -> list[Path]:
    return [(ROOT / FIGURES[figure]).with_suffix(PANEL_RECORD_SUFFIX) for _, figure in MODELS]


def load_checked(path: Path) -> dict:
    """Load a record and check that it belongs to the PNG saved beside it."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing panel record {path}\nRe-run that model's plotting script (it writes "
            "the record beside its figure with the current amoc_plot_style.py).")
    record = load_panel_record(path)
    png = path.parent / record["meta"]["figure"]
    # Compared by decoded pixels: PNG metadata (matplotlib version) may differ.
    if not png.is_file() or png_pixels_sha256(png) != record["meta"]["png_pixels_sha256"]:
        raise ValueError(
            f"Panel record {path.name} does not belong to the current {png.name}; "
            "re-run that model's plotting script so that figure and record match.")
    record["png"] = png
    return record


def make_figure(nrows: int):
    """Axes of the combined figure: per row two time-series and two salinity panels."""
    height = TOP + nrows * ROW_HEIGHT + (nrows - 1) * ROW_GAP + BOTTOM + LEGEND_HEIGHT
    fig = plt.figure(figsize=(FIGURE_WIDTH, height))
    lefts = [LEFT, LEFT + TS_WIDTH + TS_GAP]
    phase_left = lefts[1] + TS_WIDTH + BLOCK_GAP
    lefts += [phase_left, phase_left + PHASE_WIDTH + PHASE_GAP]
    widths = [TS_WIDTH, TS_WIDTH, PHASE_WIDTH, PHASE_WIDTH]
    rows = []
    for r in range(nrows):
        bottom = LEGEND_HEIGHT + BOTTOM + (nrows - 1 - r) * (ROW_HEIGHT + ROW_GAP)
        rows.append([fig.add_axes([left / FIGURE_WIDTH, bottom / height,
                                   width / FIGURE_WIDTH, ROW_HEIGHT / height])
                     for left, width in zip(lefts, widths)])
    return fig, rows


def fitted_step(step: float, lo: float, hi: float, max_labels: int = MAX_TICK_LABELS) -> float:
    """*step*, doubled until at most *max_labels* ticks fall within [lo, hi]."""
    while np.floor(hi / step + 1e-9) - np.ceil(lo / step - 1e-9) + 1 > max_labels:
        step *= 2
    return step


def format_row(axes, finish: dict, first_letter: int) -> None:
    ts_axes, phase_axes = axes[:2], axes[2:]
    t_max = finish["time_max"]
    # The model figures' time ticks (every 500 years; PlaSim 100), thinned.
    step = fitted_step(500.0 if t_max >= 2000 else t_max / 5, 0.0, t_max, MAX_TIME_LABELS)
    for c, ax in enumerate(ts_axes):
        ax.xaxis.set_major_locator(mticker.MultipleLocator(step))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(step / 2))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        lo, hi = ax.get_ylim()
        if lo < 0 < hi:
            ax.axhline(0.0, color=COL_ZERO, lw=0.5 * LINE_SCALE, zorder=1)
        if c:
            ax.tick_params(labelleft=False)
    tick_step = finish.get("phase_tick_step")
    for c, ax in enumerate(phase_axes):
        if tick_step is not None:
            for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
                axis.set_major_locator(mticker.MultipleLocator(fitted_step(tick_step, *limits)))
        if c:
            ax.tick_params(labelleft=False)
    titles = finish["titles"] * 2   # time series, then salinity plane, at the same CO2
    for k, (ax, title) in enumerate(zip(axes, titles)):
        add_panel_label(ax, f"({chr(ord('a') + first_letter + k)})")
        ax.set_title(title, loc="right", fontsize=FONT_SIZE)


def combined_legend(records, enlarged: bool):
    """Union of the models' legend entries; a state type has one colour and label."""
    labels, custom = {}, []
    for record in records:
        for label, key in record["meta"]["finish"]["states"]:
            if isinstance(key, str):
                labels.setdefault(key, set()).add(label)
            elif (label, tuple(key)) not in custom:
                custom.append((label, tuple(key)))
    states = [(next(iter(labels[key])) if len(labels[key]) == 1 else STATE_LABELS[key], key)
              for key in STATE_ORDER if key in labels] + custom
    texts = {}
    for record in records:
        for element in record["meta"]["finish"]["elements"]:
            kind, text = (element, None) if isinstance(element, str) else element
            texts.setdefault(kind, set()).add(text)
    elements = []
    for kind in ELEMENT_ORDER:
        if kind not in texts:
            continue
        if kind == "neighbourhood" and enlarged:
            elements.append((kind, "State neighbourhood"))
        elif len(texts[kind]) == 1 and None not in texts[kind]:
            elements.append((kind, next(iter(texts[kind]))))
        else:
            elements.append(kind)
    return states, elements


def render(record_paths, output: Path) -> dict:
    records = [load_checked(path) for path in record_paths]
    fig, rows = make_figure(len(records))
    enlarged = False
    for r, (record, axes) in enumerate(zip(records, rows)):
        if record["meta"]["ncols"] != 2:
            raise ValueError(f"Expected two CO2 columns in {record['path']}")
        drawn = draw_panel_record(record, axes[:2], axes[2:], line_scale=LINE_SCALE,
                                  marker_scale=MARKER_SCALE,
                                  min_neighbourhood_pt=MIN_NEIGHBOURHOOD_PT)
        enlarged |= drawn["neighbourhood_enlarged"]
        format_row(axes, record["meta"]["finish"], 4 * r)

    # Model names and the labels shared by all rows.
    width, height = fig.get_figwidth(), fig.get_figheight()
    for (name, _), axes in zip(MODELS, rows):
        box = axes[0].get_position()
        fig.text(ROW_LABEL_X / width, (box.y0 + box.y1) / 2, name, rotation=90,
                 ha="center", va="center", fontsize=FONT_SIZE, fontweight="bold")
    top, bottom = rows[0][0].get_position().y1, rows[-1][0].get_position().y0
    middle = (top + bottom) / 2
    fig.text(AMOC_LABEL_X / width, middle, AMOC_LABEL, rotation=90, ha="center", va="center")
    phase_left = rows[0][2].get_position().x0
    fig.text(phase_left - PHASE_LABEL_DX / width, middle, PHASE_YLABEL, rotation=90,
             ha="center", va="center")
    label_y = bottom - X_LABEL_DY / height
    for first, last, text in ((0, 1, TIME_LABEL), (2, 3, PHASE_XLABEL)):
        x = (rows[-1][first].get_position().x0 + rows[-1][last].get_position().x1) / 2
        fig.text(x, label_y, text, ha="center", va="top")

    states, elements = combined_legend(records, enlarged)
    left, right = rows[0][0].get_position().x0, rows[0][3].get_position().x1
    add_paper_legend(fig, states, elements, anchor=((left + right) / 2, LEGEND_HEIGHT / 2 / height),
                     line_scale=LINE_SCALE, marker_scale=MARKER_SCALE)

    png, pdf = save_paper_figure(fig, output)
    plt.close(fig)
    provenance = {
        "figure": png.name,
        "layout": "rows: models; columns: AMOC at lower/higher CO2, salinity plane at lower/higher CO2",
        "line_scale": LINE_SCALE, "marker_area_scale": MARKER_SCALE,
        "neighbourhoods_enlarged_to_pt": MIN_NEIGHBOURHOOD_PT if enlarged else None,
        "models": {
            name: {"panel_record": str(record["path"]), "panel_record_sha256": record["sha256"],
                   "model_figure": str(record["png"]),
                   "model_figure_pixels_sha256": record["meta"]["png_pixels_sha256"],
                   "rendered_with_matplotlib": record["meta"]["matplotlib"],
                   "co2_titles": record["meta"]["finish"]["titles"]}
            for (name, _), record in zip(MODELS, records)
        },
        "script_sha256": sha256(Path(__file__).resolve()),
        "style_sha256": sha256(ROOT / "amoc_plot_style.py"),
        "outputs": {png.name: sha256(png), pdf.name: sha256(pdf)},
    }
    png.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", nargs=len(MODELS), type=Path, metavar="RECORD",
                        help="Panel records in model order (default: beside the registered "
                             "model figures). Other records are never published.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-publish", action="store_true",
                        help="Do not copy the figure into the paper repository.")
    args = parser.parse_args()
    records = args.records if args.records is not None else default_records()
    render(records, args.output)
    print(f"Figure saved: {args.output} (+ .pdf, .json)")
    canonical = (args.records is None
                 and args.output.resolve().with_suffix(".png") == OUTPUT.resolve())
    if canonical and not args.no_publish:
        publish_paper_figure(OUTPUT)


if __name__ == "__main__":
    main()
