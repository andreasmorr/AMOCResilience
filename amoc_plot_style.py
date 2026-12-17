"""
amoc_plot_style.py  –  Shared design system for all AMOC resilience paper figures.

Every manuscript figure imports its fonts, colours, line styles and layout from
here, so a design decision is made once and holds across the paper. The four
model figures (3-box, Boussinesq, CLIMBER-X, PlaSim-LSG) additionally share
their complete drawing grammar through the helpers below:

    fig, axes_top, axes_bottom = make_paper_figure()
    plot_equilibrium_level(ax_top, q_on, COL_ON)
    plot_amoc_timeseries(ax_top, t, q, TRAJ_COLORS[k])
    plot_basin_map(ax_bot, x, y, labels, [BASIN_ON_FILL, BASIN_OFF_FILL])
    plot_phase_trajectory(ax_bot, s_north, s_trop, TRAJ_COLORS[k])
    plot_neighbourhood(ax_bot, centre, 0.05, COL_ON)
    finish_model_figure(fig, axes_top, axes_bottom, titles, xlabel, ylabel,
                        states=[("On state", "on"), ("Off state", "off")])
    save_paper_figure(fig, path)

While a model figure is drawn, these helpers also record what they draw.
save_paper_figure() writes that record beside the PNG as "<name>.panels.npz",
and combined_model_figure.py redraws the four records as one figure (see
"Panel records" below).

Design rules (following the Copernicus/EGU figure guidelines):
  * Colours are safe for colour-vision deficiencies and each has one job:
    blue/red/wine mark AMOC states, the four trajectory colours only identify
    example trajectories, and no red/green pair is used.
  * Legends are drawn inside the figure, so captions need not describe
    colours or line styles.
  * Panel labels "(a)", "(b)", ... sit outside the upper-left axes corner, so
    they never cover data and are in the same place in every figure.
  * Text and mathematics use one Times-like serif (STIX, bundled with
    matplotlib, hence identical on laptops and the HPC), matching the
    manuscript body.
  * Every figure is also written as a vector PDF with embedded TrueType fonts.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, Rectangle

# ---------------------------------------------------------------------------
# Typography and global rcParams
# ---------------------------------------------------------------------------

# Figures are drawn at the preprint \textwidth (≈ 6.3 in on A4 with 2.5 cm
# margins) and included at that width, so these sizes land on the page as is.
FONT_SIZE        = 8.0   # axis labels, column titles
TICK_SIZE        = 7.0   # tick labels
LEGEND_SIZE      = 7.0   # legends
PANEL_LABEL_SIZE = 8.5   # bold "(a)", "(b)", ...
ANNOTATION_SIZE  = 6.5   # in-panel annotations (smallest text in the paper)


def apply_style() -> None:
    """Apply the paper rcParams globally (also called once at import)."""
    matplotlib.rcParams.update({
        # One Times-like serif for text *and* mathematics, so that labels such
        # as "CO$_2$" or "yr$^{-1}$" do not mix two typefaces.
        "font.family":        "serif",
        "font.serif":         ["STIXGeneral", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset":   "stix",
        "axes.unicode_minus": True,
        "font.size":          FONT_SIZE,
        "axes.titlesize":     FONT_SIZE,
        "axes.labelsize":     FONT_SIZE,
        "xtick.labelsize":    TICK_SIZE,
        "ytick.labelsize":    TICK_SIZE,
        "legend.fontsize":    LEGEND_SIZE,
        "figure.titlesize":   FONT_SIZE,
        # Spacing
        "axes.titlepad":      3.0,
        "axes.labelpad":      2.5,
        "xtick.major.pad":    2.0,
        "ytick.major.pad":    2.0,
        # Lines, spines and ticks
        "lines.linewidth":      1.0,
        "lines.solid_capstyle": "round",
        "axes.linewidth":       0.6,
        "xtick.major.width":    0.6,
        "ytick.major.width":    0.6,
        "xtick.minor.width":    0.4,
        "ytick.minor.width":    0.4,
        "xtick.major.size":     3.0,
        "ytick.major.size":     3.0,
        "xtick.minor.size":     1.8,
        "ytick.minor.size":     1.8,
        "axes.edgecolor":       "#1A1A1A",
        "xtick.color":          "#1A1A1A",
        "ytick.color":          "#1A1A1A",
        "text.color":           "#1A1A1A",
        "axes.labelcolor":      "#1A1A1A",
        # Legends: frameless and compact
        "legend.frameon":       False,
        "legend.handlelength":  1.8,
        "legend.handleheight":  0.8,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.4,
        "legend.borderaxespad": 0.3,
        # Output
        "figure.dpi":         150,
        "savefig.dpi":        300,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype":       42,   # embedded TrueType fonts (journal requirement)
        "ps.fonttype":        42,
    })


apply_style()

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
# Checked with the Machado et al. (2009) protan/deutan simulation in OKLab:
# state and trajectory colours stay >= 10 ΔE apart under both deficiencies
# (the three state colours among themselves >= 14) and >= 15 ΔE for normal
# vision.

# AMOC states — the only colours that carry physical meaning.
COL_ON   = "#2166AC"   # AMOC-on / reference state (blue)
COL_OFF  = "#D6604D"   # AMOC-off, reversed or collapsed state (red)
COL_ALT  = "#882255"   # another stable circulation, e.g. two-cell state (wine)
COL_EDGE = "#1A1A1A"   # edge state (near-black)

# Pale basin fills: the state colour mixed with white at a fixed strength.
FILL_STRENGTH = 0.24


def tint(color: str, strength: float = FILL_STRENGTH) -> str:
    """Mix *color* with white; *strength* is the share of the colour."""
    rgb = np.asarray(mcolors.to_rgb(color))
    return mcolors.to_hex(strength * rgb + (1.0 - strength))


BASIN_ON_FILL         = tint(COL_ON)
BASIN_OFF_FILL        = tint(COL_OFF)
BASIN_ALT_FILL        = tint(COL_ALT)
BASIN_UNRESOLVED_FILL = "#DCDCDC"   # sampled, outcome not attributed to a state
BASIN_INVALID_FILL    = "#8C8C8C"

# Example trajectories: identity only, deliberately outside the state hues.
TRAJ_COLORS = ["#1A1A1A", "#8C510A", "#D19900", "#35978F"]  # black, brown, gold, teal

# Perturbed initial conditions shared by the 3-box, Boussinesq and CLIMBER-X
# figures, in the order of TRAJ_COLORS: (ΔS North Atlantic, ΔS Tropical
# Atlantic) in g/kg relative to each model's reference on state. Models with a
# perturbation grid use the nearest grid point (Boussinesq: 4/19 g/kg spacing,
# so ±1.58 g/kg; CLIMBER-X: 0.5 g/kg spacing, so ±1.5 g/kg). The lower-right
# perturbation sits on the bottom edge of the ±2 g/kg window.
PAPER_PERTURBATIONS_PSU = ((-1.6, 1.6), (1.6, 1.6), (-1.6, -1.6), (1.6, -2.0))
# The 3-box model starts its lower-right example slightly higher, at -1.8 g/kg,
# inside the on-state basin at 448 ppm (whose edge lies near -1.9 g/kg there).
BOX_PERTURBATIONS_PSU = PAPER_PERTURBATIONS_PSU[:3] + ((1.6, -1.8),)


def nearest_grid_indices(amplitudes, perturbations=PAPER_PERTURBATIONS_PSU):
    """Index pairs (i_north, i_tropical) of the grid points nearest to *perturbations*."""
    amplitudes = np.asarray(amplitudes, dtype=float)
    return [(int(np.argmin(np.abs(amplitudes - north))),
             int(np.argmin(np.abs(amplitudes - tropical))))
            for north, tropical in perturbations]


# Neutral ink for legend keys that describe a symbol rather than a state.
COL_NEUTRAL = "#595959"
COL_ZERO    = "#B8B8B8"   # 0 Sv reference line
COL_SAMPLED_EDGE = "#8C8C8C"   # frame of a sampled perturbation window

# Synthesis figure: one identity colour per model, in hues that carry no other
# meaning in the paper. Hue gives the model class: green for the idealised
# models, magenta-purple for the Earth system models; the first model of each
# pair in the manuscript is the lighter shade. Same simulation as above: the
# four colours stay >= 21 ΔE apart under normal, protan and deutan vision,
# >= 14 ΔE from every state colour and >= 12 ΔE from every trajectory colour,
# with hues >= 44° from the state hues. CLIMBER-X and PlaSim also carry markers.
COL_BOX      = "#71A428"   # light green   – 3-box model
COL_BOUS     = "#42601D"   # dark green    – Boussinesq
COL_CLIMBERX = "#A769D0"   # light magenta – CLIMBER-X
COL_PLASIM   = "#52187E"   # dark magenta  – PlaSim-LSG

# ---------------------------------------------------------------------------
# Line and marker styles
# ---------------------------------------------------------------------------

LW_TRAJ         = 1.1    # time-series trajectory
LW_TRAJ_PHASE   = 1.0    # phase-plane trajectory
LW_ENSEMBLE     = 0.5    # members of a trajectory ensemble (PlaSim)
ALPHA_ENSEMBLE  = 0.45
LW_ATTRACTOR    = 1.4    # state neighbourhood circle / region outline
LS_ATTRACTOR    = "-"
ALPHA_ATTRACTOR = 1.0
LW_EQUIL        = 0.9    # equilibrium AMOC strength
LS_EQUIL        = (0, (4.0, 2.0))
ALPHA_EQUIL     = 1.0
IC_SIZE         = 16     # initial-condition marker area (pt^2)
IC_EDGE_COLOR   = "white"
IC_EDGE_LW      = 0.5

# ---------------------------------------------------------------------------
# Four-panel model figure: layout (inches)
# ---------------------------------------------------------------------------

PANEL_SIZE    = 2.75   # width of every panel = height of the phase panels
TOP_HEIGHT    = 1.35   # height of the time-series row
LEFT_MARGIN   = 0.55   # y tick labels + y label
RIGHT_MARGIN  = 0.05
TOP_MARGIN    = 0.25   # column titles / panel labels above the top row
BOT_MARGIN    = 0.42   # x tick labels + x label of the bottom row
LEGEND_HEIGHT = 0.46   # two legend rows below the figure (states / symbols)
H_GAP         = 0.62   # x labels of the top row + panel labels of the bottom row
W_GAP         = 0.22   # between columns: keeps the "2000" and "0" time labels apart

# Common time axis of the AMOC time series in all four model figures.
TIME_MAX_YEARS = 2000
TIME_TICK_STEP = 500
TIME_LABEL     = "Time (model years)"
AMOC_LABEL     = "AMOC strength (Sv)"


def make_paper_figure(
    ncols: int = 2,
    panel_size: float = PANEL_SIZE,
    top_height: float = TOP_HEIGHT,
    left_margin: float = LEFT_MARGIN,
    right_margin: float = RIGHT_MARGIN,
    top_margin: float = TOP_MARGIN,
    bot_margin: float = BOT_MARGIN,
    h_gap: float = H_GAP,
    w_gap: float = W_GAP,
    sharey_bottom: bool = True,
    sharey_top: bool = True,
    legend_height: float = LEGEND_HEIGHT,
) -> tuple:
    """Create the standard model figure: time series above square phase panels.

    All four model figures use this function unchanged, so their panels have
    identical absolute sizes and positions. Room for the two legend rows is
    reserved below the bottom row (see :func:`add_paper_legend`).

    Returns ``(fig, axes_top, axes_bottom)``.
    """
    fig_w = left_margin + ncols * panel_size + (ncols - 1) * w_gap + right_margin
    fig_h = legend_height + bot_margin + panel_size + h_gap + top_height + top_margin
    fig = plt.figure(figsize=(fig_w, fig_h))

    def fx(x): return x / fig_w
    def fy(y): return y / fig_h

    bottom_y = legend_height + bot_margin
    top_y = bottom_y + panel_size + h_gap

    axes_bottom = []
    for c in range(ncols):
        share = axes_bottom[0] if (sharey_bottom and c > 0) else None
        ax = fig.add_axes([fx(left_margin + c * (panel_size + w_gap)), fy(bottom_y),
                           fx(panel_size), fy(panel_size)], sharey=share)
        axes_bottom.append(ax)

    axes_top = []
    for c in range(ncols):
        share = axes_top[0] if (sharey_top and c > 0) else None
        ax = fig.add_axes([fx(left_margin + c * (panel_size + w_gap)), fy(top_y),
                           fx(panel_size), fy(top_height)], sharey=share)
        axes_top.append(ax)

    # Where add_paper_legend() centres the legend (figure fractions).
    fig._amoc_legend_anchor = (
        fx(left_margin + (ncols * panel_size + (ncols - 1) * w_gap) / 2),
        fy(legend_height / 2),
    )
    # Record the drawing for the combined model figure (see "Panel records").
    fig._amoc_panels = _PanelRecorder(ncols)
    for c in range(ncols):
        axes_top[c]._amoc_slot = f"top{c}"
        axes_bottom[c]._amoc_slot = f"bottom{c}"
    return fig, axes_top, axes_bottom


# ---------------------------------------------------------------------------
# Labels and titles
# ---------------------------------------------------------------------------

def add_panel_label(ax, label: str, fontsize: float = PANEL_LABEL_SIZE, **_legacy) -> None:
    """Bold panel label "(a)" just outside the upper-left corner of *ax*.

    Drawn as the axes' left title, so it never overlaps data and constrained
    layouts reserve room for it. Legacy position keywords are ignored so that
    every figure places its labels identically.
    """
    ax.set_title(label, loc="left", fontsize=fontsize, fontweight="bold")


def label_panels(axes, first: str = "a") -> None:
    """Label *axes* in order "(a)", "(b)", ... starting at letter *first*."""
    for k, ax in enumerate(axes):
        add_panel_label(ax, f"({chr(ord(first) + k)})")


def co2_title(ppm: float) -> str:
    """Column title for a prescribed CO2 level, identical in every figure."""
    return f"CO$_2$ = {ppm:.0f} ppm"


def degree_formatter(axis: str = "lat"):
    """Tick formatter "45° N" / "0°" / "45° S" (Copernicus: space before N/S/E/W)."""
    pos, neg = ("N", "S") if axis == "lat" else ("E", "W")

    def _fmt(value, _):
        value = float(value)
        if np.isclose(value, 0.0):
            return "0°"
        return f"{abs(value):g}° {pos if value > 0 else neg}"

    return mticker.FuncFormatter(_fmt)


# ---------------------------------------------------------------------------
# Drawing primitives shared by the four model figures
# ---------------------------------------------------------------------------

def plot_amoc_timeseries(ax, time, amoc, color, *, lw: float = LW_TRAJ,
                         alpha: float = 1.0, zorder: float = 3):
    """One AMOC(t) trajectory in the time-series row."""
    (line,) = ax.plot(time, amoc, color=color, lw=lw, alpha=alpha, zorder=zorder)
    _record(ax, "timeseries", x=time, y=amoc, color=color, lw=lw, alpha=alpha, zorder=zorder)
    return line


def plot_equilibrium_level(ax, value: float, color: str, *, lw: float = LW_EQUIL):
    """Dashed horizontal line at an equilibrium AMOC strength.

    Drawn above the trajectories, so it stays visible where they converge on it.
    """
    _record(ax, "equilibrium", value=value, color=color, lw=lw)
    return ax.axhline(value, color=color, lw=lw, ls=LS_EQUIL,
                      alpha=ALPHA_EQUIL, zorder=4)


def plot_basin_map(ax, x, y, labels, fills, *, outline: bool = True,
                   outline_lw: float = 0.5):
    """Shade sampled initial conditions by outcome.

    *x*, *y* are the 1-D cell-centre coordinates (g/kg) of the sampling grid and
    *labels* an array of shape (len(x), len(y)) of indices into *fills*;
    NaN or negative entries stay blank. The mesh is rasterised in the PDF.
    With *outline*, a thin frame marks the edge of the sampled window, so
    unsampled parts of a shared axis read as such.
    """
    _record(ax, "basin", x=x, y=y, labels=labels, fills=list(fills), outline=outline,
            outline_lw=outline_lw)
    labels = np.asarray(labels, dtype=float)
    labels = np.where(labels < 0, np.nan, labels)
    cmap = mcolors.ListedColormap(list(fills))
    norm = mcolors.BoundaryNorm(np.arange(-0.5, len(fills) + 0.5), cmap.N)
    X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float), indexing="ij")
    mesh = ax.pcolormesh(X, Y, labels, cmap=cmap, norm=norm, shading="nearest",
                         zorder=0, linewidth=0, antialiased=False, rasterized=True)
    if outline:
        x0, x1, y0, y1 = grid_extent(x, y)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                               edgecolor=COL_SAMPLED_EDGE, lw=outline_lw, zorder=1))
    return mesh


def grid_extent(x, y) -> tuple[float, float, float, float]:
    """Outer cell edges (x0, x1, y0, y1) of a regular cell-centre grid."""
    x = np.unique(np.asarray(x, float))
    y = np.unique(np.asarray(y, float))
    dx = float(np.median(np.diff(x))) if x.size > 1 else 0.0
    dy = float(np.median(np.diff(y))) if y.size > 1 else 0.0
    return x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2


PHASE_PAD_PSU = 0.1   # margin around the sampled window, so edge markers stay whole


def union_limits(extents, pad: float = PHASE_PAD_PSU):
    """Shared (xlim, ylim) covering several (x0, x1, y0, y1) extents, plus *pad*."""
    extents = np.asarray(list(extents), float)
    return ((extents[:, 0].min() - pad, extents[:, 1].max() + pad),
            (extents[:, 2].min() - pad, extents[:, 3].max() + pad))


def plot_phase_trajectory(ax, x, y, color, *, lw: float = LW_TRAJ_PHASE,
                          alpha: float = 1.0, start: bool = True, zorder: float = 3,
                          ic_size: float = IC_SIZE, ic_edge_lw: float = IC_EDGE_LW):
    """Trajectory in the salinity plane, with its initial condition marked."""
    x, y = np.asarray(x), np.asarray(y)
    _record(ax, "phase", x=x, y=y, color=color, lw=lw, alpha=alpha, start=start,
            zorder=zorder, ic_size=ic_size, ic_edge_lw=ic_edge_lw)
    (line,) = ax.plot(x, y, color=color, lw=lw, alpha=alpha, zorder=zorder)
    if start:
        ax.scatter([x[0]], [y[0]], s=ic_size, color=color, zorder=5,
                   edgecolors=IC_EDGE_COLOR, linewidths=ic_edge_lw)
    return line


def plot_neighbourhood(ax, centre, radius: float, color: str, *, zorder: float = 4,
                       lw: float = LW_ATTRACTOR, min_radius_pt: float | None = None):
    """Circular state neighbourhood (radius in g/kg) in the salinity plane.

    With *min_radius_pt*, a neighbourhood smaller than that on the page is
    drawn as a ring of this radius in points instead (for small panels, where
    the true circle would shrink to a dot). Call it after the axes limits are
    fixed. Returns the line; its ``enlarged`` attribute tells which was drawn.
    """
    _record(ax, "neighbourhood", centre=[float(centre[0]), float(centre[1])],
            radius=radius, color=color, zorder=zorder, lw=lw)
    rx = ry = radius
    enlarged = False
    if min_radius_pt is not None:
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        bbox = ax.get_position()
        width_pt = bbox.width * ax.figure.get_figwidth() * 72.0
        height_pt = bbox.height * ax.figure.get_figheight() * 72.0
        if radius * width_pt / abs(x1 - x0) < min_radius_pt:
            rx = min_radius_pt * abs(x1 - x0) / width_pt
            ry = min_radius_pt * abs(y1 - y0) / height_pt
            enlarged = True
    theta = np.linspace(0.0, 2.0 * np.pi, 200)
    line = ax.plot(centre[0] + rx * np.cos(theta), centre[1] + ry * np.sin(theta),
                   color=color, lw=lw, ls=LS_ATTRACTOR,
                   alpha=ALPHA_ATTRACTOR, zorder=zorder)[0]
    line.enlarged = enlarged
    return line


def plot_region_outline(ax, x, y, color: str, *, zorder: float = 4,
                        lw: float = LW_ATTRACTOR):
    """Closed outline of a fitted state region (e.g. a covariance ellipse)."""
    _record(ax, "region", x=x, y=y, color=color, zorder=zorder, lw=lw)
    return ax.plot(x, y, color=color, lw=lw, ls=LS_ATTRACTOR,
                   alpha=ALPHA_ATTRACTOR, zorder=zorder)[0]


# ---------------------------------------------------------------------------
# Axes formatting and legend
# ---------------------------------------------------------------------------

def format_time_axes(axes_top, ylabel: str = AMOC_LABEL,
                     t_max: float = TIME_MAX_YEARS, ylim=None) -> None:
    """Time axis 0–t_max model years; only the left panel is y-labelled.

    Call after all data are drawn: a thin 0 Sv reference line is added when
    the (shared) y-range spans zero. *ylim* fixes the AMOC range, e.g. to keep
    brief initial transients from compressing the rest of the panel.
    """
    step = TIME_TICK_STEP if t_max >= 4 * TIME_TICK_STEP else t_max / 5
    for c, ax in enumerate(axes_top):
        ax.set_xlim(0, t_max)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(step))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(step / 2))
        ax.set_xlabel(TIME_LABEL)
        lo, hi = ax.get_ylim()
        if lo < 0 < hi:
            ax.axhline(0.0, color=COL_ZERO, lw=0.5, zorder=1)
        if c == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(labelleft=False)


def format_phase_axes(axes_bottom, xlabel: str, ylabel: str, *,
                      tick_step: float | None = 1.0, xlim=None, ylim=None) -> None:
    """Salinity-plane axes: the same labels and tick spacing in every model figure."""
    for c, ax in enumerate(axes_bottom):
        ax.set_aspect("auto")
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if tick_step is not None:
            ax.xaxis.set_major_locator(mticker.MultipleLocator(tick_step))
            ax.yaxis.set_major_locator(mticker.MultipleLocator(tick_step))
        ax.set_xlabel(xlabel)
        if c == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(labelleft=False)


STATE_KEYS = {
    "on":         (COL_ON, BASIN_ON_FILL),
    "off":        (COL_OFF, BASIN_OFF_FILL),
    "alt":        (COL_ALT, BASIN_ALT_FILL),
    "edge":       (COL_EDGE, tint(COL_EDGE, 0.12)),
    "unresolved": ("#9A9A9A", BASIN_UNRESOLVED_FILL),
}


def state_handle(color: str, fill: str | None = None, *, line_scale: float = 1.0) -> Patch:
    """Legend key of a state: its basin fill framed in its line colour."""
    return Patch(facecolor=fill if fill is not None else tint(color),
                 edgecolor=color, linewidth=LW_ATTRACTOR * line_scale)


def element_handle(kind: str, label: str | None = None, *, line_scale: float = 1.0,
                   marker_scale: float = 1.0):
    """Legend key and default text for a symbol whose meaning is state-independent.

    *line_scale* and *marker_scale* (marker area) match the keys to figures
    drawn with thinner lines and smaller markers, such as the combined figure.
    """
    ls, ms = line_scale, np.sqrt(marker_scale)
    if kind == "equilibrium":
        return (Line2D([], [], color=COL_NEUTRAL, lw=LW_EQUIL * ls, ls=LS_EQUIL),
                label or "Equilibrium AMOC strength")
    if kind == "neighbourhood":
        return (Line2D([], [], color=COL_NEUTRAL, lw=0, marker="o", markersize=5.5 * ms,
                       markerfacecolor="none", markeredgewidth=LW_ATTRACTOR * ls),
                label or "0.05 g/kg neighbourhood")
    if kind == "region":
        return Line2D([], [], color=COL_NEUTRAL, lw=LW_ATTRACTOR * ls), label or "State region"
    if kind == "initial":
        return (Line2D([], [], color=COL_NEUTRAL, lw=0, marker="o", markersize=4.5 * ms,
                       markeredgecolor=IC_EDGE_COLOR, markeredgewidth=IC_EDGE_LW * ls),
                label or "Initial condition")
    if kind == "trajectory":
        return Line2D([], [], color=COL_NEUTRAL, lw=LW_TRAJ * ls), label or "Trajectory"
    # Latitude–depth sections (supplement); the constants are defined below.
    if kind == "streamline_positive":
        return (Line2D([], [], color=COL_CONTOUR, lw=2 * LW_CONTOUR),
                label or "Clockwise overturning")
    if kind == "streamline_negative":
        return (Line2D([], [], color=COL_CONTOUR, lw=2 * LW_CONTOUR, ls=LS_CONTOUR_NEG),
                label or "Anticlockwise overturning")
    if kind == "section":
        return (Line2D([], [], color=COL_SECTION_MARK, lw=LW_SECTION_MARK, ls=LS_SECTION_MARK),
                label or "26° N section")
    raise ValueError(f"Unknown legend element: {kind}")


class _EllipseHandler:
    """Small hollow ellipse as the legend key of a fitted state region."""

    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        x0, y0 = handlebox.xdescent, handlebox.ydescent
        w, h = handlebox.width, handlebox.height
        patch = Ellipse((x0 + w / 2, y0 + h / 2), w * 0.8, h * 1.1,
                        facecolor="none", edgecolor=orig_handle.get_color(),
                        lw=orig_handle.get_linewidth(), transform=handlebox.get_transform())
        handlebox.add_artist(patch)
        return patch


LEGEND_ROW_SPACING = 0.19   # inches between the state row and the symbol row


def _legend_entries(states, elements, line_scale: float = 1.0, marker_scale: float = 1.0):
    state_entries, element_entries, handler_map = [], [], {}
    for label, key in states:
        color, fill = STATE_KEYS[key] if isinstance(key, str) else key
        state_entries.append((state_handle(color, fill, line_scale=line_scale), label))
    for element in elements:
        kind, label = (element, None) if isinstance(element, str) else element
        handle, text = element_handle(kind, label, line_scale=line_scale,
                                      marker_scale=marker_scale)
        if kind == "region":
            handler_map[handle] = _EllipseHandler()
        element_entries.append((handle, text))
    return state_entries, element_entries, handler_map


def add_paper_legend(fig, states=(), elements=(), *, anchor=None, single_row: bool = False,
                     line_scale: float = 1.0, marker_scale: float = 1.0):
    """Legend below the panels: state colours in one row, symbols in a second.

    *states*: ``(label, key)`` pairs, key in :data:`STATE_KEYS` or a
    ``(line_colour, fill_colour)`` tuple. *elements*: kinds understood by
    :func:`element_handle`, or ``(kind, label)`` pairs. The split into "what
    the colours mean" and "what the symbols mean" is the same in every
    model figure. With *single_row*, all entries share one row.
    """
    state_entries, element_entries, handler_map = _legend_entries(
        states, elements, line_scale, marker_scale)
    if anchor is None:
        anchor = getattr(fig, "_amoc_legend_anchor", (0.5, 0.02))
    rows = ([state_entries + element_entries] if single_row
            else [row for row in (state_entries, element_entries) if row])
    dy = LEGEND_ROW_SPACING / fig.get_figheight()
    offsets = [0.0] if len(rows) == 1 else [dy / 2, -dy / 2]
    legends = []
    for entries, offset in zip(rows, offsets):
        handles, labels = zip(*entries)
        legend = fig.legend(handles, labels, loc="center", ncol=len(handles),
                            bbox_to_anchor=(anchor[0], anchor[1] + offset),
                            handler_map=handler_map, borderpad=0.1)
        legends.append(legend)
    return legends


def finish_model_figure(fig, axes_top, axes_bottom, titles, xlabel: str, ylabel: str,
                        *, states=(), elements=("equilibrium", "neighbourhood", "initial"),
                        phase_tick_step: float | None = 1.0, phase_xlim=None,
                        phase_ylim=None, time_max: float = TIME_MAX_YEARS,
                        amoc_ylim=None) -> None:
    """Apply the shared grammar of the four model figures in one call.

    Column titles, time axes (0–2000 model years unless *time_max* is given),
    salinity-plane axes, panel labels (a)–(d) and the legend row are identical
    in all four figures.
    """
    for ax, title in zip(axes_top, titles):
        ax.set_title(title, loc="center")
    format_time_axes(axes_top, t_max=time_max, ylim=amoc_ylim)
    format_phase_axes(axes_bottom, xlabel, ylabel, tick_step=phase_tick_step,
                      xlim=phase_xlim, ylim=phase_ylim)
    label_panels([*axes_top, *axes_bottom])
    add_paper_legend(fig, states, elements)
    recorder = getattr(fig, "_amoc_panels", None)
    if recorder is not None:
        recorder.finish = {
            "titles": [str(title) for title in titles],
            "xlabel": xlabel, "ylabel": ylabel,
            "states": [[label, key if isinstance(key, str) else list(key)]
                       for label, key in states],
            "elements": [element if isinstance(element, str) else list(element)
                         for element in elements],
            "phase_tick_step": phase_tick_step, "time_max": time_max,
        }


# ---------------------------------------------------------------------------
# Latitude–depth sections (supplementary state figures)
# ---------------------------------------------------------------------------
# The supplementary figures of the Boussinesq and CLIMBER-X states show fields
# as latitude–depth sections. They share the page width, margins, legend row and
# annotation size of the model figures, and the helpers below fix their panel
# geometry, colour bars, streamline contours and in-panel labels.

FIGURE_WIDTH     = LEFT_MARGIN + 2 * PANEL_SIZE + W_GAP + RIGHT_MARGIN   # as the model figures
SECTION_HEIGHT   = 1.60   # height of a section panel (in)
SECTION_GAP      = 0.14   # between sections that share a colour bar
CBAR_WIDTH       = 0.08
CBAR_PAD         = 0.07
CBAR_LABEL_SPACE = 0.50   # colour-bar tick labels and label, before the next panel
SECTION_X_SPACE  = 0.42   # x tick labels + x label below a section row
LEGEND_ROW_HEIGHT = 0.24  # a single legend row below the panels

COL_CONTOUR      = "#4D4D4D"           # streamlines drawn over a filled field
LW_CONTOUR       = 0.4
LS_CONTOUR_NEG   = (0, (3.0, 1.6))
COL_SECTION_MARK = "#1A1A1A"           # the 26° N readout section
LS_SECTION_MARK  = (0, (1.0, 1.6))
LW_SECTION_MARK  = 0.7

# Colour maps: overturning in the customary AMOC convention (clockwise, i.e.
# northern sinking, red; anticlockwise blue), salinity sequential, anomalies
# diverging brown (saltier) / green (fresher), all safe for colour-vision
# deficiencies.
CMAP_STREAMFUNCTION = "RdBu_r"
CMAP_SALINITY       = "viridis"
CMAP_ANOMALY        = "BrBG_r"


def section_row(fig, bottom: float, groups, panel_width: float, *,
                left: float = LEFT_MARGIN, height: float = SECTION_HEIGHT):
    """Axes for one row of sections, grouped by the colour bar they share.

    *groups* lists the number of panels per colour bar, e.g. ``(3,)`` or
    ``(2, 1)``. Positions are in inches from the lower-left figure corner, as in
    :func:`make_paper_figure`. Returns ``(axes, colour_bar_axes)``.
    """
    fig_w, fig_h = fig.get_figwidth(), fig.get_figheight()
    axes, bars, x = [], [], left
    for n in groups:
        for k in range(n):
            axes.append(fig.add_axes([x / fig_w, bottom / fig_h,
                                      panel_width / fig_w, height / fig_h]))
            x += panel_width + (SECTION_GAP if k < n - 1 else 0.0)
        x += CBAR_PAD
        bars.append(fig.add_axes([x / fig_w, bottom / fig_h,
                                  CBAR_WIDTH / fig_w, height / fig_h]))
        x += CBAR_WIDTH + CBAR_LABEL_SPACE
    return axes, bars


def section_panel_width(groups, *, width: float = FIGURE_WIDTH, left: float = LEFT_MARGIN,
                        right: float = RIGHT_MARGIN) -> float:
    """Panel width that fills *width* with the colour-bar groups of :func:`section_row`."""
    n_panels = sum(groups)
    fixed = (left + right + sum((n - 1) * SECTION_GAP for n in groups)
             + len(groups) * (CBAR_PAD + CBAR_WIDTH) + (len(groups) - 1) * CBAR_LABEL_SPACE
             + 0.40)   # tick labels and label of the last colour bar
    return (width - fixed) / n_panels


def section_centre(axes) -> float:
    """Horizontal figure fraction at the centre of a panel row (legend anchor)."""
    return 0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1)


def format_section_axes(axes, *, lat_lim, depth_max: float, lat_ticks, lat_minor=None,
                        depth_step: float = 1000.0) -> None:
    """Latitude axis in degrees and depth increasing downwards; only the first panel
    carries the depth label."""
    for c, ax in enumerate(axes):
        ax.set_xlim(*lat_lim)
        ax.set_ylim(depth_max, 0.0)
        ax.set_xticks(lat_ticks)
        if lat_minor is not None:
            ax.set_xticks(lat_minor, minor=True)
        ax.xaxis.set_major_formatter(degree_formatter("lat"))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(depth_step))
        ax.set_xlabel("Latitude")
        if c == 0:
            ax.set_ylabel("Depth (m)")
        else:
            ax.tick_params(labelleft=False)


def fill_section(ax, x, z, field, levels, cmap, **kwargs):
    """Filled field without the white seams some PDF renderers show between levels."""
    shading = ax.contourf(x, z, field, levels=levels, cmap=cmap, **kwargs)
    try:   # matplotlib >= 3.8: the ContourSet is itself a collection
        shading.set_edgecolor("face")
    except AttributeError:
        for collection in shading.collections:
            collection.set_edgecolor("face")
    return shading


def draw_streamlines(ax, x, z, psi, step: float, *, limit: float | None = None,
                     zero: bool = False, color: str = COL_CONTOUR,
                     linewidth: float = LW_CONTOUR):
    """Streamfunction contours every *step*: positive solid, negative dashed.

    The zero contour is drawn only on request, and only inside the domain, so it
    marks a separating streamline rather than tracing the closed boundary.
    *color* and *linewidth* default to the shared section style; a figure whose
    filled field is dark (e.g. salinity) can pass stronger values.
    """
    psi = np.ma.masked_invalid(np.asarray(psi, float))
    limit = float(np.nanmax(np.abs(psi))) if limit is None else limit
    levels = np.arange(step, limit + step / 2, step)
    if levels.size:
        ax.contour(x, z, psi, levels=levels, colors=color, linewidths=linewidth,
                   linestyles="solid")
        ax.contour(x, z, psi, levels=-levels[::-1], colors=color,
                   linewidths=linewidth, linestyles=[LS_CONTOUR_NEG])
    if zero:
        inner = psi[1:-1, 1:-1]
        ax.contour(np.asarray(x)[1:-1], np.asarray(z)[1:-1], inner, levels=[0.0],
                   colors=color, linewidths=linewidth * 1.5, linestyles="solid")


def mark_section(ax, latitude: float = 26.0):
    """Dotted line at the latitude of the AMOC readout."""
    return ax.axvline(latitude, color=COL_SECTION_MARK, lw=LW_SECTION_MARK,
                      ls=LS_SECTION_MARK, zorder=4)


def annotate_section(ax, text: str, *, loc: str = "lower right"):
    """Short in-panel label (e.g. the AMOC strength) on a translucent white box."""
    x, ha = (0.96, "right") if "right" in loc else (0.04, "left")
    y, va = (0.04, "bottom") if "lower" in loc else (0.96, "top")
    return ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=ANNOTATION_SIZE,
                   zorder=6, bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                       edgecolor="none", alpha=0.85))


def section_colorbar(fig, mappable, cax, label: str, ticks=None):
    bar = fig.colorbar(mappable, cax=cax, ticks=ticks)
    bar.set_label(label)
    bar.outline.set_linewidth(0.6)
    bar.ax.tick_params(width=0.6, length=2.5)
    return bar


def save_paper_figure(fig, path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Write *path* as PNG (the manuscript asset) and a vector PDF beside it.

    A model figure (made with :func:`make_paper_figure` and completed with
    :func:`finish_model_figure`) also gets its panel record, "<name>.panels.npz".
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = path.with_suffix(".png"), path.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    record = write_panel_record(fig, png)
    if record is not None:
        print(f"Panel record saved: {record}")
    return png, pdf


def savefig_pdf(fig, path) -> None:
    """Save a vector PDF (kept for older callers)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf")
    print(f"Figure saved: {path}")


# ---------------------------------------------------------------------------
# Panel records: what a model figure draws, for the combined model figure
# ---------------------------------------------------------------------------
# A figure made with make_paper_figure() records every call of the drawing
# primitives above (data, colours, line widths, markers), the labels and legend
# passed to finish_model_figure() and, when saved, the final limits of each
# panel. save_paper_figure() writes this record beside the PNG as
# "<name>.panels.npz", together with the SHA256 of that PNG. The combined model
# figure (combined_model_figure.py) redraws the four records with the same
# primitives. It therefore shows exactly the data of the individual figures,
# wherever each was rendered: 3-box, Boussinesq and PlaSim on the Mac,
# CLIMBER-X on the HPC from its validated snapshots.

PANEL_RECORD_FORMAT = "amoc-model-panels/1"
PANEL_RECORD_SUFFIX = ".panels.npz"
# Line vertices are stored as float32, and lines are thinned uniformly to at
# most this many vertices (first and last kept), after time series are clipped
# to the visible time range. Only the Boussinesq trajectories (every integrator
# step, 50 001 samples) exceed it; they keep every third sample, still far
# finer than the combined panels resolve.
PANEL_RECORD_MAX_VERTICES = 20_000
_LINE_KINDS = ("timeseries", "phase", "region")


class _PanelRecorder:
    """The primitives drawn on each panel ("top0", "bottom1", ...) of one figure."""

    def __init__(self, ncols: int):
        self.ncols = ncols
        self.items: dict[str, list] = {}
        self.finish: dict | None = None

    def add(self, slot: str, kind: str, fields: dict) -> None:
        self.items.setdefault(slot, []).append((kind, fields))


def _record(ax, kind: str, **fields) -> None:
    """Add one primitive call to the record of *ax*'s figure, if it keeps one."""
    recorder = getattr(ax.figure, "_amoc_panels", None)
    slot = getattr(ax, "_amoc_slot", None)
    if recorder is None or slot is None:
        return
    stored = {}
    for key, value in fields.items():
        if key in ("x", "y", "labels"):
            stored[key] = np.array(value, dtype=float)   # a copy: callers may reuse arrays
        elif isinstance(value, np.generic):
            stored[key] = value.item()
        else:
            stored[key] = value
    recorder.add(slot, kind, stored)


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def png_pixels_sha256(path) -> str:
    """SHA256 of a PNG's decoded RGBA pixels and size.

    Unlike the file hash, it ignores PNG metadata such as the matplotlib
    version, so identical renderings on different machines match.
    """
    from PIL import Image   # a matplotlib dependency
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        digest = hashlib.sha256(f"{rgba.width}x{rgba.height}".encode())
        digest.update(rgba.tobytes())
    return digest.hexdigest()


def _thin_line(x, y, xlim=None):
    """Clip to *xlim* (keeping one vertex beyond each side) and thin to the vertex cap."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if xlim is not None and x.size:
        inside = np.flatnonzero((x >= min(xlim)) & (x <= max(xlim)))
        if inside.size:
            first, last = max(inside[0] - 1, 0), min(inside[-1] + 1, x.size - 1)
            x, y = x[first:last + 1], y[first:last + 1]
    if x.size > PANEL_RECORD_MAX_VERTICES:
        keep = np.arange(0, x.size, int(np.ceil(x.size / PANEL_RECORD_MAX_VERTICES)))
        if keep[-1] != x.size - 1:
            keep = np.append(keep, x.size - 1)
        x, y = x[keep], y[keep]
    return x.astype(np.float32), y.astype(np.float32)


def _write_npz(path: Path, arrays: dict) -> None:
    """Write an .npz archive byte-identically for identical content (fixed zip dates)."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, array in arrays.items():
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, np.asarray(array), allow_pickle=False)
                info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(info, buffer.getvalue())
        umask = os.umask(0)
        os.umask(umask)
        temporary.chmod(0o666 & ~umask)   # as an ordinary new file, not 0600
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_panel_record(fig, png) -> Path | None:
    """Write the panel record of a saved model figure beside *png*.

    Returns its path, or None for figures that keep no record (not made with
    :func:`make_paper_figure` or not completed by :func:`finish_model_figure`).
    """
    recorder = getattr(fig, "_amoc_panels", None)
    if recorder is None or recorder.finish is None:
        return None
    png = Path(png)
    axes = {getattr(ax, "_amoc_slot", None): ax for ax in fig.axes}
    arrays, panels = {}, {}

    def store(values) -> str:
        name = f"a{len(arrays):03d}"
        arrays[name] = values
        return name

    for row in ("top", "bottom"):
        for c in range(recorder.ncols):
            slot = f"{row}{c}"
            ax = axes[slot]
            xlim = [float(v) for v in ax.get_xlim()]
            ylim = [float(v) for v in ax.get_ylim()]
            items = []
            for kind, fields in recorder.items.get(slot, []):
                item = {"kind": kind}
                if kind in _LINE_KINDS:
                    x, y = _thin_line(fields["x"], fields["y"],
                                      xlim if kind == "timeseries" else None)
                    item["x"], item["y"] = store(x), store(y)
                elif kind == "basin":
                    for key in ("x", "y", "labels"):
                        item[key] = store(np.asarray(fields[key], float))
                item.update({key: value for key, value in fields.items()
                             if key not in ("x", "y", "labels")})
                items.append(item)
            panels[slot] = {"xlim": xlim, "ylim": ylim, "items": items}
    meta = {
        "format": PANEL_RECORD_FORMAT,
        "figure": png.name,
        "png_sha256": _sha256(png),
        "png_pixels_sha256": png_pixels_sha256(png),
        "matplotlib": matplotlib.__version__,
        "ncols": recorder.ncols,
        "max_vertices": PANEL_RECORD_MAX_VERTICES,
        "finish": recorder.finish,
        "panels": panels,
    }
    arrays["record"] = np.array(json.dumps(meta, sort_keys=True, default=str))
    path = png.with_suffix(PANEL_RECORD_SUFFIX)
    _write_npz(path, arrays)
    return path


def load_panel_record(path) -> dict:
    """Read a panel record: ``{"meta", "arrays", "path", "sha256"}``."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["record"].item())
        arrays = {name: archive[name] for name in archive.files if name != "record"}
    if meta.get("format") != PANEL_RECORD_FORMAT:
        raise ValueError(f"Not a {PANEL_RECORD_FORMAT} panel record: {path}")
    return {"meta": meta, "arrays": arrays, "path": path, "sha256": _sha256(path)}


def draw_panel_record(record: dict, axes_top, axes_bottom, *, line_scale: float = 1.0,
                      marker_scale: float = 1.0,
                      min_neighbourhood_pt: float | None = None) -> dict:
    """Redraw a panel record on other axes, with the primitives above.

    Each panel gets its recorded limits before anything is drawn. Line widths
    are multiplied by *line_scale* and marker areas by *marker_scale*; colours,
    transparency and drawing order are as recorded. State neighbourhoods
    smaller than *min_neighbourhood_pt* on the page are drawn as rings of that
    radius (see :func:`plot_neighbourhood`). Returns
    ``{"neighbourhood_enlarged": bool}``.
    """
    meta, arrays = record["meta"], record["arrays"]
    slots = {**{f"top{c}": ax for c, ax in enumerate(axes_top)},
             **{f"bottom{c}": ax for c, ax in enumerate(axes_bottom)}}
    enlarged = False
    for slot, ax in slots.items():
        panel = meta["panels"][slot]
        ax.set_xlim(*panel["xlim"])
        ax.set_ylim(*panel["ylim"])
        for item in panel["items"]:
            kind = item["kind"]
            lw = item.get("lw", 1.0) * line_scale
            if kind == "timeseries":
                plot_amoc_timeseries(ax, arrays[item["x"]], arrays[item["y"]], item["color"],
                                     lw=lw, alpha=item["alpha"], zorder=item["zorder"])
            elif kind == "equilibrium":
                plot_equilibrium_level(ax, item["value"], item["color"], lw=lw)
            elif kind == "basin":
                plot_basin_map(ax, arrays[item["x"]], arrays[item["y"]], arrays[item["labels"]],
                               item["fills"], outline=item["outline"],
                               outline_lw=item["outline_lw"] * line_scale)
            elif kind == "phase":
                plot_phase_trajectory(ax, arrays[item["x"]], arrays[item["y"]], item["color"],
                                      lw=lw, alpha=item["alpha"], start=item["start"],
                                      zorder=item["zorder"],
                                      ic_size=item["ic_size"] * marker_scale,
                                      ic_edge_lw=item["ic_edge_lw"] * line_scale)
            elif kind == "neighbourhood":
                line = plot_neighbourhood(ax, item["centre"], item["radius"], item["color"],
                                          zorder=item["zorder"], lw=lw,
                                          min_radius_pt=min_neighbourhood_pt)
                enlarged |= line.enlarged
            elif kind == "region":
                plot_region_outline(ax, arrays[item["x"]], arrays[item["y"]], item["color"],
                                    zorder=item["zorder"], lw=lw)
            else:
                raise ValueError(f"Unknown panel record item: {kind}")
        ax.set_xlim(*panel["xlim"])
        ax.set_ylim(*panel["ylim"])
    return {"neighbourhood_enlarged": enlarged}
