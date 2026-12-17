"""
convergence_time_figure.py  –  SI figure: individual convergence times behind the
mean convergence time of the four models.

One panel per model, against CO2: (a) 3-box, (b) Boussinesq, (c) CLIMBER-X,
(d) PlaSim-LSG. Dots are the convergence times of the individual perturbed
trajectories that return to the on state, spread horizontally in proportion to
their density at each CO2 level (sina layout). Perturbations that return at every
displayed CO2 level are drawn in the model colour, the others in its tint; the
PlaSim-LSG edge tracks differ between the two levels and are all drawn in the
model colour. Lines (and markers) give the mean convergence time of the main
synthesis figure, black bars the median. In (a) the dashed line is the mean with
the 5000-year cutoff and the dotted line marks 5000 years.

Individual times and their sources:
    3-box       AMOCBox/data/derived/individual_convergence_times_grid100.npz
                (AMOCBox/scripts/individual_convergence_times.py: re-integration
                of the 100 x 100 grid, checked against the Julia run)
    Boussinesq  per-run result.json of the canonical experiment
                (timing "plane_on_0.05", last entry; 1 model time unit = 100 yr)
    CLIMBER-X   AMOCClimberX/results/deep_readout/resilience_final5000_20261128/run_returns.csv
    PlaSim-LSG  AMOCPlaSim/data/results/paper/{trajectories,equilibria}_<CO2>ppm.csv,
                last exit from the edge-state 4 sigma ellipse to first entry into
                the on-state 4 sigma ellipse (AMOCPlaSim/src/plasim_utils.jl)
Each loader checks that the mean of the individual times equals the exported
mean convergence time that the synthesis figure shows.

Outputs: plots/convergence_time_spread.{pdf,png,json}; the PDF is published to
paper/figures/.

    python convergence_time_figure.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

UMBRELLA = Path(__file__).resolve().parent
sys.path.insert(0, str(UMBRELLA))

from amoc_plot_style import (
    COL_BOX, COL_BOUS, COL_CLIMBERX, COL_PLASIM, COL_NEUTRAL, FIGURE_WIDTH, LEFT_MARGIN,
    RIGHT_MARGIN, TOP_MARGIN, LEGEND_HEIGHT, LEGEND_ROW_SPACING, LW_TRAJ, LS_SECTION_MARK,
    add_panel_label, apply_style, tint,
)
from paper_figures import publish_paper_figure

# ── Sources ──────────────────────────────────────────────────────────────────
BOX_TIMES = UMBRELLA / "AMOCBox/data/derived/individual_convergence_times_grid100.npz"
BOX_CSV = UMBRELLA / "AMOCBox/data/paper/resilience_vs_co2_boxmodel.csv"
BOX_FINITE_CSV = UMBRELLA / "AMOCBox/data/paper/resilience_vs_co2_boxmodel_T5000.csv"
BOUS_ROOT = UMBRELLA / "AMOCBoussinesq"
BOUS_CSV = BOUS_ROOT / "data/paper/resilience_vs_gamma_boussinesq.csv"
CX_DIR = UMBRELLA / "AMOCClimberX/results/deep_readout/resilience_final5000_20261128"
PLASIM_DIR = UMBRELLA / "AMOCPlaSim/data/results"
OUTPUT = UMBRELLA / "plots/convergence_time_spread.pdf"

# ── Settings ─────────────────────────────────────────────────────────────────
# 905.8 and 906.64 ppm lie just below the end of the 3-box on-branch and are
# shown only in the basin panels of the synthesis figure; they are left out here
# as well, so (a) covers the same levels as its convergence-time panel.
BOX_EXCLUDED_CO2 = (905.8, 906.64)
HORIZON_YEARS = 5000
PLASIM_SIGMA = 4.0
PLASIM_LEVELS = (285, 360)

# ── Layout (inches) ──────────────────────────────────────────────────────────
PANEL_H = 1.62
COL_GAP = 0.60          # y tick labels and y label of the right column
ROW_GAP = 0.52          # x tick labels of the top row and titles of the bottom row
BOTTOM = 0.40           # x tick labels and the common CO2 label
PANEL_W = (FIGURE_WIDTH - LEFT_MARGIN - COL_GAP - RIGHT_MARGIN) / 2
SINA_FRACTION = 0.42    # half-width of a dot column as a fraction of the level spacing
SINA_MAX_FRACTION = 0.022   # ... capped at this fraction of the x range
TINT = 0.38             # tint of perturbations that do not return at every level
COL_MEDIAN = "#1A1A1A"
MS_CX_MODERN, MS_CX_STRONG, MS_PLASIM = 3.0, 2.7, 5.0


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ── Loaders: one DataFrame (co2_ppm, key, time_yr) per model, returning runs only ──
def load_box():
    data = np.load(BOX_TIMES)
    co2, labels, times = data["co2_ppm"], data["labels"], data["times_yr"]
    keep = ~np.any(np.isclose(co2[:, None], np.asarray(BOX_EXCLUDED_CO2)[None, :], atol=.5), axis=1)
    rows = [pd.DataFrame({"co2_ppm": c, "key": np.flatnonzero(lab == 1), "time_yr": t[lab == 1]})
            for c, lab, t in zip(co2[keep], labels[keep], times[keep])]
    runs = pd.concat(rows, ignore_index=True)
    metrics = pd.read_csv(BOX_CSV)
    mean = (metrics[(metrics.measure == "mean_convergence_time") & (metrics.attractor == "on")]
            .set_index("co2_ppm").value)
    mean = mean[[any(np.isclose(c, co2[keep])) for c in mean.index]]
    finite = pd.read_csv(BOX_FINITE_CSV)
    finite = (finite[(finite.measure == "mean_convergence_time") & (finite.attractor == "on")]
              .set_index("co2_ppm").value)
    finite = finite[[any(np.isclose(c, co2[keep])) for c in finite.index]]
    check_means("3-box", runs, mean, rtol=2e-4)   # re-integration vs. Julia run (see the npz JSON)
    check_means("3-box 5000 yr", runs[runs.time_yr <= HORIZON_YEARS], finite, rtol=2e-4)
    return runs, mean, finite


def load_boussinesq():
    pointer = json.loads((BOUS_ROOT / "data/paper_experiment/latest.json").read_text())
    directory = BOUS_ROOT / pointer["path"]
    exported = pd.read_csv(BOUS_CSV)
    mean = exported[(exported.measure == "mean_convergence_time") & (exported.attractor == "on")]
    mean = mean[np.isfinite(mean.value)]   # no on state above gamma = 0.1085
    co2_of_gamma = dict(zip(mean.gamma.round(6), mean.co2_ppm))
    rows = []
    for folder in sorted(directory.glob("gamma_*")):
        gamma = round(float(folder.name.removeprefix("gamma_")), 6)
        if gamma not in co2_of_gamma:
            continue
        for path in folder.glob("grid_*/result.json"):
            result = json.loads(path.read_text())
            if result["outcome"] != "on":
                continue
            last = result["timing"]["plane_on_0.05"]["last_entry"]
            rows.append(dict(co2_ppm=co2_of_gamma[gamma],
                             key=(round(result["north_psu"], 6), round(result["tropical_psu"], 6)),
                             time_yr=100.0 * float(last)))
    runs = pd.DataFrame(rows)
    mean = mean.set_index("co2_ppm").value
    check_means("Boussinesq", runs, mean, rtol=1e-9)
    return runs, mean, directory


def load_climberx():
    returns = pd.read_csv(CX_DIR / "run_returns.csv")
    returns = returns[returns.returned_by_horizon.astype(bool)]
    runs = pd.DataFrame({"co2_ppm": returns.co2_ppm,
                         "key": list(zip(returns.target_na_psu.round(3), returns.target_trop_psu.round(3))),
                         "time_yr": returns.last_entry_year.astype(float)})
    metrics = pd.read_csv(CX_DIR / "resilience_metrics.csv")
    mean = metrics[metrics.measure == "mean_convergence_time"].set_index("co2_ppm")
    check_means("CLIMBER-X", runs, mean.value, rtol=1e-9)
    return runs, mean.value, mean.attractor


def load_plasim():
    rows = []
    for co2 in PLASIM_LEVELS:
        eq = pd.read_csv(PLASIM_DIR / f"paper/equilibria_{co2}ppm.csv")
        tracks = pd.read_csv(PLASIM_DIR / f"paper/trajectories_{co2}ppm.csv")
        states = {}
        for state, group in eq.groupby("state"):
            x = group[["x1", "x2"]].to_numpy()
            states[state] = (x.mean(axis=0), np.linalg.inv(np.cov(x.T)))

        def inside(x, state):
            mu, inv = states[state]
            d = x - mu
            return np.einsum("ij,jk,ik->i", d, inv, d) <= PLASIM_SIGMA ** 2

        for tid, track in tracks[tracks.label == "on"].groupby("traj_id"):
            track = track.sort_values("time")
            x, t = track[["x1", "x2"]].to_numpy(), track.time.to_numpy()
            in_edge = np.flatnonzero(inside(x, "edge"))
            if not len(in_edge):
                continue
            k = in_edge[-1]
            in_on = np.flatnonzero(inside(x[k:], "on"))
            if len(in_on):
                rows.append(dict(co2_ppm=float(co2), key=(co2, tid), time_yr=t[k + in_on[0]] - t[k]))
    runs = pd.DataFrame(rows)
    metrics = pd.read_csv(PLASIM_DIR / "resilience_metrics.csv")
    mean = metrics[metrics.state == "AMOC-on"].set_index("co2_ppm").mean_conv_time_yr
    check_means("PlaSim-LSG", runs, mean, rtol=1e-9)
    return runs, mean


def check_means(name, runs, mean, rtol):
    ours = runs.groupby("co2_ppm").time_yr.mean()
    for co2, value in mean.items():
        match = ours.index[np.isclose(ours.index, co2, atol=.01)]
        if len(match) != 1 or not np.isclose(ours[match[0]], value, rtol=rtol):
            raise ValueError(f"{name}: mean of individual times at {co2} ppm does not match the export")
    if len(ours) != len(mean):
        raise ValueError(f"{name}: CO2 levels differ from the export")


def always_returning(runs):
    """Keys that return at every CO2 level of *runs*."""
    n_levels = runs.co2_ppm.nunique()
    counts = runs.groupby("key").co2_ppm.nunique()
    return set(counts.index[counts == n_levels])


# ── Drawing ──────────────────────────────────────────────────────────────────
def sina_offsets(values, rng, bandwidth):
    """Horizontal offsets in [-1, 1], scaled by the local density of *values*."""
    values = np.asarray(values, float)
    if len(values) < 2:
        return np.zeros(len(values))
    grid = np.linspace(values.min() - 3 * bandwidth, values.max() + 3 * bandwidth, 256)
    density = np.zeros_like(grid)
    for chunk in np.array_split(values, max(1, len(values) // 2000)):
        density += np.exp(-0.5 * ((grid[:, None] - chunk[None, :]) / bandwidth) ** 2).sum(axis=1)
    density /= density.max()
    return np.interp(values, grid, density) * rng.uniform(-1, 1, len(values))


def plot_model(ax, runs, colour, *, log=False, dot_size=3.0, alpha=0.75, subset=True,
               xrange=None, seed=0):
    rng = np.random.default_rng(seed)
    levels = np.sort(runs.co2_ppm.unique())
    span = (xrange[1] - xrange[0]) if xrange else np.ptp(levels)
    gaps = np.diff(levels)
    full = always_returning(runs) if subset else None
    transform = np.log10 if log else (lambda v: v)
    y_all = transform(runs.time_yr.to_numpy())
    bandwidth = max(0.035 * np.ptp(y_all), 1e-9)
    medians, halfwidths = [], []
    for i, co2 in enumerate(levels):
        neighbours = [g for g in (gaps[i - 1] if i > 0 else None, gaps[i] if i < len(gaps) else None)
                      if g is not None]
        hw = min(SINA_FRACTION * min(neighbours) if neighbours else np.inf, SINA_MAX_FRACTION * span)
        group = runs[runs.co2_ppm == co2]
        values = group.time_yr.to_numpy()
        x = co2 + hw * sina_offsets(transform(values), rng, bandwidth)
        in_full = (np.array([k in full for k in group.key]) if full is not None
                   else np.ones(len(group), bool))
        for mask, c, z in ((~in_full, tint(colour, TINT), 2), (in_full, colour, 2.2)):
            ax.scatter(x[mask], values[mask], s=dot_size, color=c, alpha=alpha, lw=0, zorder=z,
                       rasterized=True)
        medians.append(np.median(values))
        halfwidths.append(hw)
    # Medians above the mean lines, so that both remain visible where they coincide.
    ax.hlines(medians, levels - np.array(halfwidths), levels + np.array(halfwidths), color=COL_MEDIAN,
              lw=0.9, zorder=8, capstyle="butt")
    if log:
        ax.set_yscale("log")
    return levels, np.array(medians)


HALO = [pe.Stroke(linewidth=LW_TRAJ + 1.6, foreground="white"), pe.Normal()]


def mean_line(ax, co2, values, colour, **kw):
    kw.setdefault("lw", LW_TRAJ)
    line, = ax.plot(co2, values, color=colour, zorder=6, path_effects=HALO, **kw)
    return line


def main() -> None:
    apply_style()
    box_runs, box_mean, box_finite = load_box()
    bous_runs, bous_mean, bous_dir = load_boussinesq()
    cx_runs, cx_mean, cx_state = load_climberx()
    pl_runs, pl_mean = load_plasim()

    fig_h = LEGEND_HEIGHT + BOTTOM + 2 * PANEL_H + ROW_GAP + TOP_MARGIN
    fig = plt.figure(figsize=(FIGURE_WIDTH, fig_h))

    def panel(row, col):
        left = LEFT_MARGIN + col * (PANEL_W + COL_GAP)
        bottom = LEGEND_HEIGHT + BOTTOM + (1 - row) * (PANEL_H + ROW_GAP)
        return fig.add_axes([left / FIGURE_WIDTH, bottom / fig_h, PANEL_W / FIGURE_WIDTH, PANEL_H / fig_h])

    ax_box, ax_bous, ax_cx, ax_pl = panel(0, 0), panel(0, 1), panel(1, 0), panel(1, 1)

    # (a) 3-box: up to 10 000 initial conditions per level, logarithmic time axis
    xr = (250, 930)
    plot_model(ax_box, box_runs, COL_BOX, log=True, dot_size=0.2, alpha=0.14, xrange=xr, seed=1)
    mean_line(ax_box, box_mean.index, box_mean.values, COL_BOX)
    mean_line(ax_box, box_finite.index, box_finite.values, COL_BOX, ls=(0, (4.0, 2.0)))
    ax_box.axhline(HORIZON_YEARS, color=COL_NEUTRAL, lw=0.7, ls=LS_SECTION_MARK, zorder=1)
    ax_box.set_xlim(*xr)
    ax_box.set_ylim(0.7, 4e4)
    ax_box.xaxis.set_major_locator(mticker.FixedLocator([300, 500, 700, 900]))
    ax_box.xaxis.set_minor_locator(mticker.MultipleLocator(100))
    ax_box.yaxis.set_major_locator(mticker.LogLocator(numticks=10))
    ax_box.yaxis.set_minor_locator(mticker.LogLocator(subs=np.arange(2, 10), numticks=10))
    ax_box.yaxis.set_minor_formatter(mticker.NullFormatter())

    # (b) Boussinesq: 400 perturbations per level, 25-year sampling of the readout
    xr = (250, 850)
    plot_model(ax_bous, bous_runs, COL_BOUS, dot_size=2.2, alpha=0.7, xrange=xr, seed=2)
    mean_line(ax_bous, bous_mean.index, bous_mean.values, COL_BOUS)
    ax_bous.set_xlim(*xr)
    ax_bous.set_ylim(0, 1200)
    ax_bous.xaxis.set_major_locator(mticker.FixedLocator([300, 500, 700]))
    ax_bous.xaxis.set_minor_locator(mticker.MultipleLocator(100))
    ax_bous.yaxis.set_major_locator(mticker.MultipleLocator(400))
    ax_bous.yaxis.set_minor_locator(mticker.MultipleLocator(200))

    # (c) CLIMBER-X: 80 perturbations per level; modern (circles) and strong (diamonds)
    xr = (265, 620)
    plot_model(ax_cx, cx_runs, COL_CLIMBERX, dot_size=4.0, alpha=0.8, xrange=xr, seed=3)
    for state, marker, ms in (("modern", "o", MS_CX_MODERN), ("strong", "D", MS_CX_STRONG)):
        sel = cx_state == state
        mean_line(ax_cx, cx_mean.index[sel], cx_mean.values[sel], COL_CLIMBERX, marker=marker,
                  markersize=ms)
    ax_cx.axhline(HORIZON_YEARS, color=COL_NEUTRAL, lw=0.7, ls=LS_SECTION_MARK, zorder=1)
    ax_cx.set_xlim(*xr)
    ax_cx.set_ylim(0, 5300)
    ax_cx.xaxis.set_major_locator(mticker.MultipleLocator(100))
    ax_cx.xaxis.set_minor_locator(mticker.MultipleLocator(50))
    ax_cx.yaxis.set_major_locator(mticker.MultipleLocator(1000))
    ax_cx.yaxis.set_minor_locator(mticker.MultipleLocator(500))

    # (d) PlaSim-LSG: converged edge tracks towards the on state
    xr = (255, 390)
    plot_model(ax_pl, pl_runs, COL_PLASIM, dot_size=7.0, alpha=0.85, subset=False, xrange=xr, seed=4)
    ax_pl.scatter(pl_mean.index, pl_mean.values, marker="^", s=MS_PLASIM ** 2, color=COL_PLASIM,
                  edgecolors="white", linewidths=0.5, zorder=7)
    ax_pl.set_xlim(*xr)
    ax_pl.set_ylim(0, 200)
    ax_pl.xaxis.set_major_locator(mticker.FixedLocator(PLASIM_LEVELS))
    ax_pl.yaxis.set_major_locator(mticker.MultipleLocator(50))
    ax_pl.yaxis.set_minor_locator(mticker.MultipleLocator(25))

    titles = ("3-box model", "Boussinesq model", "CLIMBER-X", "PlaSim-LSG")
    for k, (ax, title) in enumerate(zip((ax_box, ax_bous, ax_cx, ax_pl), titles)):
        add_panel_label(ax, f"({chr(97 + k)})")
        ax.set_title(title, loc="center")
        ax.set_ylabel("Convergence time (yr)")
    fig.text((LEFT_MARGIN + PANEL_W + COL_GAP / 2) / FIGURE_WIDTH,
             (LEGEND_HEIGHT + 0.06) / fig_h, "CO$_2$ concentration (ppm)",
             ha="center", va="bottom", fontsize=matplotlib.rcParams["axes.labelsize"])

    # ── Legend: dots and bars, then lines ──
    dot = lambda c: Line2D([], [], lw=0, marker="o", markersize=3.6, markerfacecolor=c,
                           markeredgewidth=0)
    centre = (LEFT_MARGIN + PANEL_W + COL_GAP / 2) / FIGURE_WIDTH
    row = LEGEND_ROW_SPACING / fig_h
    for entries, dy in (
        ([(dot(COL_NEUTRAL), "Returns at every CO$_2$ level"),
          (dot(tint(COL_NEUTRAL, TINT)), "Returns at some CO$_2$ levels only"),
          (Line2D([], [], color=COL_MEDIAN, lw=0, marker="_", markersize=7, markeredgewidth=1.0),
           "Median")], row / 2),
        ([(Line2D([], [], color=COL_NEUTRAL, lw=LW_TRAJ), "Mean"),
          (Line2D([], [], color=COL_NEUTRAL, lw=LW_TRAJ, ls=(0, (4.0, 2.0))),
           f"Mean within {HORIZON_YEARS} years"),
          (Line2D([], [], color=COL_NEUTRAL, lw=0.7, ls=LS_SECTION_MARK), f"{HORIZON_YEARS}-yr horizon")],
         -row / 2),
    ):
        handles, labels = zip(*entries)
        fig.legend(handles, labels, loc="center", ncol=len(handles), borderpad=0.1,
                   bbox_to_anchor=(centre, LEGEND_HEIGHT / 2 / fig_h + dy))

    # ── Output ──
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = OUTPUT.with_suffix(".pdf"), OUTPUT.with_suffix(".png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    def summary(runs, mean):
        out = {}
        for co2, group in runs.groupby("co2_ppm"):
            t = group.time_yr.to_numpy()
            out[f"{co2:.2f}"] = dict(n_returning=int(len(t)), mean_yr=float(t.mean()),
                                     median_yr=float(np.median(t)), p05_yr=float(np.percentile(t, 5)),
                                     p95_yr=float(np.percentile(t, 95)), min_yr=float(t.min()),
                                     max_yr=float(t.max()))
        return out

    provenance = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=sha256(Path(__file__)), style_sha256=sha256(UMBRELLA / "amoc_plot_style.py"),
        inputs_sha256={str(p.relative_to(UMBRELLA)): sha256(p) for p in (
            BOX_TIMES, BOX_TIMES.with_suffix(".json"), BOX_CSV, BOX_FINITE_CSV, BOUS_CSV,
            CX_DIR / "run_returns.csv", CX_DIR / "resilience_metrics.csv",
            PLASIM_DIR / "resilience_metrics.csv",
            *[PLASIM_DIR / f"paper/{kind}_{c}ppm.csv" for c in PLASIM_LEVELS
              for kind in ("trajectories", "equilibria")])},
        boussinesq_experiment=str(bous_dir.relative_to(UMBRELLA)),
        always_returning=dict(box=len(always_returning(box_runs)), boussinesq=len(always_returning(bous_runs)),
                              climberx=len(always_returning(cx_runs))),
        summaries=dict(box=summary(box_runs, box_mean), boussinesq=summary(bous_runs, bous_mean),
                       climberx=summary(cx_runs, cx_mean), plasim=summary(pl_runs, pl_mean)),
        outputs_sha256={str(pdf.relative_to(UMBRELLA)): sha256(pdf), str(png.relative_to(UMBRELLA)): sha256(png)},
    )
    OUTPUT.with_suffix(".json").write_text(json.dumps(provenance, indent=1) + "\n")
    publish_paper_figure(pdf)
    print(f"Wrote {pdf}, {png.name} and provenance;", provenance["always_returning"])


if __name__ == "__main__":
    main()
