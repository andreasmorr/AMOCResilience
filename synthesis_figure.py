"""
synthesis_figure.py  –  Cross-model AMOC resilience vs CO2 figure.

Layout: 2 columns × 3 rows.  Top row holds the two model-state panels —
(a) AMOC strength and (b) the Tropical−Northern equilibrium salinity gradient
between the two readout boxes — and the four resilience-measure panels (c)–(f)
fill the lower two rows.  The three panels in each column share a CO2 x-axis.

Salinity-gradient sources: Boussinesq and CLIMBER-X carry it as the
"salinity_gradient" measure in their resilience CSVs; the box model and PlaSim
expose both readout boxes in per-CO2 auxiliary files (attractors_*.csv /
state_means_*.csv), from which the gradient is computed here.

Reads:
    AMOCBox/data/paper/resilience_vs_co2_boxmodel.csv
        columns: co2_ppm, t_param, measure, value, attractor

    AMOCPlaSim/data/results/resilience_metrics.csv
        columns: co2_ppm, state, mean_conv_time_yr, mean_edge_dist,
                 ellipsoid_volume_1sigma, ellipse_long_axis_1sigma,
                 local_resilience, mean_amoc_strength_Sv

    AMOCBoussinesq/data/paper/resilience_vs_gamma_boussinesq.csv
        columns: co2_ppm, gamma, measure, value, attractor, units, ...
        Paper values use the shared plotting-unit conversions; native values
        and assumptions are retained in the export and its provenance JSON.

    AMOCClimberX/results/deep_readout/resilience_final5000_20261128/resilience_metrics.csv
        All 15 deep-box levels at an observed 5000-year horizon, with analysis
        provenance.

Outputs: plots/synthesis_figure.png, .pdf and .json

Run from the AMOCResilience umbrella directory:
    python synthesis_figure.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_path_parser = argparse.ArgumentParser(add_help=False)
_path_parser.add_argument("--umbrella", type=Path, default=Path(__file__).resolve().parent)
_path_args, _ = _path_parser.parse_known_args()
UMBRELLA = _path_args.umbrella.resolve()
sys.path.insert(0, str(UMBRELLA))

from paper_figures import publish_paper_figure
from amoc_plot_style import (
    COL_BOX,
    COL_BOUS, COL_CLIMBERX, COL_PLASIM,
    apply_style, add_panel_label,
)

FIGURE_WIDTH = 6.30   # inches (single-column \textwidth: A4, 2.5 cm margins)

# All basin fractions refer to the same +/-2 g/kg square in two coordinates.
BASIN_SAMPLE_HALF_WIDTH_PSU = 2.0
BASIN_SAMPLE_AREA_PSU2 = (2 * BASIN_SAMPLE_HALF_WIDTH_PSU) ** 2

BOX_CSV        = UMBRELLA / "AMOCBox"        / "data" / "paper" / "resilience_vs_co2_boxmodel.csv"
# The same 3-box sweep (same attractors and 100x100 initial-condition grid) with a
# 5000-year instead of a 100 000-year convergence cutoff, from
# AMOCBox/scripts/amoc3box_finite_horizon_resilience.jl; dashed lines in (d)-(f)
# (in (d) identical to the solid line over the displayed range).
BOX_FINITE_HORIZON_YEARS = 5000
BOX_FINITE_CSV = (UMBRELLA / "AMOCBox" / "data" / "paper"
                  / f"resilience_vs_co2_boxmodel_T{BOX_FINITE_HORIZON_YEARS}.csv")
BOX_FINITE_MEASURES = {"mean_convergence_time", "basin_stability", "minimal_critical_shock_magnitude"}
BOX_FINITE_LABEL = f"3-box model, {BOX_FINITE_HORIZON_YEARS}-yr horizon"
LS_BOX_FINITE = (0, (4.0, 2.0))
PLASIM_CSV     = UMBRELLA / "AMOCPlaSim"    / "data" / "results" / "resilience_metrics.csv"
BOUSSINESQ_CSV = UMBRELLA / "AMOCBoussinesq" / "data" / "paper" / "resilience_vs_gamma_boussinesq.csv"
CLIMBERX_CSV = (UMBRELLA / "AMOCClimberX" / "results" / "deep_readout"
               / "resilience_final5000_20261128" / "resilience_metrics.csv")
CLIMBERX_LEVELS = (285, 300, 315, 330, 345, 360, 385, 400, 430, 460, 490, 510, 540, 570, 600)

# Maximum parameter values; rows beyond these are excluded (None = no cutoff)
BOX_MAX_CO2      = None
BOX_MAX_GAMMA    = None
BOUS_MAX_GAMMA   = None
BOUS_MAX_CO2     = None
PLASIM_MAX_CO2   = None
CLIMBERX_MAX_CO2 = None

# Minimum parameter values; rows below these are excluded (None = no cutoff)
BOX_MIN_CO2      = None
BOX_MIN_GAMMA    = None

# Box-model CO2 levels (ppm) shown only in the basin-volume and minimal-critical-
# shock panels (e, f). 905.8 and 906.64 ppm (t = 2.235, 2.238) lie just before
# the Hopf bifurcation (~908 ppm) where the on-state basin collapses; they are
# kept out of the other panels. Attractor files are tagged with rounded CO2
# (906, 907 ppm), so matching uses BOX_CO2_MATCH_TOL.
BOX_BASIN_ONLY_CO2 = (905.8, 906.64)
BOX_BASIN_ONLY_MEASURES = {"basin_stability", "minimal_critical_shock_magnitude"}
BOX_CO2_MATCH_TOL = 0.5
BOUS_MIN_GAMMA   = None
BOUS_MIN_CO2     = None
PLASIM_MIN_CO2   = None
CLIMBERX_MIN_CO2 = None


# ---------------------------------------------------------------------------
# Panel definitions
# ---------------------------------------------------------------------------

# Top panel (full width): AMOC strength
AMOC_PANEL = (
    "amoc_strength_sv",
    "amoc_strength",
    "amoc_strength",
    "mean_amoc_strength_Sv",
    "AMOC strength (Sv)",
    "AMOC strength",
)

# Each entry: (box_measure, boussinesq_measure, climberx_measure, plasim_column, ylabel, title)
# Use None where a model does not provide that measure.
# Order: (b) local resilience, (c) convergence time, (d) basin volume, (e) critical shock.
# b+d share x-axis (left column); c+e share x-axis (right column).
PANELS = [
    (
        "local_resilience",
        "local_resilience",
        "local_resilience",
        "local_resilience",
        r"Local resilience (yr$^{-1}$)",
        "Local resilience",
    ),
    (
        "mean_convergence_time",
        "mean_convergence_time",
        "mean_convergence_time",
        "mean_conv_time_yr",
        "Convergence time (yr)",
        "Convergence time",
    ),
    (
        "basin_stability",
        "basin_volume",
        "basin_volume",
        None,
        r"Basin volume ((g/kg)$^2$)",
        "Basin volume",
    ),
    (
        "minimal_critical_shock_magnitude",
        "min_critical_shock",
        "min_critical_shock",
        "mean_edge_dist",
        "Minimal critical shock (g/kg)",
        "Critical shock",
    ),
]

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_box_model(path: Path = BOX_CSV) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[box model] CSV not found: {path}")
        print("  Run amoc3box_co2_continuation.jl first.")
        return None
    df = pd.read_csv(path)
    # One internal box-model salinity unit is 10 g/kg (AMOCBox/PAPERINFO.md).
    shock = df["measure"] == "minimal_critical_shock_magnitude"
    df.loc[shock, "value"] *= 10.0
    df.loc[df["measure"] == "basin_stability", "value"] *= BASIN_SAMPLE_AREA_PSU2
    if BOX_MIN_CO2 is not None:
        df = df[df["co2_ppm"] >= BOX_MIN_CO2]
    if BOX_MAX_CO2 is not None:
        df = df[df["co2_ppm"] <= BOX_MAX_CO2]
    if BOX_MIN_GAMMA is not None and "gamma" in df.columns:
        df = df[df["gamma"] >= BOX_MIN_GAMMA]
    if BOX_MAX_GAMMA is not None and "gamma" in df.columns:
        df = df[df["gamma"] <= BOX_MAX_GAMMA]
    return df


def load_box_model_finite_horizon() -> pd.DataFrame:
    """3-box measures with the 5000-year cutoff, in the same display units."""
    if not BOX_FINITE_CSV.exists():
        raise FileNotFoundError(
            f"{BOX_FINITE_CSV} not found. Run, from AMOCBox: julia --project "
            "scripts/amoc3box_finite_horizon_resilience.jl")
    df = load_box_model(BOX_FINITE_CSV)
    unexpected = set(df["measure"]) - BOX_FINITE_MEASURES
    if unexpected:
        raise ValueError(f"Unexpected measures in {BOX_FINITE_CSV.name}: {sorted(unexpected)}")
    return df


def load_plasim() -> pd.DataFrame | None:
    if not PLASIM_CSV.exists():
        print(f"[PlaSim] CSV not found: {PLASIM_CSV}")
        return None
    df = pd.read_csv(PLASIM_CSV)
    if PLASIM_MIN_CO2 is not None:
        df = df[df["co2_ppm"] >= PLASIM_MIN_CO2]
    if PLASIM_MAX_CO2 is not None:
        df = df[df["co2_ppm"] <= PLASIM_MAX_CO2]
    return df


def load_boussinesq() -> pd.DataFrame | None:
    if not BOUSSINESQ_CSV.exists():
        print(f"[Boussinesq] CSV not found: {BOUSSINESQ_CSV}")
        return None
    df = pd.read_csv(BOUSSINESQ_CSV)
    required = {"gamma", "co2_ppm", "measure", "value", "units", "status", "model_value", "model_units"}
    if not required.issubset(df.columns):
        raise ValueError("Use the canonical paper export with converted and native-value columns")
    if not df["status"].isin(["complete", "on_reference_unavailable"]).all():
        raise ValueError("Boussinesq experiment has unfinished parameter slices")
    if df.loc[df["status"] == "on_reference_unavailable", "value"].notna().any():
        raise ValueError("Unavailable ON-reference rows must have blank values")
    basin = df["measure"] == "basin_volume"
    df.loc[basin, "value"] *= BASIN_SAMPLE_AREA_PSU2
    df.loc[basin, "units"] = "(g/kg)^2"
    if BOUS_MIN_GAMMA is not None and "gamma" in df.columns:
        df = df[df["gamma"] >= BOUS_MIN_GAMMA]
    if BOUS_MAX_GAMMA is not None and "gamma" in df.columns:
        df = df[df["gamma"] <= BOUS_MAX_GAMMA]
    if BOUS_MIN_CO2 is not None and "co2_ppm" in df.columns:
        df = df[df["co2_ppm"] >= BOUS_MIN_CO2]
    if BOUS_MAX_CO2 is not None and "co2_ppm" in df.columns:
        df = df[df["co2_ppm"] <= BOUS_MAX_CO2]
    return df


def load_climberx() -> pd.DataFrame:
    """Load the verified complete-horizon deep-box export."""
    metadata_path = CLIMBERX_CSV.parent / "analysis_metadata.json"
    returns_path = CLIMBERX_CSV.parent / "run_returns.csv"
    metadata = json.loads(metadata_path.read_text())
    for source in (CLIMBERX_CSV, returns_path):
        expected = metadata["output_sha256"][source.name]
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"CLIMBER-X source hash mismatch: {source}")
    settings = metadata["settings"]
    if (metadata.get("strict_common_horizon_years") != 5000
            or metadata.get("n_censored_grid") != 0
            or metadata.get("provisional_co2_ppm") != []):
        raise ValueError("CLIMBER-X synthesis requires fully observed year-5000 outcomes")
    if (metadata["primary_horizon_years"] != 5000
            or metadata["requested_horizon_years"] != 5000
            or tuple(metadata["eligible_co2_ppm"]) != CLIMBERX_LEVELS
            or metadata["excluded_co2_ppm"]
            or settings["readout_variables"] != ["s_boxNA_deep", "s_boxTrop_deep"]
            or settings["depth_centre_cutoffs_m"] != {"north": 1000., "tropical": 600.}
            or settings["convergence_radius_psu"] != .05
            or settings["stability_radius_psu"] != .01
            or settings.get("control_in_measures") is not False
            or settings.get("perturbed_runs_per_level") != 80
            or (settings["fit_start_year"], settings["fit_end_year"]) != (10, 150)):
        raise ValueError("Unexpected CLIMBER-X deep-box horizon or analysis settings")
    df = pd.read_csv(CLIMBERX_CSV)
    required = {"co2_ppm", "measure", "value", "attractor", "horizon_years", "reason",
                "provisional", "n_censored"}
    if not required.issubset(df.columns):
        raise ValueError("CLIMBER-X export lacks required metric columns")
    expected_pairs = {(co2, measure) for co2 in CLIMBERX_LEVELS for measure in metadata["metric_names"]}
    if (len(df) != 135 or len(metadata["metric_names"]) != 9
            or set(zip(df.co2_ppm, df.measure)) != expected_pairs
            or df.duplicated(["co2_ppm", "measure"]).any()
            or not df.horizon_years.eq(5000).all()
            or not df.provisional.eq(False).all()
            or not df.n_censored.eq(0).all()
            or np.isinf(df.value).any()
            or df.loc[df.value.isna(), "reason"].fillna("").eq("").any()):
        raise ValueError("Incomplete or invalid CLIMBER-X 15-level metric export")
    returns = pd.read_csv(returns_path)
    control_rows = returns.target_na_psu.eq(0.) & returns.target_trop_psu.eq(0.)
    if (len(returns) != 1200 or returns.name.nunique() != 1200 or control_rows.any()
            or not returns.censored_at_horizon.eq(False).all()
            or returns.returned_by_horizon.isna().any()
            or returns.groupby("co2_ppm").size().to_dict() != {co2: 80 for co2 in CLIMBERX_LEVELS}):
        raise ValueError("CLIMBER-X export must contain the 80 perturbed trajectories, "
                         "without the control, at every level")
    for co2 in CLIMBERX_LEVELS:
        rows = df[df.co2_ppm == co2]
        if not rows.attractor.eq("modern" if co2 < 345 else "strong").all():
            raise ValueError(f"CLIMBER-X branch labels disagree at {co2} ppm")
    # Basin fractions are displayed as sampled areas, like the other models.
    basin = df.measure.eq("basin_volume")
    df.loc[basin, "value"] *= BASIN_SAMPLE_AREA_PSU2
    if CLIMBERX_MIN_CO2 is not None:
        df = df[df["co2_ppm"] >= CLIMBERX_MIN_CO2]
    if CLIMBERX_MAX_CO2 is not None:
        df = df[df["co2_ppm"] <= CLIMBERX_MAX_CO2]
    setting_keys = ("grid_prefix", "stability_prefix", "readout_variables", "depth_centre_cutoffs_m",
                    "convergence_radius_psu", "stability_radius_psu", "fit_start_year",
                    "fit_end_year", "strong_from_co2_ppm")
    df.attrs["analysis"] = {
        "metadata_path": str(metadata_path), "run_returns_path": str(returns_path),
        "created_at_utc": metadata["created_at_utc"],
        "requested_horizon_years": metadata["requested_horizon_years"],
        "strict_common_horizon_years": metadata["strict_common_horizon_years"],
        "n_censored_grid": metadata["n_censored_grid"],
        "n_grid": len(returns),
        "settings": {key: settings[key] for key in setting_keys if key in settings},
    }
    return df


# ---------------------------------------------------------------------------
# Tropical−Northern equilibrium salinity gradient (between the two readout
# boxes), per model.  Box and PlaSim expose both boxes in per-CO2 auxiliary
# files (gradient computed here); Boussinesq and CLIMBER-X carry it as the
# "salinity_gradient" measure in their resilience CSVs (loaded above), so those
# two need no separate loader — they are plotted through _plot_panel.
# ---------------------------------------------------------------------------

BOX_PAPER_DIR    = UMBRELLA / "AMOCBox"    / "data" / "paper"
PLASIM_PAPER_DIR = UMBRELLA / "AMOCPlaSim" / "data" / "results" / "paper"


def load_box_salinity_gradient() -> pd.DataFrame | None:
    """On-state Tropical−Northern salinity gradient (g/kg) vs CO2 from box attractors.

    Returned in the long schema (co2_ppm, measure='salinity_gradient', value,
    attractor) so it can be plotted through _plot_panel as the box-model series.
    Box salinity is stored in model units; salinity in g/kg = 35 + 10 * S (matching
    plotting_paper.py), so the +35 offset cancels in the difference and the
    gradient is 10 * (S_T − S_N)."""
    rows = []
    for f in sorted(BOX_PAPER_DIR.glob("attractors_*ppm.csv")):
        m = re.search(r"attractors_(\d+)ppm", f.name)
        if not m:
            continue
        d = pd.read_csv(f)
        on = d[d["state"] == "on"]
        if on.empty:
            continue
        s_n = float(on["S_N"].iloc[0])
        s_t = float(on["S_T"].iloc[0])
        rows.append(dict(co2_ppm=float(m.group(1)), measure="salinity_gradient",
                         value=10.0 * (s_t - s_n), attractor="on"))
    return pd.DataFrame(rows) if rows else None


def load_plasim_salinity_gradient() -> pd.DataFrame | None:
    """On-state Tropical−Northern salinity gradient (g/kg) vs CO2 from PlaSim state-means.

    Returned in the wide schema (co2_ppm, state='AMOC-on', salinity_gradient) so it
    can be plotted through _plot_panel as the PlaSim series.  x1 (Northern) and x2
    (Tropical) are already in g/kg, so the gradient is x2 − x1."""
    rows = []
    for f in sorted(PLASIM_PAPER_DIR.glob("state_means_*ppm.csv")):
        m = re.search(r"state_means_(\d+)ppm", f.name)
        if not m:
            continue
        d = pd.read_csv(f)
        on = d[d["state"] == "on"]
        if on.empty:
            continue
        rows.append(dict(co2_ppm=float(m.group(1)), state="AMOC-on",
                         salinity_gradient=float(on["x2"].iloc[0]) - float(on["x1"].iloc[0])))
    return pd.DataFrame(rows) if rows else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _mark_line_end(ax, sub, color):
    """Hollow circle marking the last plotted on-state point.

    The marker is offset to the right by half its width (its radius) and down by
    half its diameter (its radius) via a points-based transform, so the shift is
    independent of the data scaling."""
    if sub is None or sub.empty:
        return
    from matplotlib.transforms import offset_copy
    marker_size = 45                      # points**2
    dx_pt = (marker_size ** 0.5) / 2.0    # half the marker width (= radius), in points
    trans = offset_copy(ax.transData, fig=ax.figure, x=dx_pt, y=-dx_pt, units="points")
    ax.scatter(
        [sub["co2_ppm"].values[-1]], [sub["value"].values[-1]],
        facecolors="none", edgecolors=color, s=marker_size, linewidths=1.3,
        zorder=6, transform=trans,
    )


def _add_up_arrow(ax, x, y, color, gap_frac=0.02, length_frac=0.13):
    """Upward arrow starting just above the data point (x, y), signalling an
    omitted further increase. Call after all series are plotted: the y-axis is
    extended (and then fixed) so the arrow fits inside the panel. Gap and length
    are fractions of the final y-range."""
    ax.autoscale_view()
    bottom, top = ax.get_ylim()
    need = gap_frac + length_frac + 0.02          # arrow plus a small margin
    new_top = max(top, (y - need * bottom) / (1.0 - need))
    ax.set_ylim(bottom, new_top)
    span = new_top - bottom
    ax.annotate(
        "", xy=(x, y + (gap_frac + length_frac) * span), xytext=(x, y + gap_frac * span),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=9,
                        shrinkA=0, shrinkB=0),
        zorder=6,
    )


def _plot_panel(ax, box_measure, bous_measure, cx_measure, plasim_col,
                ylabel, panel_title, df_box, df_plasim, df_boussinesq, df_climberx,
                xlabel=False, mark_line_ends=False, box_drop_n=1, box_arrow=False,
                df_box_finite=None):
    """Plot a single resilience-measure panel onto *ax*.

    When *mark_line_ends* is True, a hollow circle is drawn at the final point of
    the 3-box and Boussinesq lines. For the 3-box model it marks the endpoint
    approaching the AMOC-on bifurcation; for Boussinesq it marks the last
    verified stable ON state, not a certified bifurcation.

    *box_drop_n* is the number of highest-CO2 points omitted after filtering
    the box-model on-state and the panel's near-bifurcation exclusions. Zero
    retains every remaining on-state point; convergence time omits two more.
    The correctly labelled off-state AMOC row at 910 ppm is filtered separately.

    When *box_arrow* is True, an upward arrow in the 3-box colour is drawn from
    the last plotted box-model point to signal the omitted further increase.

    *df_box_finite* holds the same 3-box measures with the 5000-year cutoff; for
    the measures in BOX_FINITE_MEASURES it is drawn as a dashed line at those
    CO2 levels of the solid 3-box line where it is defined. Both CSVs give the
    mean convergence time over the initial conditions that converge to the on
    state (AMOCBox/src/resilience_sweep.jl, paper_measure_curve)."""

    box_tail = slice(None, -box_drop_n) if box_drop_n > 0 else slice(None)
    arrow_at = None

    # Remove the near-bifurcation box-model point(s) from every panel except (e, f),
    # before *box_drop_n* is applied, so the remaining truncation is unchanged.
    if df_box is not None and box_measure not in BOX_BASIN_ONLY_MEASURES:
        near = np.zeros(len(df_box), dtype=bool)
        for c in BOX_BASIN_ONLY_CO2:
            near |= np.abs(df_box["co2_ppm"].to_numpy(dtype=float) - c) <= BOX_CO2_MATCH_TOL
        df_box = df_box[~near]

    # ── Box model line ────────────────────────────────────────────────────
    if df_box is not None and box_measure is not None:
        sub = df_box[
            (df_box["measure"] == box_measure) &
            (df_box["attractor"] == "on")
        ].sort_values("co2_ppm").iloc[box_tail]

        if not sub.empty:
            ax.plot(
                sub["co2_ppm"].values,
                sub["value"].values,
                color=COL_BOX,
                lw=1.5,
                label="3-box model",
                zorder=2,
            )
            if mark_line_ends:
                _mark_line_end(ax, sub, COL_BOX)
            if box_arrow:
                arrow_at = (sub["co2_ppm"].values[-1], sub["value"].values[-1])

            # Same sweep with the finite convergence cutoff (dashed), restricted
            # to the CO2 levels of the solid line so both compare level by level.
            if df_box_finite is not None and box_measure in BOX_FINITE_MEASURES:
                sub_f = df_box_finite[
                    (df_box_finite["measure"] == box_measure) &
                    (df_box_finite["attractor"] == "on")
                ].sort_values("co2_ppm")
                shown = np.abs(sub_f["co2_ppm"].to_numpy(dtype=float)[:, None]
                               - sub["co2_ppm"].to_numpy(dtype=float)[None, :]
                               ).min(axis=1) <= BOX_CO2_MATCH_TOL
                sub_f = sub_f[shown]
                if not sub_f.empty:
                    ax.plot(sub_f["co2_ppm"].values, sub_f["value"].values, color=COL_BOX,
                            lw=1.5, ls=LS_BOX_FINITE, label=BOX_FINITE_LABEL, zorder=2)
        else:
            # Try without attractor filter (e.g. amoc_strength_sv)
            sub_all = df_box[df_box["measure"] == box_measure].sort_values("co2_ppm").iloc[box_tail]
            if not sub_all.empty:
                ax.plot(
                    sub_all["co2_ppm"].values,
                    sub_all["value"].values,
                    color=COL_BOX,
                    lw=1.5,
                    label="3-box model",
                    zorder=2,
                )
                if mark_line_ends:
                    _mark_line_end(ax, sub_all, COL_BOX)
                if box_arrow:
                    arrow_at = (sub_all["co2_ppm"].values[-1], sub_all["value"].values[-1])

    # ── PlaSim points ─────────────────────────────────────────────────────
    if df_plasim is not None and plasim_col is not None and plasim_col in df_plasim.columns:
        sub_p = df_plasim[df_plasim["state"] == "AMOC-on"].dropna(
            subset=["co2_ppm", plasim_col]
        )
        if not sub_p.empty:
            ax.scatter(
                sub_p["co2_ppm"].values,
                sub_p[plasim_col].values,
                color=COL_PLASIM,
                marker="^",
                s=50,
                zorder=5,
                label="PlaSim-LSG",
                edgecolors="white",
                linewidths=0.5,
            )

    # ── Boussinesq line ───────────────────────────────────────────────────
    if df_boussinesq is not None and bous_measure is not None:
        sub_b = df_boussinesq[
            (df_boussinesq["measure"] == bous_measure) &
            (df_boussinesq["attractor"] == "on")
        ].sort_values("co2_ppm")
        if not sub_b.empty:
            ax.plot(
                sub_b["co2_ppm"].values,
                sub_b["value"].values,
                color=COL_BOUS,
                lw=1.5,
                label="Boussinesq model",
                zorder=3,
            )
            if mark_line_ends:
                _mark_line_end(ax, sub_b.dropna(subset=["co2_ppm", "value"]), COL_BOUS)

    # ── CLIMBER-X: two broken series ─────────────────────────────────────
    # The long-equilibrium AMOC state changes branch with CO2: it is the
    # reference "modern" state up to 330 ppm and the "strong" state from
    # 345 ppm onward (attractor column set by export_resilience_csv.py).
    # The two regimes describe different attractors, so they are drawn as two
    # separate series (circles vs stars) and are NOT connected across the gap.
    if df_climberx is not None and cx_measure is not None:
        sub_cx = df_climberx[df_climberx["measure"] == cx_measure]
        for state, marker, ms, lbl in (
            ("modern", "o", 4, "CLIMBER-X (modern)"),
            ("strong", "*", 7, "CLIMBER-X (strong)"),
        ):
            s = sub_cx[sub_cx["attractor"] == state].sort_values("co2_ppm")
            if s.empty:
                continue
            ax.plot(
                s["co2_ppm"].values, s["value"].values,
                color=COL_CLIMBERX, lw=1.5, marker=marker, markersize=ms,
                zorder=4, label=lbl,
            )


    if arrow_at is not None:
        _add_up_arrow(ax, *arrow_at, COL_BOX)

    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel("CO$_2$ concentration (ppm)")


def main() -> None:
    global BOUSSINESQ_CSV, CLIMBERX_CSV
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--umbrella", type=Path, default=UMBRELLA)
    parser.add_argument("--boussinesq-csv", type=Path, default=BOUSSINESQ_CSV)
    parser.add_argument("--climberx-csv", type=Path, default=CLIMBERX_CSV,
                        help="Verified observed-year-5000 metrics with sibling analysis_metadata.json and run_returns.csv")
    parser.add_argument("--output", type=Path, default=UMBRELLA / "plots/synthesis_figure.png")
    args = parser.parse_args()
    BOUSSINESQ_CSV = args.boussinesq_csv.resolve()
    CLIMBERX_CSV = args.climberx_csv.resolve()
    apply_style()

    df_box       = load_box_model()
    df_box_finite = load_box_model_finite_horizon()
    df_plasim    = load_plasim()
    df_boussinesq = load_boussinesq()
    df_climberx  = load_climberx()

    if df_box is None and df_plasim is None and df_boussinesq is None and df_climberx is None:
        print("No data available for synthesis figure. Generate model data first.")
        sys.exit(1)

    # Tropical−Northern salinity gradient series for the box and PlaSim models
    # (Boussinesq and CLIMBER-X carry it in their resilience CSVs already).
    box_sal_df    = load_box_salinity_gradient()
    plasim_sal_df = load_plasim_salinity_gradient()

    # ── Build figure ─────────────────────────────────────────────────────────
    # Layout: 2 columns × 3 rows.  Top row holds the two model-state panels —
    # (a) AMOC strength and (b) the Tropical−Northern salinity gradient — and the
    # four resilience-measure panels (c)–(f) fill the two lower rows.  The three
    # panels in each column share an x-axis (CO2 concentration).
    from matplotlib.gridspec import GridSpec

    ncols = 2
    nrows_total = 3

    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.9), layout="constrained")
    gs  = GridSpec(nrows_total, ncols, figure=fig,
                   height_ratios=[1.0, 1.0, 1.0])

    # ── Top row: AMOC strength (a) and salinity gradient (b) ─────────────────
    ax_amoc = fig.add_subplot(gs[0, 0])
    _plot_panel(
        ax_amoc,
        *AMOC_PANEL,
        df_box, df_plasim, df_boussinesq, df_climberx,
        xlabel=False,
        mark_line_ends=True,
        box_drop_n=0,  # The off-state 910 ppm row is already excluded by its label.
    )
    ax_amoc.margins(y=0.08)  # Leave room for the offset endpoint circles.
    add_panel_label(ax_amoc, "(a)")

    ax_sal = fig.add_subplot(gs[0, 1])
    _plot_panel(
        ax_sal,
        "salinity_gradient", "salinity_gradient", "salinity_gradient", "salinity_gradient",
        "Salinity gradient (g/kg)", "Salinity gradient",
        box_sal_df, plasim_sal_df, df_boussinesq, df_climberx,
        xlabel=False,
        box_drop_n=6,  # end at 826 ppm; the steep near-bifurcation rise is signalled by an arrow
        box_arrow=True,
    )
    add_panel_label(ax_sal, "(b)")

    # Hide the top-row tick labels; the shared x-axis is labelled on the bottom row.
    col_top = {0: ax_amoc, 1: ax_sal}
    for ax in col_top.values():
        plt.setp(ax.get_xticklabels(), visible=False)

    # ── Rows 1-2: the four resilience-measure panels, shared x per column ─────
    # How many trailing box-model points to omit per measure: local resilience,
    # basin volume and critical shock show every on-state point (0) -- through
    # 903 ppm for local resilience, and through 906.64 ppm for basin volume and
    # critical shock (see BOX_BASIN_ONLY_CO2); convergence time is truncated one step earlier
    # (2) because its near-bifurcation values explode and compress the panel.
    BOX_DROP_N = {
        "local_resilience": 0,
        "basin_stability": 0,
        "minimal_critical_shock_magnitude": 0,
        "mean_convergence_time": 2,
    }
    # Measures whose truncated box-model curve gets an upward arrow signalling
    # the omitted near-bifurcation increase.
    BOX_ARROW = {"mean_convergence_time"}
    panel_labels = ["(c)", "(d)", "(e)", "(f)"]
    for panel_idx, (box_measure, bous_measure, cx_measure, plasim_col, ylabel, panel_title) in enumerate(PANELS):
        row = 1 + panel_idx // ncols
        col = panel_idx % ncols
        is_bottom_row = (row == nrows_total - 1)

        ax = fig.add_subplot(gs[row, col], sharex=col_top[col])

        _plot_panel(
            ax,
            box_measure, bous_measure, cx_measure, plasim_col,
            ylabel, panel_title,
            df_box, df_plasim, df_boussinesq, df_climberx,
            xlabel=is_bottom_row,
            box_drop_n=BOX_DROP_N.get(box_measure, 1),
            box_arrow=(box_measure in BOX_ARROW),
            df_box_finite=df_box_finite,
        )
        if box_measure == "basin_stability":
            ax.set_yticks(np.linspace(0, BASIN_SAMPLE_AREA_PSU2, 5))
        if not is_bottom_row:
            plt.setp(ax.get_xticklabels(), visible=False)

        add_panel_label(ax, panel_labels[panel_idx])

    # Shared legend – placed below figure
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=COL_BOX,      lw=1.5, label="3-box model"),
        Line2D([0], [0], color=COL_BOX,      lw=1.5, ls=LS_BOX_FINITE, label=BOX_FINITE_LABEL),
        Line2D([0], [0], color=COL_BOUS,     lw=1.5, label="Boussinesq model"),
        Line2D([0], [0], color=COL_CLIMBERX, lw=1.5, marker="o", markersize=4, label="CLIMBER-X (modern)"),
        Line2D([0], [0], color=COL_CLIMBERX, lw=1.5, marker="*", markersize=7, label="CLIMBER-X (strong)"),
        Line2D([0], [0], color=COL_PLASIM,   lw=0,   marker="^", markersize=7,
               markeredgecolor="white", markeredgewidth=0.5, label="PlaSim-LSG"),
    ]
    try:   # matplotlib >= 3.7: constrained layout reserves room for the legend
        fig.legend(handles=legend_elements, loc="outside lower center", ncol=3)
    except ValueError:
        fig.legend(handles=legend_elements, loc="upper center",
                   bbox_to_anchor=(0.5, 0.0), ncol=3)

    climber_analysis = df_climberx.attrs["analysis"]

    out_path = args.output.resolve().with_suffix(".png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    sources = [BOX_CSV, BOX_FINITE_CSV, PLASIM_CSV, BOUSSINESQ_CSV, CLIMBERX_CSV,
               UMBRELLA / "amoc_plot_style.py"]
    sources += sorted(BOX_PAPER_DIR.glob("attractors_*ppm.csv"))
    sources += sorted(PLASIM_PAPER_DIR.glob("state_means_*ppm.csv"))
    box_provenance = BOX_CSV.parent / "provenance.json"
    box_metadata = {}
    if box_provenance.is_file():
        sources.append(box_provenance)
        box_metadata = json.loads(box_provenance.read_text())
    conversion_provenance = BOUSSINESQ_CSV.with_suffix(".json")
    conversion_metadata = {}
    if conversion_provenance.is_file():
        sources.append(conversion_provenance)
        conversion_metadata = json.loads(conversion_provenance.read_text())
    climber_provenance = Path(climber_analysis["metadata_path"])
    sources.extend([climber_provenance, Path(climber_analysis["run_returns_path"])])
    provenance = {
        "source_files_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sources if path.is_file()},
        "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "box_experiment": {
            "run_id": box_metadata.get("run_id"),
            "package_versions": box_metadata.get("package_versions", {}),
            "provenance": str(box_provenance),
        },
        "layout": "2-column, 3-row panels in the shared paper design (amoc_plot_style.py); panel labels outside the axes, model legend below",
        "boussinesq_units": "Converted paper values share the existing axes; native values retained in input CSV",
        "boussinesq_conversion_provenance": str(conversion_provenance),
        "boussinesq_transport_mapping": conversion_metadata.get("transport_mapping", {}),
        "amoc_endpoint_circles": {
            "3-box": "Last plotted ON point approaching the AMOC-on bifurcation",
            "Boussinesq": "Last verified stable ON state; not a certified bifurcation",
        },
        "boussinesq_co2_coordinate": conversion_metadata.get("co2_display_relation", "See input CSV provenance"),
        "boussinesq_co2_is_calibrated": conversion_metadata.get("co2_is_calibrated", False),
        "boussinesq_unavailable_on_gammas": sorted(df_boussinesq.loc[
            df_boussinesq["status"] == "on_reference_unavailable", "gamma"].unique().tolist())
            if df_boussinesq is not None else [],
        "local_resilience_anomalies": "Boussinesq and CLIMBER-X: perturbed minus unperturbed control at matching times",
        "climberx_analysis_provenance": str(climber_provenance),
        "climberx_analysis": climber_analysis,
        "panel_units": {
            "local_resilience": "yr^-1 for 3-box, Boussinesq and CLIMBER-X; PlaSim proxy in (1e-3 g/kg)^-1",
            "mean_convergence_time": "yr",
            "basin_volume": "(g/kg)^2; sampled basin area, with CLIMBER-X a finite-horizon returned-area estimate",
            "min_critical_shock": "g/kg; CLIMBER-X smallest tested shock not returned by the observed year-5000 horizon",
        },
        "basin_area_conversion": {
            "models": ["3-box", "Boussinesq", "CLIMBER-X"],
            "half_width_psu": BASIN_SAMPLE_HALF_WIDTH_PSU,
            "sampled_area_psu2": BASIN_SAMPLE_AREA_PSU2,
            "formula": "basin fraction multiplied by sampled area",
            "estimator": "Original sampling weights retained; source CSVs store fractions",
        },
        "box_critical_shock_conversion": {"factor": 10.0, "from": "internal salinity units", "to": "g/kg"},
        "box_finite_horizon": {
            "csv": str(BOX_FINITE_CSV), "cutoff_years": BOX_FINITE_HORIZON_YEARS,
            "measures": sorted(BOX_FINITE_MEASURES), "style": "dashed 3-box lines in (e)-(f); in (d) identical to the solid line over the displayed range",
            "definition": "Same attractors and 100x100 initial-condition grid as the 100 000-yr sweep; "
                          "converged only if within 0.05 g/kg of the on state within the cutoff",
        },
        "other_model_values": "Read from the recorded source CSVs; 3-box critical shocks converted to g/kg and basin fractions to (g/kg)^2 for display",
    }
    out_path.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    if out_path == (UMBRELLA / "plots/synthesis_figure.png").resolve():
        publish_paper_figure(out_path)
    print(f"Figure saved: {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
