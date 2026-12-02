# AMOCResilience

Experiments and manuscript for AMOC resilience across four climate models.
The four model repositories retain their experiment code, numerical results,
and `PAPERINFO.md` descriptions. The separate private
[AMOCResiliencePaper](https://github.com/andreasmorr/AMOCResiliencePaper)
repository at `paper/` contains the manuscript and its figures for Overleaf.

Salinity labels use `g/kg` on the existing model scales, with numerical values
unchanged. This is a notation update, not a TEOS-10 conversion from Practical
to Absolute Salinity. Legacy `_psu` identifiers, saved-data keys, experiment
names, and hash-locked sources remain for compatibility and reproducibility.

## Repository layout

| Path | Purpose |
| --- | --- |
| `AMOCBox/` | Three-box salinity model, continuation, and resilience analysis |
| `AMOCBoussinesq/` | Latitude-depth model, certified equilibria, perturbation and local-response experiments |
| `AMOCClimberX/` | CLIMBER-X experiment setup, HPC workflows, and analysis |
| `AMOCPlaSim/` | Analysis of existing PlaSim-LSG edge-track and equilibrium output |
| `paper/` | Independent manuscript repository: `main.tex`, `SI.tex`, bibliography, figures |
| `amoc_plot_style.py` | Shared plotting style |
| `paper_figures.py` | Explicit paper-figure registry, publication helper, synchronization and checks |
| `synthesis_figure.py` | Cross-model resilience figure and input-hash provenance |
| `combined_model_figure.py` | The four model figures in one figure, redrawn from their panel records |
| `plotting_perturbations.py` | Cross-model perturbation/readout geometry figure |
| `basin_mask_5x5.nc` | Basin mask required by the geometry figure |
| `plots/` | Local outputs of the cross-model plotters |

Use each model's `PAPERINFO.md` as the source of truth for methods and metric
interpretation. Reproduction commands and data requirements are in its README.
Numerical results, source snapshots, run manifests, and scientific validation
remain with the models. Diagnostic-only plotting utilities and old build
products have been removed.

## Clone and manuscript editing

```sh
git clone --recurse-submodules https://github.com/andreasmorr/AMOCResilience.git
# For an existing checkout:
git submodule update --init --recursive
```

The `paper` submodule requires access to the private paper repository. Import
that repository into Overleaf and select `main.tex`; select `SI.tex` to build
the supplement. Both compile independently of this experiment workspace.

Edit the TeX files only in `paper/` or Overleaf. Before updating figures, sync
Overleaf edits back to GitHub and pull the paper repository:

```sh
git -C paper switch main
git -C paper pull --ff-only
```

Plot generation and synchronization change only paper figure files. They never
replace manuscript text or the bibliography. Commit and push changes inside
`paper/`, then record the updated paper commit in this parent repository. Model
changes likewise belong in their respective repositories before updating the
parent's submodule references.

## Paper figure workflow

Run these from the workspace root, after producing the model exports described
in each model README:

```sh
python AMOCBox/scripts/plotting_paper.py
python AMOCPlaSim/scripts/plotting_paper.py
python AMOCBoussinesq/scripts/plotting_paper.py
python AMOCBoussinesq/scripts/plot_equilibria.py
python AMOCClimberX/plotting_si_states.py
python synthesis_figure.py
python plotting_perturbations.py
python combined_model_figure.py
```

The combined model figure shows the four model figures as the rows of one
page-width figure. Each model figure writes a panel record beside its PNG
(`*.panels.npz`): everything it draws, its panel limits and a hash of the PNG
pixels. `combined_model_figure.py` redraws the four records with the same
drawing functions and refuses a record that does not match the figure beside
it. It thus needs no model data, and the CLIMBER-X record comes from `foote`
with the CLIMBER-X figure. Run it after the CLIMBER-X figure has been
regenerated on `foote`, which also fetches the record.

Each canonical plot saves to its original plotting directory and also copies
the exact asset used by the manuscript into `paper/figures/`. Local alternate
formats and provenance remain with the experiment. Custom Boussinesq/synthesis
output paths are kept local so exploratory figures do not replace paper assets.

CLIMBER-X paper regeneration runs on the HPC system using verified deep-box
snapshots. Follow its README's snapshot command to update `climberx_paper.png`
from the 285/430 ppm grids through model year 5000, then retrieve the figure
and publish its local copy.

The CLIMBER-X supplementary figure (`climberx_si_states.pdf`) is rendered
locally from a small extract of the 400/430 ppm runs and of the 430 ppm state
fields. Refresh that extract from the Mac with
`bash AMOCClimberX/scripts/fetch_si_states_from_foote.sh` (read-only on
`foote`) before running `plotting_si_states.py`.

After retrieving remote figure outputs, refresh all nine paper copies:

```sh
python paper_figures.py sync
python paper_figures.py check
```

To publish into another local paper checkout, set `AMOC_PAPER_DIR` to its
absolute path. No Git operation runs automatically when a figure is generated.
For HPC use, provide the shared `amoc_plot_style.py` and `paper_figures.py`
modules in the parent directory of the model checkout, as in this workspace.

Build from the standalone paper repository:

```sh
cd paper
latexmk -pdf main.tex
latexmk -pdf SI.tex
```

Before regenerating the synthesis figure, export Boussinesq paper units using
`python AMOCBoussinesq/scripts/export_paper_resilience.py`. Canonical model
values and provenance remain unchanged; see that model's `PAPERINFO.md` for
reporting conversions and the illustrative CO2 coordinate. The synthesis
reads the CLIMBER-X analysis bundle at
`AMOCClimberX/results/deep_readout/resilience_final5000_20261128/`.
It requires observed 5000-year endpoints for all CLIMBER-X grid runs, uses the
80 perturbed runs per CO2 level (the control run only defines the reference)
and displays basin fractions as sampled areas. The CLIMBER-X manuscript figure
uses the same validated snapshots. Use `--climberx-csv` to select another
export; the bundle's `analysis_metadata.json` supplies its scientific
provenance. The CLIMBER-X README describes how to rerun the analysis and the
figure on the HPC.
