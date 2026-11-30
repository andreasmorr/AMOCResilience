"""Check synthesis provenance, branch labels, displayed curves, and units."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UMBRELLA = Path(os.environ.get("AMOC_UMBRELLA", ROOT))
with patch.object(sys, "argv", ["synthesis_figure.py", "--umbrella", str(UMBRELLA)]):
    spec = importlib.util.spec_from_file_location("synthesis_under_test", ROOT / "synthesis_figure.py")
    synthesis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(synthesis)


class ClimberSynthesisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bundle = Path(self.temp.name)
        original = synthesis.CLIMBERX_CSV
        for name in (original.name, "analysis_metadata.json", "run_returns.csv"):
            shutil.copy2(original.parent / name, self.bundle / name)
        self.csv = self.bundle / original.name
        self.patch = patch.object(synthesis, "CLIMBERX_CSV", self.csv)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def rewrite(self, frame):
        frame.to_csv(self.csv, index=False)
        path = self.bundle / "analysis_metadata.json"
        metadata = json.loads(path.read_text())
        metadata["output_sha256"][self.csv.name] = hashlib.sha256(self.csv.read_bytes()).hexdigest()
        path.write_text(json.dumps(metadata))

    def test_all_levels_and_area_units(self):
        raw = pd.read_csv(self.csv)
        frame = synthesis.load_climberx()
        self.assertEqual(len(frame), 135)
        self.assertEqual(set(frame.co2_ppm), set(synthesis.CLIMBERX_LEVELS))
        mask = frame.measure.eq("basin_volume")
        np.testing.assert_allclose(frame.loc[mask, "value"], raw.loc[mask, "value"] * 16)
        local = frame.measure.eq("local_resilience")
        np.testing.assert_allclose(frame.loc[local, "value"], raw.loc[local, "value"])
        self.assertTrue(frame.loc[(frame.co2_ppm == 360) & frame.measure.eq("min_critical_shock"), "value"].isna().all())
        self.assertEqual(frame.attrs["analysis"]["n_grid"], 1200)

    def test_modified_csv_rejected_by_provenance_hash(self):
        self.csv.write_text(self.csv.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            synthesis.load_climberx()

    def test_incomplete_horizon_rejected(self):
        path = self.bundle / "analysis_metadata.json"
        metadata = json.loads(path.read_text())
        metadata.update(strict_common_horizon_years=4700, n_censored_grid=2,
                        provisional_co2_ppm=[360, 570])
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "fully observed"):
            synthesis.load_climberx()

    def test_wrong_branch_label_rejected_even_with_matching_hash(self):
        frame = pd.read_csv(self.csv)
        frame.loc[frame.co2_ppm.eq(330) & frame.measure.eq("basin_volume"), "attractor"] = "strong"
        self.rewrite(frame)
        with self.assertRaisesRegex(ValueError, "branch labels"):
            synthesis.load_climberx()

    def test_filled_markers_without_errorbars(self):
        frame = synthesis.load_climberx()
        fig, axis = plt.subplots()
        self.addCleanup(plt.close, fig)
        synthesis._plot_panel(axis, None, None, "basin_volume", None, "area", "area",
                              None, None, None, frame)
        self.assertFalse([line for line in axis.lines if line.get_markerfacecolor() == "white"])
        self.assertFalse([segment for collection in axis.collections
                          for segment in collection.get_segments()])
        plotted = sorted(x for line in axis.lines for x in line.get_xdata())
        self.assertEqual(plotted, sorted(float(co2) for co2 in synthesis.CLIMBERX_LEVELS))


class BoxBranchLabelTests(unittest.TestCase):
    def test_corrected_off_label_preserves_all_displayed_curves(self):
        frame = synthesis.load_box_model()
        terminal = frame.measure.eq("amoc_strength_sv") & frame.co2_ppm.eq(910)
        self.assertEqual(frame.loc[terminal, "attractor"].tolist(), ["off"])
        original_plot = synthesis._plot_panel
        checked = []
        figures = []
        self.addCleanup(lambda: [plt.close(fig) for fig in figures])

        class PanelsChecked(Exception):
            pass

        def check_panel(axis, *args, **kwargs):
            if axis.figure not in figures:
                figures.append(axis.figure)
            original_plot(axis, *args, **kwargs)

            # Reconstruct the old label/truncation combination only in memory.
            # Compare actual panel data, including every other model and measure.
            legacy_args = list(args)
            legacy_kwargs = dict(kwargs)
            if args[0] == "amoc_strength_sv":
                legacy = args[6].copy()
                legacy.loc[legacy.measure.eq("amoc_strength_sv")
                           & legacy.co2_ppm.eq(910), "attractor"] = "on"
                legacy_args[6] = legacy
                legacy_kwargs["box_drop_n"] = 1
                box_line = next(line for line in axis.lines
                                if line.get_label() == "3-box model")
                self.assertEqual(box_line.get_xdata()[-1], 903)
                self.assertNotIn(910, box_line.get_xdata())
                self.assertTrue(np.all(box_line.get_ydata() > 0))

            legacy_figure, legacy_axis = plt.subplots()
            figures.append(legacy_figure)
            original_plot(legacy_axis, *legacy_args, **legacy_kwargs)
            self.assertEqual(len(axis.lines), len(legacy_axis.lines))
            for actual, previous in zip(axis.lines, legacy_axis.lines):
                np.testing.assert_array_equal(actual.get_xydata(), previous.get_xydata())
                self.assertEqual(actual.get_label(), previous.get_label())
                self.assertEqual(actual.get_linestyle(), previous.get_linestyle())
            self.assertEqual(len(axis.collections), len(legacy_axis.collections))
            for actual, previous in zip(axis.collections, legacy_axis.collections):
                np.testing.assert_array_equal(actual.get_offsets(), previous.get_offsets())
            checked.append(args[0])
            if len(checked) == 2 + len(synthesis.PANELS):
                # Exercise main's panel options without rendering or publishing files.
                raise PanelsChecked

        with patch.object(synthesis, "_plot_panel", side_effect=check_panel), \
                patch.object(plt.Figure, "savefig", side_effect=AssertionError("No figure output expected")), \
                patch.object(sys, "argv", ["synthesis_figure.py", "--umbrella", str(UMBRELLA)]):
            with self.assertRaises(PanelsChecked):
                synthesis.main()
        self.assertEqual(checked, ["amoc_strength_sv", "salinity_gradient"]
                         + [panel[0] for panel in synthesis.PANELS])


if __name__ == "__main__":
    unittest.main()
