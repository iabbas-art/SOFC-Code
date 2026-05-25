import tempfile
import unittest
from pathlib import Path

import numpy as np

from xps_fitting.cli import load_spectrum, parse_peak_spec


class CliTests(unittest.TestCase):
    def test_parse_peak_spec_with_name(self):
        peak = parse_peak_spec("Ni2p:852.6:1200:1.1:0.4", 1)

        self.assertEqual(peak.name, "Ni2p")
        self.assertAlmostEqual(peak.center, 852.6)
        self.assertAlmostEqual(peak.amplitude, 1200.0)
        self.assertAlmostEqual(peak.fwhm, 1.1)
        self.assertAlmostEqual(peak.eta, 0.4)

    def test_parse_peak_spec_without_name(self):
        peak = parse_peak_spec("852.6,1200,1.1", 2)

        self.assertEqual(peak.name, "peak_2")
        self.assertAlmostEqual(peak.eta, 0.5)

    def test_load_spectrum_uses_first_two_header_columns_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spectrum.csv"
            path.write_text("Binding Energy,Counts\n1,10\n2,20\n", encoding="utf-8")

            energy, intensity = load_spectrum(
                path,
                delimiter=",",
                no_header=False,
                energy_column=None,
                intensity_column=None,
            )

        np.testing.assert_allclose(energy, np.array([1.0, 2.0]))
        np.testing.assert_allclose(intensity, np.array([10.0, 20.0]))


if __name__ == "__main__":
    unittest.main()
