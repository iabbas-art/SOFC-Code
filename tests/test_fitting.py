import unittest

import numpy as np

try:
    import scipy  # noqa: F401
except ModuleNotFoundError:
    SCIPY_AVAILABLE = False
else:
    SCIPY_AVAILABLE = True

from xps_fitting.fitting import fit_spectrum
from xps_fitting.models import Peak, pseudo_voigt


@unittest.skipUnless(SCIPY_AVAILABLE, "scipy is required for nonlinear fitting")
class FittingTests(unittest.TestCase):
    def test_fit_spectrum_recovers_single_peak(self):
        energy = np.linspace(845.0, 860.0, 200)
        intensity = 7.0 + pseudo_voigt(energy, 120.0, 852.4, 1.2, 0.35)

        result = fit_spectrum(
            energy,
            intensity,
            [Peak("main", center=852.0, amplitude=100.0, fwhm=1.0, eta=0.35)],
            background="constant",
        )

        peak = result.peaks[0]
        self.assertAlmostEqual(peak.center, 852.4, places=2)
        self.assertAlmostEqual(peak.fwhm, 1.2, places=2)
        self.assertGreater(result.r_squared, 0.999)

    def test_duplicate_peak_names_have_distinct_profiles(self):
        energy = np.linspace(0.0, 10.0, 100)
        intensity = (
            pseudo_voigt(energy, 50.0, 3.0, 0.8, 0.5)
            + pseudo_voigt(energy, 40.0, 7.0, 0.8, 0.5)
        )

        result = fit_spectrum(
            energy,
            intensity,
            [
                Peak("main", center=3.0, amplitude=45.0, fwhm=0.9),
                Peak("main", center=7.0, amplitude=35.0, fwhm=0.9),
            ],
            background="none",
        )

        self.assertEqual(set(result.peak_profiles), {"main", "main_2"})


if __name__ == "__main__":
    unittest.main()
