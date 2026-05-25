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


if __name__ == "__main__":
    unittest.main()
