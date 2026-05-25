import unittest

import numpy as np

from xps_fitting.background import linear_background, shirley_background
from xps_fitting.models import Peak, evaluate_peaks, pseudo_voigt


class ModelTests(unittest.TestCase):
    def test_pseudo_voigt_reaches_amplitude_at_center(self):
        values = pseudo_voigt(np.array([-1.0, 0.0, 1.0]), 10.0, 0.0, 1.0, 0.4)

        self.assertAlmostEqual(values[1], 10.0)
        self.assertLess(values[0], values[1])
        self.assertLess(values[2], values[1])

    def test_pseudo_voigt_validates_parameters(self):
        with self.assertRaises(ValueError):
            pseudo_voigt([0.0], 1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            pseudo_voigt([0.0], 1.0, 0.0, 1.0, 1.5)

    def test_evaluate_peaks_sums_profiles(self):
        x = np.array([0.0])
        peaks = [
            Peak("a", center=0.0, amplitude=2.0, fwhm=1.0),
            Peak("b", center=0.0, amplitude=3.0, fwhm=1.0),
        ]

        np.testing.assert_allclose(evaluate_peaks(x, peaks), np.array([5.0]))


class BackgroundTests(unittest.TestCase):
    def test_linear_background_uses_reference(self):
        background = linear_background(np.array([9.0, 10.0, 11.0]), 5.0, 2.0, reference=10.0)

        np.testing.assert_allclose(background, np.array([3.0, 5.0, 7.0]))

    def test_shirley_background_preserves_endpoint_order(self):
        x = np.array([4.0, 3.0, 2.0, 1.0])
        y = np.array([10.0, 12.0, 20.0, 8.0])

        background = shirley_background(x, y)

        self.assertEqual(background.shape, y.shape)
        self.assertAlmostEqual(background[0], y[0])
        self.assertAlmostEqual(background[-1], y[-1])
        self.assertTrue(np.all(np.isfinite(background)))


if __name__ == "__main__":
    unittest.main()
