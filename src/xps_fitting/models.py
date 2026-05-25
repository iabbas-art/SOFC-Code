"""Peak-shape models used for XPS spectra."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Peak:
    """Pseudo-Voigt peak parameters.

    ``amplitude`` is the peak height, ``center`` and ``fwhm`` use the same
    units as the x-axis, and ``eta`` controls the Lorentzian fraction.
    """

    name: str
    center: float
    amplitude: float
    fwhm: float
    eta: float = 0.5

    def __post_init__(self) -> None:
        if self.fwhm <= 0:
            raise ValueError("Peak fwhm must be positive.")
        if not 0 <= self.eta <= 1:
            raise ValueError("Peak eta must be between 0 and 1.")


def pseudo_voigt(
    x: ArrayLike,
    amplitude: float,
    center: float,
    fwhm: float,
    eta: float = 0.5,
) -> NDArray[np.float64]:
    """Evaluate a height-normalized pseudo-Voigt profile.

    ``eta=0`` gives a Gaussian profile and ``eta=1`` gives a Lorentzian
    profile. The returned value equals ``amplitude`` at ``center``.
    """

    if fwhm <= 0:
        raise ValueError("fwhm must be positive.")
    if not 0 <= eta <= 1:
        raise ValueError("eta must be between 0 and 1.")

    values = np.asarray(x, dtype=float)
    scaled = (values - center) / fwhm
    gaussian = np.exp(-4.0 * np.log(2.0) * scaled**2)
    lorentzian = 1.0 / (1.0 + 4.0 * scaled**2)
    return amplitude * ((1.0 - eta) * gaussian + eta * lorentzian)


def evaluate_peaks(x: ArrayLike, peaks: Iterable[Peak]) -> NDArray[np.float64]:
    """Evaluate and sum a sequence of pseudo-Voigt peaks."""

    values = np.asarray(x, dtype=float)
    total = np.zeros_like(values, dtype=float)
    for peak in peaks:
        total += pseudo_voigt(
            values,
            amplitude=peak.amplitude,
            center=peak.center,
            fwhm=peak.fwhm,
            eta=peak.eta,
        )
    return total
