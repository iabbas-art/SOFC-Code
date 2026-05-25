"""XPS spectrum fitting helpers."""

from .background import linear_background, shirley_background
from .fitting import FitResult, fit_spectrum
from .models import Peak, evaluate_peaks, pseudo_voigt

__all__ = [
    "FitResult",
    "Peak",
    "evaluate_peaks",
    "fit_spectrum",
    "linear_background",
    "pseudo_voigt",
    "shirley_background",
]
