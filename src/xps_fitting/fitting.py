"""Fit XPS spectra with pseudo-Voigt peak models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .background import linear_background, shirley_background
from .models import Peak, pseudo_voigt

BackgroundModel = Literal["none", "constant", "linear", "shirley"]


@dataclass(frozen=True)
class FitResult:
    """Container for an optimized XPS fit."""

    energy: NDArray[np.float64]
    intensity: NDArray[np.float64]
    background: NDArray[np.float64]
    fit: NDArray[np.float64]
    residuals: NDArray[np.float64]
    peaks: tuple[Peak, ...]
    peak_profiles: dict[str, NDArray[np.float64]]
    r_squared: float
    background_model: BackgroundModel
    background_parameters: dict[str, float]
    covariance: NDArray[np.float64] | None


def fit_spectrum(
    energy: ArrayLike,
    intensity: ArrayLike,
    peaks: Sequence[Peak],
    *,
    background: BackgroundModel = "linear",
    optimize_eta: bool = False,
    max_evaluations: int = 20000,
) -> FitResult:
    """Fit an XPS spectrum.

    Parameters
    ----------
    energy, intensity:
        One-dimensional arrays containing the spectrum.
    peaks:
        Initial pseudo-Voigt peak guesses.
    background:
        One of ``"none"``, ``"constant"``, ``"linear"``, or ``"shirley"``.
        Shirley backgrounds are estimated once before peak fitting.
    optimize_eta:
        If true, fit each peak's pseudo-Voigt mixing fraction. Otherwise the
        supplied ``Peak.eta`` values are kept fixed.
    max_evaluations:
        Maximum number of model evaluations passed to SciPy.
    """

    try:
        from scipy.optimize import curve_fit
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "fit_spectrum requires scipy. Install the project dependencies "
            "with `python3 -m pip install -e .`."
        ) from exc

    x = _as_vector("energy", energy)
    y = _as_vector("intensity", intensity)
    if x.shape != y.shape:
        raise ValueError("energy and intensity must have the same shape.")
    if not peaks:
        raise ValueError("At least one peak guess is required.")
    if background not in {"none", "constant", "linear", "shirley"}:
        raise ValueError(f"Unsupported background model: {background!r}.")

    x_min = float(np.min(x))
    x_max = float(np.max(x))
    span = max(x_max - x_min, np.finfo(float).eps)
    reference = float(np.mean(x))

    initial, lower, upper = _build_peak_parameters(peaks, x_min, x_max, span, optimize_eta)
    background_initial, background_lower, background_upper = _build_background_parameters(
        x,
        y,
        background,
    )
    fixed_shirley = shirley_background(x, y) if background == "shirley" else None

    p0 = [*initial, *background_initial]
    bounds = ([*lower, *background_lower], [*upper, *background_upper])

    def model(values: NDArray[np.float64], *params: float) -> NDArray[np.float64]:
        peak_params = params[: len(initial)]
        background_params = params[len(initial) :]
        fitted_peaks = _peaks_from_parameters(peaks, peak_params, optimize_eta)
        profile = np.zeros_like(values, dtype=float)
        for peak in fitted_peaks:
            profile += pseudo_voigt(
                values,
                amplitude=peak.amplitude,
                center=peak.center,
                fwhm=peak.fwhm,
                eta=peak.eta,
            )
        return profile + _evaluate_background(
            values,
            background,
            background_params,
            reference,
            fixed_shirley,
        )

    optimized, covariance = curve_fit(
        model,
        x,
        y,
        p0=p0,
        bounds=bounds,
        maxfev=max_evaluations,
    )

    peak_parameters = optimized[: len(initial)]
    background_parameters = optimized[len(initial) :]
    fitted_peaks = tuple(_peaks_from_parameters(peaks, peak_parameters, optimize_eta))
    fitted_background = _evaluate_background(
        x,
        background,
        background_parameters,
        reference,
        fixed_shirley,
    )

    profiles: dict[str, NDArray[np.float64]] = {}
    name_counts: dict[str, int] = {}
    for peak in fitted_peaks:
        name_counts[peak.name] = name_counts.get(peak.name, 0) + 1
        if name_counts[peak.name] == 1:
            profile_name = peak.name
        else:
            profile_name = f"{peak.name}_{name_counts[peak.name]}"
        profiles[profile_name] = pseudo_voigt(
            x,
            amplitude=peak.amplitude,
            center=peak.center,
            fwhm=peak.fwhm,
            eta=peak.eta,
        )
    fit = fitted_background + np.sum(list(profiles.values()), axis=0)
    residuals = y - fit
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return FitResult(
        energy=x,
        intensity=y,
        background=fitted_background,
        fit=fit,
        residuals=residuals,
        peaks=fitted_peaks,
        peak_profiles=profiles,
        r_squared=r_squared,
        background_model=background,
        background_parameters=_name_background_parameters(
            background,
            background_parameters,
            reference,
        ),
        covariance=covariance,
    )


def _as_vector(name: str, values: ArrayLike) -> NDArray[np.float64]:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if vector.size < 2:
        raise ValueError(f"{name} must contain at least two values.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values.")
    return vector


def _build_peak_parameters(
    peaks: Sequence[Peak],
    x_min: float,
    x_max: float,
    span: float,
    optimize_eta: bool,
) -> tuple[list[float], list[float], list[float]]:
    initial: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for peak in peaks:
        initial.extend([peak.amplitude, peak.center, peak.fwhm])
        lower.extend([0.0, x_min, np.finfo(float).eps])
        upper.extend([np.inf, x_max, span])
        if optimize_eta:
            initial.append(peak.eta)
            lower.append(0.0)
            upper.append(1.0)
    return initial, lower, upper


def _build_background_parameters(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    background: BackgroundModel,
) -> tuple[list[float], list[float], list[float]]:
    low_percentile = float(np.percentile(y, 10))
    if background == "constant":
        return [low_percentile], [-np.inf], [np.inf]
    if background == "linear":
        return [low_percentile, 0.0], [-np.inf, -np.inf], [np.inf, np.inf]
    return [], [], []


def _peaks_from_parameters(
    templates: Sequence[Peak],
    params: Sequence[float],
    optimize_eta: bool,
) -> list[Peak]:
    fitted: list[Peak] = []
    width = 4 if optimize_eta else 3
    for index, template in enumerate(templates):
        offset = index * width
        amplitude, center, fwhm = params[offset : offset + 3]
        eta = params[offset + 3] if optimize_eta else template.eta
        fitted.append(
            Peak(
                name=template.name,
                center=float(center),
                amplitude=float(amplitude),
                fwhm=float(fwhm),
                eta=float(eta),
            )
        )
    return fitted


def _evaluate_background(
    x: NDArray[np.float64],
    background: BackgroundModel,
    params: Sequence[float],
    reference: float,
    fixed_shirley: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    if background == "none":
        return np.zeros_like(x, dtype=float)
    if background == "constant":
        return np.full_like(x, params[0], dtype=float)
    if background == "linear":
        return linear_background(x, params[0], params[1], reference)
    if background == "shirley":
        if fixed_shirley is None:
            raise ValueError("Shirley background was not initialized.")
        return fixed_shirley
    raise ValueError(f"Unsupported background model: {background!r}.")


def _name_background_parameters(
    background: BackgroundModel,
    params: Sequence[float],
    reference: float,
) -> dict[str, float]:
    if background == "constant":
        return {"intercept": float(params[0])}
    if background == "linear":
        return {
            "intercept": float(params[0]),
            "slope": float(params[1]),
            "reference": float(reference),
        }
    return {}
