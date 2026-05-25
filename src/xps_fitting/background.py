"""Background estimators for XPS spectra."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def linear_background(
    x: ArrayLike,
    intercept: float,
    slope: float = 0.0,
    reference: float | None = None,
) -> NDArray[np.float64]:
    """Evaluate a linear background using a stable x-axis reference."""

    values = np.asarray(x, dtype=float)
    if reference is None:
        reference = float(np.mean(values))
    return intercept + slope * (values - reference)


def shirley_background(
    x: ArrayLike,
    y: ArrayLike,
    *,
    max_iter: int = 100,
    tolerance: float = 1e-7,
) -> NDArray[np.float64]:
    """Estimate an iterative Shirley background.

    The calculation is performed on the x-axis sorted in ascending order and
    then mapped back to the input order, so both increasing and decreasing XPS
    binding-energy axes are supported.
    """

    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if x_values.shape != y_values.shape:
        raise ValueError("x and y must have the same shape.")
    if x_values.ndim != 1:
        raise ValueError("x and y must be one-dimensional.")
    if x_values.size < 2:
        raise ValueError("At least two points are required.")
    if not np.all(np.isfinite(x_values)) or not np.all(np.isfinite(y_values)):
        raise ValueError("x and y must contain only finite values.")

    order = np.argsort(x_values)
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(order.size)
    x_sorted = x_values[order]
    y_sorted = y_values[order]

    start = float(y_sorted[0])
    stop = float(y_sorted[-1])
    background = np.linspace(start, stop, y_sorted.size)

    for _ in range(max_iter):
        signal = np.maximum(y_sorted - background, 0.0)
        cumulative = _cumulative_trapezoid(x_sorted, signal)
        total = cumulative[-1]
        if total <= np.finfo(float).eps:
            break

        updated = start + (stop - start) * cumulative / total
        change = np.linalg.norm(updated - background) / max(
            np.linalg.norm(background),
            np.finfo(float).eps,
        )
        background = updated
        if change < tolerance:
            break

    return background[inverse_order]


def _cumulative_trapezoid(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> NDArray[np.float64]:
    cumulative = np.zeros_like(y, dtype=float)
    if y.size > 1:
        dx = np.diff(x)
        areas = 0.5 * (y[:-1] + y[1:]) * dx
        cumulative[1:] = np.cumsum(areas)
    return cumulative
