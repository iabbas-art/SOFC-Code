"""Command-line interface for XPS spectrum fitting."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .fitting import fit_spectrum
from .models import Peak


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        energy, intensity = load_spectrum(
            args.input,
            delimiter=args.delimiter,
            no_header=args.no_header,
            energy_column=args.energy_column,
            intensity_column=args.intensity_column,
        )
        peaks = [parse_peak_spec(spec, index + 1) for index, spec in enumerate(args.peak)]
        result = fit_spectrum(
            energy,
            intensity,
            peaks,
            background=args.background,
            optimize_eta=args.optimize_eta,
        )
        summary = {
            "r_squared": result.r_squared,
            "background_model": result.background_model,
            "background_parameters": result.background_parameters,
            "peaks": [
                {
                    "name": peak.name,
                    "center": peak.center,
                    "amplitude": peak.amplitude,
                    "fwhm": peak.fwhm,
                    "eta": peak.eta,
                }
                for peak in result.peaks
            ],
        }

        if args.output:
            write_fit_csv(args.output, result)
        if args.summary:
            args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        else:
            print(json.dumps(summary, indent=2))
        if args.plot:
            write_plot(args.plot, result)
    except Exception as exc:
        print(f"xps-fit: error: {exc}", file=sys.stderr)
        return 1

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit an XPS spectrum from CSV data with pseudo-Voigt peaks.",
    )
    parser.add_argument("input", type=Path, help="CSV file containing energy and intensity columns.")
    parser.add_argument(
        "--peak",
        action="append",
        required=True,
        help=(
            "Initial peak guess. Use name:center:amplitude:fwhm[:eta] or "
            "center:amplitude:fwhm[:eta]. Repeat for multiple peaks."
        ),
    )
    parser.add_argument(
        "--background",
        choices=["none", "constant", "linear", "shirley"],
        default="linear",
        help="Background model to use during fitting.",
    )
    parser.add_argument(
        "--optimize-eta",
        action="store_true",
        help="Fit the pseudo-Voigt Lorentzian fraction for each peak.",
    )
    parser.add_argument(
        "--energy-column",
        help="Energy column name or zero-based index. Defaults to the first column.",
    )
    parser.add_argument(
        "--intensity-column",
        help="Intensity column name or zero-based index. Defaults to the second column.",
    )
    parser.add_argument(
        "--delimiter",
        default=",",
        help="Input CSV delimiter. Defaults to ','.",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="Read the input as numeric data without a header row.",
    )
    parser.add_argument("--output", type=Path, help="Optional output CSV for fitted curves.")
    parser.add_argument("--summary", type=Path, help="Optional output JSON summary.")
    parser.add_argument("--plot", type=Path, help="Optional plot image path. Requires matplotlib.")
    return parser


def parse_peak_spec(spec: str, number: int) -> Peak:
    """Parse a CLI peak specification."""

    parts = [part.strip() for part in re.split(r"[:,]", spec) if part.strip()]
    if len(parts) not in {3, 4, 5}:
        raise ValueError(f"Invalid peak specification {spec!r}.")

    if _is_number(parts[0]):
        name = f"peak_{number}"
        numeric_parts = parts
    else:
        name = parts[0]
        numeric_parts = parts[1:]

    if len(numeric_parts) not in {3, 4}:
        raise ValueError(f"Invalid peak specification {spec!r}.")

    center, amplitude, fwhm = (float(value) for value in numeric_parts[:3])
    eta = float(numeric_parts[3]) if len(numeric_parts) == 4 else 0.5
    return Peak(name=name, center=center, amplitude=amplitude, fwhm=fwhm, eta=eta)


def load_spectrum(
    path: Path,
    *,
    delimiter: str,
    no_header: bool,
    energy_column: str | None,
    intensity_column: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load spectrum columns from a CSV file."""

    if no_header:
        data = np.loadtxt(path, delimiter=delimiter, comments="#")
        data = np.atleast_2d(data)
        energy_index = int(energy_column) if energy_column is not None else 0
        intensity_index = int(intensity_column) if intensity_column is not None else 1
        return data[:, energy_index], data[:, intensity_index]

    data = np.genfromtxt(
        path,
        delimiter=delimiter,
        names=True,
        dtype=float,
        comments="#",
        encoding=None,
        autostrip=True,
    )
    if data.dtype.names is None:
        raise ValueError("Input file must contain a header row unless --no-header is used.")

    names = data.dtype.names
    energy_name = _resolve_column(names, energy_column, fallback_index=0)
    intensity_name = _resolve_column(names, intensity_column, fallback_index=1)
    return np.atleast_1d(data[energy_name]), np.atleast_1d(data[intensity_name])


def write_fit_csv(path: Path, result) -> None:
    """Write fitted spectrum curves to CSV."""

    peak_columns = [(f"peak_{_safe_name(name)}", values) for name, values in result.peak_profiles.items()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "energy",
                "intensity",
                "background",
                "fit",
                "residual",
                *[name for name, _ in peak_columns],
            ]
        )
        for row_index in range(result.energy.size):
            writer.writerow(
                [
                    result.energy[row_index],
                    result.intensity[row_index],
                    result.background[row_index],
                    result.fit[row_index],
                    result.residuals[row_index],
                    *[values[row_index] for _, values in peak_columns],
                ]
            )


def write_plot(path: Path, result) -> None:
    """Write a plot of the fitted spectrum."""

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Plot output requires matplotlib. Install it with "
            "`python3 -m pip install -e '.[plot]'`."
        ) from exc

    fig, axis = plt.subplots()
    axis.plot(result.energy, result.intensity, "o", markersize=3, label="data")
    axis.plot(result.energy, result.fit, "-", label="fit")
    axis.plot(result.energy, result.background, "--", label="background")
    for name, profile in result.peak_profiles.items():
        axis.plot(result.energy, result.background + profile, ":", label=name)
    axis.set_xlabel("Binding energy / eV")
    axis.set_ylabel("Intensity")
    if result.energy[0] > result.energy[-1]:
        axis.invert_xaxis()
    axis.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _resolve_column(names: tuple[str, ...], requested: str | None, fallback_index: int) -> str:
    if requested is None:
        if fallback_index >= len(names):
            raise ValueError(f"Input file does not contain column {fallback_index}.")
        return names[fallback_index]

    if requested.isdigit():
        index = int(requested)
        if index >= len(names):
            raise ValueError(f"Input file does not contain column {index}.")
        return names[index]

    if requested in names:
        return requested

    normalized = _normalize_name(requested)
    for name in names:
        if _normalize_name(name) == normalized:
            return name

    available = ", ".join(names)
    raise ValueError(f"Column {requested!r} not found. Available columns: {available}.")


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_") or "peak"


if __name__ == "__main__":
    raise SystemExit(main())
