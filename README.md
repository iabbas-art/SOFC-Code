# SOFC-Code

Utilities for fitting X-ray photoelectron spectroscopy (XPS) spectra.

## XPS fitting

This repository provides a small Python package and command-line tool for
fitting XPS spectra with pseudo-Voigt peaks and common background models.

### Install

```bash
python3 -m pip install -e .
```

Plot export is optional:

```bash
python3 -m pip install -e ".[plot]"
```

### Command-line usage

Input data should be a CSV file with an energy column and an intensity column.
When column names are not specified, the first two columns are used.

```bash
xps-fit spectrum.csv \
  --peak Ni2p3_2:852.6:1200:1.1:0.4 \
  --peak Ni2p1_2:870.0:600:1.4:0.5 \
  --background shirley \
  --output fit.csv \
  --summary fit.json
```

Peak guesses use the format:

```text
name:center:amplitude:fwhm[:eta]
```

where `eta` is the Lorentzian fraction of the pseudo-Voigt profile. Omit the
name to use automatic names, for example `852.6:1200:1.1`.

Supported background models:

- `none`
- `constant`
- `linear`
- `shirley`

### Python usage

```python
import numpy as np

from xps_fitting import Peak, fit_spectrum

energy = np.loadtxt("spectrum.csv", delimiter=",", skiprows=1, usecols=0)
intensity = np.loadtxt("spectrum.csv", delimiter=",", skiprows=1, usecols=1)

result = fit_spectrum(
    energy,
    intensity,
    [
        Peak("main", center=852.6, amplitude=1200, fwhm=1.1, eta=0.4),
        Peak("satellite", center=856.1, amplitude=300, fwhm=1.8, eta=0.6),
    ],
    background="shirley",
)

print(result.r_squared)
for peak in result.peaks:
    print(peak)
```
