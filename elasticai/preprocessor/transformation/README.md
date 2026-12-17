# Transformation

Preprocessing module that **transforms a transient signal into its spectrum** (Fourier transformation with a window
function).

## How it works

| `method`                         | String       | Output                                                                              |
| -------------------------------- | ------------ | ----------------------------------------------------------------------------------- |
| `TransformationTargets.FFT`      | `"fft"`      | Amplitude spectrum of the positive frequencies: `2 / sum(w) * abs(FFT(w * x))`, DC value halved (a sine with amplitude `A` gives `A`) |
| `TransformationTargets.imagFFT`  | `"fft_imag"` | Complex spectrum of the positive frequencies (`numpy.fft.rfft(w * x)`)              |

The window `w` is selected with `method_window`:

| `WindowingTargets` | String       |
| ------------------ | ------------ |
| `Ones`             | `"ones"`     |
| `Hamming`          | `"hamming"`  |
| `Hanning`          | `"hanning"`  |
| `Gaussian`         | `"gaussian"` |
| `Bartlett`         | `"bartlett"` |
| `Blackman`         | `"blackman"` |

Notes:

- The input is one signal `(num_samples,)`. Transform each channel on its own.
- Called with a `DataTransient` (`__call__`), the module returns a `DataSpectral` with the spectrum (`data`), the
  frequencies (`freq`) and the sampling rate. `forward_float` returns only the spectrum.
- The functions `do_fft`, `do_fft_withimag` and `do_fft_inverse` provide the same transformations without the module.

## Settings

Configuration is done with `TransformationSettings`:

| Attribute       | Type                              | Description                                         |
| --------------- | --------------------------------- | --------------------------------------------------- |
| `method`        | `TransformationTargets` or `str`  | Transformation (`FFT`, `imagFFT`)                   |
| `method_window` | `WindowingTargets` or `str`       | Window function (see above)                         |
| `sampling_rate` | `float`                           | Sampling rate [Hz] (set from the input in `__call__`) |

A default configuration (`FFT`, `Hamming`, 1000 Hz) is available as `TransformationSettingsDefault`.

## Usage

```python
import numpy as np

from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor.transformation import (
    Transformation,
    TransformationSettings,
    TransformationTargets,
)

settings = TransformationSettings(
    method=TransformationTargets.FFT, method_window="hamming", sampling_rate=1000.0
)
dut = Transformation(settings=settings)

x = np.sin(2 * np.pi * 50 * np.arange(1000) / 1000.0)
spectrum = dut(DataTransient(data=x, sampling_rate=1000.0))    # spectrum.freq, spectrum.data
```

An example for applying input data (top) and returning the amplitude spectrum (bottom), see [`docu/_example.py`](docu/_example.py):
<p>
<img src="docu/example.svg" width="600">
</p>

### Hardware design generation

There is no hardware design yet: `create_design` raises a `NotImplementedError` for all targets.
