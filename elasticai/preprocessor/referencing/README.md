# Referencing

Preprocessing module that **removes signal components which all channels have in common** (e.g. artefacts or a
shared reference potential) from a multi-channel data stream. The method is the common average referencing (CAR).

## How it works

| Input shape                         | Calculation                                                                                    |
| ----------------------------------- | ---------------------------------------------------------------------------------------------- |
| `(num_channels, num_samples)`       | `x - mean(x, over all channels)`: the mean of all channels is subtracted from every channel    |
| `(num_rows, num_cols, num_samples)` | Electrode grid: from every electrode the mean of its neighbours (`kernel_size x kernel_size`, without the electrode itself) is subtracted |

Notes:

- The module needs all channels at once. Inside a `PreprocessingSequential` each channel is processed on its own, so
  call the module directly with the multi-channel data.
- A single channel `(num_samples,)` is its own mean: the output is zero.
- `kernel_size` is only used for the electrode grid. It must be odd and greater than one.
- The module is stateless: the reference is calculated from the data of each call.

## Settings

Configuration is done with `ReferencingSettings`:

| Attribute     | Type                 | Description                                                          |
| ------------- | -------------------- | -------------------------------------------------------------------- |
| `method`      | `ReferencingTargets` | Referencing method (`CAR`)                                           |
| `kernel_size` | `int`                | Size of the neighbourhood for the electrode grid (odd, > 1)          |

`method` can also be given as lowercase string (`"car"`). A default configuration (`CAR`, `kernel_size=1`) is
available as `ReferencingSettingsDefault`.

## Usage

```python
import numpy as np

from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor.referencing import Referencing, ReferencingSettings, ReferencingTargets

dut = Referencing(settings=ReferencingSettings(method=ReferencingTargets.CAR, kernel_size=1))

x = np.random.randn(4, 1000)                                  # 4 channels with 1000 samples each
y = dut(DataTransient(data=x, sampling_rate=1000.0)).data     # mean of all channels removed
```

An example for applying input data (top) and returning the referenced data (bottom), see [`docu/_example.py`](docu/_example.py):
<p>
<img src="docu/example.svg" width="600">
</p>

### Hardware design generation

There is no hardware design yet: `create_design` raises a `NotImplementedError` for all targets. A quantized run
computes in float and rounds / saturates the output.
