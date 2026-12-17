# Windower

Preprocessing module that **cuts windows out of a transient data stream**, e.g. as input of a neural network.

## How it works

| `method_window`             | String       | Windows                                                                                       |
| --------------------------- | ------------ | --------------------------------------------------------------------------------------------- |
| `WindowerTargets.Sequence`  | `"sequence"` | Consecutive windows without overlap, the remaining samples at the end are dropped            |
| `WindowerTargets.Sliding`   | `"sliding"`  | A new window every `window_length - overlap_length` samples, the first ones filled up with zeros |
| `WindowerTargets.Event`     | `"event"`    | A window at each event: where the preprocessed input reaches the threshold, starting `pre_time` before |

Event mode:

- The input is preprocessed with `method_input` (`normal`, `absolute`, `neo`, ...) and compared with the threshold of
  `method_thr` (`Constant`: `threshold`). It uses the classes of the [event detection](../eventdetection/README.md) and
  the [thresholding](../thresholding/README.md).
- Every new crossing of the threshold starts a window. Ringing signals can result in several windows per event.
- Windows at the borders of the signal are filled up with the first / last value.

Notes:

- The output is a `DataWaveform` with the windows `(num_windows, window_length)`.
- The number of windows depends on the data in event mode: process each channel on its own.
- `threshold` is given in codes if the input is quantized.
- In a quantized run, sequence mode with overlap slides like the Verilog design (a warning is logged).

## Settings

Configuration is done with `WindowSettings`:

| Attribute       | Type                        | Description                                                        |
| --------------- | --------------------------- | ------------------------------------------------------------------ |
| `sampling_rate` | `float`                     | Sampling rate [Hz] (set from the input in `__call__`)              |
| `window_sec`    | `float`                     | Length of the window [s] (`window_length = window_sec * sampling_rate`) |
| `overlap_sec`   | `float`                     | Overlap of the sliding windows [s], smaller than `window_sec`      |
| `method_window` | `WindowerTargets`           | Windowing method (see above)                                       |
| `method_thr`    | `ThresholdTargets`          | Threshold method of the event mode (default `Constant`)            |
| `method_input`  | `EventPreprocessorsTargets` | Preprocessing of the event mode (default `Normal`)                 |
| `pre_time`      | `float`                     | Time before the event in the window [s] (event mode, default 0)    |
| `threshold`     | `float`                     | Constant threshold of the event mode (default 10)                  |

`method_window` and `method_thr` can also be given as lowercase string. A default configuration (`Sequence`, 1000 Hz,
100 ms, no overlap) is available as `DefaultWindowSettings`.

## Usage

```python
import numpy as np

from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor.windower import WindowerTargets, WindowSequencer, WindowSettings

settings = WindowSettings(
    sampling_rate=1000.0,
    window_sec=0.1,
    overlap_sec=0.05,
    method_window=WindowerTargets.Sliding,
)
dut = WindowSequencer(settings=settings)

x = np.random.randn(1000)
windows = dut(DataTransient(data=x, sampling_rate=1000.0)).data    # a window of 100 samples every 50 samples
```

An example for applying input data (top) and returning the overlaid event windows of each channel (bottom), see [`docu/_example.py`](docu/_example.py):
<p>
<img src="docu/example.svg" width="600">
</p>

### Hardware design generation

`create_design(id, target, path2save)` exports the module as hardware block. The input format (`total_bitwidth`,
`is_signed`) is the one of the last quantized run or is set with `set_input_format(total_bits, is_signed)`.

| `target` (case-insensitive) | Status                                                                                |
| --------------------------- | ------------------------------------------------------------------------------------- |
| `"mcu"`, `"pc"` (C code)    | `Sequence`, `Sliding`, `Event` (preprocessing, threshold and windowing)               |
| `"fpga"` (Verilog)          | sliding `WINDOWER` (`SAMPLES = window_length`, `NUM_SHIFT = window_length - overlap_length`) |

Requirements and behaviour:

- The Verilog windower always slides: `Sequence` is built with its overlap (no overlap: consecutive windows).
  `Event` has no Verilog design, it is also built as sliding windower.
- The Verilog windower outputs the whole window as vector (element 0, the oldest sample, at the highest bits) and has
  the input `NEXT_RDY` for the following network.
- `"asic"` raises a `ValueError`.
