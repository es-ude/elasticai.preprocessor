# Thresholding

Preprocessing module that **calculates a threshold** from a transient data stream, e.g. for the following event
detection. The output has the same length as the input: one threshold value for each sample.

## How it works

| `method`                                   | String        | Threshold                                                        | Hardware |
| ------------------------------------------ | ------------- | ---------------------------------------------------------------- | -------- |
| `ThresholdTargets.Constant`                | `"constant"`  | `thr_val`                                                        | constant |
| `ThresholdTargets.AbsoluteMean`            | `"median_abs"`| `median(abs(x))`                                                 | constant |
| `ThresholdTargets.MedianAbsoluteDeviation` | `"mad"`       | `median(abs(x - median(x))) / 0.6745` (estimate of the standard deviation) | constant |
| `ThresholdTargets.MovingAverage`           | `"mavg"`      | Mean of the last `window_length` samples (incl. the current one) | moving   |
| `ThresholdTargets.MovingAverageAbsolute`   | `"mavg_abs"`  | Mean of the last `window_length` absolute values                 | moving   |
| `ThresholdTargets.RmsNorm`                 | `"rms_norm"`  | `sqrt(mean(x^2))`                                                | constant |
| `ThresholdTargets.RmsBlackrock`            | `"rms_black"` | `4.5 * sqrt(mean(x^2))` (as in Blackrock systems)                | constant |
| `ThresholdTargets.Welford`                 | `"welford"`   | Running standard deviation (Welford online algorithm)            | moving   |

Notes:

- The methods marked as constant calculate one value from the data and become a constant in hardware. In eval mode
  (`dut.eval()`) this value is fixed: the module returns the value of the last run in train mode.
- `do_quant=True` rounds the threshold down to an integer.
- Absolute values like `thr_val` are given in codes if the input is quantized.
- `get_threshold_position(xin, pre_time)` returns the start positions where the input reaches the threshold
  (minus `pre_time`), as used by the event windower.

## Settings

Configuration is done with `ThresholdSettings`:

| Attribute       | Type               | Description                                                       |
| --------------- | ------------------ | ----------------------------------------------------------------- |
| `method`        | `ThresholdTargets` | Threshold method (see above)                                      |
| `sampling_rate` | `float`            | Sampling rate of the input data stream [Hz]                       |
| `window_sec`    | `float`            | Window length of the moving methods [s] (`window_length = window_sec * sampling_rate`) |
| `thr_val`       | `float` or `int`   | Value of the constant threshold (only `Constant`)                 |
| `do_quant`      | `bool`             | Rounding the threshold down to an integer                         |

A default configuration (`Constant`, 1000 Hz, 10 ms, `thr_val=0.1`) is available as `DefaultThresholdSettings`.

## Usage

```python
import numpy as np

from elasticai.preprocessor.thresholding import Thresholding, ThresholdSettings, ThresholdTargets

settings = ThresholdSettings(
    method=ThresholdTargets.MovingAverageAbsolute,
    sampling_rate=1000.0,
    window_sec=0.064,
    thr_val=0.0,
    do_quant=False,
)
dut = Thresholding(settings=settings)

x = np.random.randn(5000)
thr = dut.forward_float(x)          # moving mean of the absolute values over 64 samples
```

An example for applying input data (top) and returning the threshold (bottom), see [`docu/_example.py`](docu/_example.py):
<p>
<img src="docu/example.svg" width="600">
</p>

### Hardware design generation

`create_design(id, target, path2save)` exports the module as hardware block. The input format (`total_bitwidth`,
`is_signed`) is the one of the last quantized run or is set with `set_input_format(total_bits, is_signed)`.

| `target` (case-insensitive) | Status                                                                     |
| --------------------------- | -------------------------------------------------------------------------- |
| `"mcu"`, `"pc"` (C code)    | all methods (constant methods as constant, `mavg`, `mavg_abs`, `welford`)  |
| `"fpga"` (Verilog)          | `Constant`, `MovingAverage`, `MovingAverageAbsolute`                       |

Requirements and behaviour:

- The constant of the design is the value of the last quantized run (`Constant`: `thr_val`), rounded half away from zero.
- The moving averages use a shift for a power of two `window_length` (rounded down), otherwise a division (rounded
  towards zero). They compute signed: unsigned codes >= 2^(total_bits-1) are read as negative.
- `MovingAverageAbsolute` approximates the absolute value of negative samples by the inversion (`~x = -x - 1`).
- The other methods raise a `NotImplementedError` for the Verilog design. `"asic"` raises a `ValueError`.
