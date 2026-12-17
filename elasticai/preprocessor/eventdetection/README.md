# Event Detection

The subpackage contains the three building blocks to **detect events** (e.g. spikes or knocks) in a transient data
stream. They are used together by the [spike detection (SDA)](../sda/README.md) and the event mode of the
[windower](../windower/README.md), but can also be used on their own.

| Class               | Function                                                                          |
| ------------------- | --------------------------------------------------------------------------------- |
| `EventPreprocessor` | Preprocessing of the comparator input to increase the SNR (absolute value, NEO, ...) |
| `EventDetection`    | Comparator with optional hysteresis: event decision for each sample              |
| `FrameAligner`      | Aligning a cut-out frame to a feature (maximum, minimum, turning point, ...)     |

The classes are no `PreprocessingModule`: they can not be used in a `PreprocessingSequential`.

## How it works

### EventPreprocessor

| `method`                              | String       | Calculation                                                                         |
| ------------------------------------- | ------------ | ----------------------------------------------------------------------------------- |
| `EventPreprocessorsTargets.Normal`    | `"normal"`   | `x`                                                                                 |
| `EventPreprocessorsTargets.Absolute`  | `"absolute"` | `abs(x)`                                                                            |
| `EventPreprocessorsTargets.NEO`       | `"neo"`      | Non-linear energy operator: `x[n]^2 - x[n-k] * x[n+k]` (`k = window_size[0]`, k-NEO for `k > 1`) |
| `EventPreprocessorsTargets.MTEO`      | `"mteo"`     | Multiresolution Teager energy operator: maximum of the NEO for all `k` in `window_size` |
| `EventPreprocessorsTargets.ADO`       | `"ado"`      | Absolute difference operator: `abs(x[n] - x[n-k])`                                  |
| `EventPreprocessorsTargets.ASO`       | `"aso"`      | Amplitude slope operator: `x[n] * (x[n] - x[n-k])`                                  |
| `EventPreprocessorsTargets.EED`       | `"eed"`      | Enhanced energy derivation: square of the high-pass filtered signal (`f_filt[0]`)   |
| `EventPreprocessorsTargets.SBP`       | `"sbp"`      | Spike band power: absolute value of the band-pass filtered signal (`f_filt` with two values) |

Called with a `DataTransient`, a quantized input is computed in float and the output is not quantized anymore.

### EventDetection

`get_events(xin, threshold)` compares the input sample by sample with the threshold (an array of the same length) and
returns the event decision as boolean array. With hysteresis the event starts and ends at different levels
(`h = window_size`):

| `method`                            | String          | Event starts at | Event ends below |
| ----------------------------------- | --------------- | --------------- | ---------------- |
| `EventDetectionTargets.Normal`      | `"normal"`      | `thr`           | `thr`            |
| `EventDetectionTargets.PosHyst`     | `"pos_hyst"`    | `thr + h`       | `thr`            |
| `EventDetectionTargets.NegHyst`     | `"neg_hyst"`    | `thr`           | `thr - h`        |
| `EventDetectionTargets.DoubleHyst`  | `"double_hyst"` | `thr + h`       | `thr - h`        |

- `out_invert=True` inverts the output (event is low).
- `get_events_position(xin, threshold)` returns the positions where an event starts.
- `get_events_quant(xin, threshold, total_bits, is_signed)` behaves like the Verilog design: for unsigned codes with
  hysteresis `thr - h` is computed unsigned, a threshold below `h` wraps around.

### FrameAligner

`get_aligned_position(frame_in)` returns for each frame (one frame or an array `(num_frames, frame_length)`) the
position of the feature minus `align_sec * sampling_rate`:

| `method`                               | String     | Feature                                         |
| -------------------------------------- | ---------- | ----------------------------------------------- |
| `FrameAlignmentTargets.Normal`         | `"none"`   | no alignment: `offset_sec * sampling_rate`      |
| `FrameAlignmentTargets.Max`            | `"max"`    | maximum                                         |
| `FrameAlignmentTargets.Min`            | `"min"`    | minimum                                         |
| `FrameAlignmentTargets.PositiveTurning`| `"ptp"`    | largest rise (positive turning point)           |
| `FrameAlignmentTargets.NegativeTurning`| `"ntp"`    | largest fall (negative turning point)           |
| `FrameAlignmentTargets.AbsMax`         | `"absmax"` | maximum of the absolute value                   |
| `FrameAlignmentTargets.AbsMin`         | `"absmin"` | minimum of the absolute value                   |

## Settings

| Class                       | Attribute       | Type                        | Description                                                  |
| --------------------------- | --------------- | --------------------------- | ------------------------------------------------------------ |
| `EventPreprocessorSettings` | `method`        | `EventPreprocessorsTargets` | Preprocessing method (see above)                             |
|                             | `sampling_rate` | `float`                     | Sampling rate [Hz] (set from the input in `__call__`)        |
|                             | `window_size`   | `list[int]`                 | Distance `k` of the operators (MTEO: several values)         |
|                             | `f_filt`        | `list[float]`               | Filter frequencies [Hz] (EED: one, SBP: two values)          |
| `EventDetectionSettings`    | `method`        | `EventDetectionTargets`     | Comparator / hysteresis type (see above)                     |
|                             | `window_size`   | `int`                       | Width `h` of the hysteresis                                  |
|                             | `out_invert`    | `bool`                      | Event is low (True) or high (False)                          |
| `FrameAlignmentSettings`    | `method`        | `FrameAlignmentTargets`     | Aligning feature (see above)                                 |
|                             | `sampling_rate` | `float`                     | Sampling rate [Hz]                                           |
|                             | `offset_sec`    | `float`                     | Offset without alignment [s]                                 |
|                             | `align_sec`     | `float`                     | Position of the feature in the aligned frame [s]             |

`method` can also be given as lowercase string. Default configurations are available as
`DefaultEventPreprocessorSettings`, `DefaultEventDetectionSettings` and `DefaultFrameAlignmentSettings`.

## Usage

```python
import numpy as np

from elasticai.preprocessor.eventdetection import (
    EventDetection,
    EventDetectionSettings,
    EventDetectionTargets,
    EventPreprocessor,
    EventPreprocessorSettings,
    EventPreprocessorsTargets,
)

preprocessor = EventPreprocessor(
    EventPreprocessorSettings(
        method=EventPreprocessorsTargets.Absolute, sampling_rate=1000.0, window_size=[1], f_filt=[]
    )
)
detector = EventDetection(
    EventDetectionSettings(method=EventDetectionTargets.PosHyst, window_size=10, out_invert=False)
)

codes = np.random.randint(-128, 128, size=1000)
comparator_in = preprocessor.forward_float(codes)
events = detector.get_events(xin=comparator_in, threshold=np.full(codes.shape, 25))
```

An example for applying input data (top) and returning the event decision (bottom), see [`docu/_example.py`](docu/_example.py):
<p>
<img src="docu/example.svg" width="600">
</p>

### Hardware design generation

The classes take the format directly: `create_design(..., bitwidth, signed)`.

| Class               | `target` (case-insensitive)      | Status                                                                   |
| ------------------- | -------------------------------- | ------------------------------------------------------------------------ |
| `EventPreprocessor` | `"mcu"`, `"pc"` (C code)         | `Normal`, `Absolute`, `NEO` (others raise a `NotImplementedError`)       |
| `EventDetection`    | `"mcu"`, `"pc"` (C code)         | all methods                                                              |
| `EventDetection`    | `"fpga"`, `"asic"` (Verilog)     | all methods (`eventdetector_sub_*` without, `eventdetector_hyst_*` with hysteresis; signed and unsigned) |
| `FrameAligner`      | –                                | no design (`NotImplementedError`)                                        |

```python
detector.create_design(target="fpga", bitwidth=8, id="0", path2save=path, signed=True)
```
