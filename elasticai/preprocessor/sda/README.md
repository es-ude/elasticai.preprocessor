# Spike Detection Algorithm (SDA)

Preprocessing module that **detects events in a transient data stream and cuts out aligned frames** (e.g. spike
waveforms). It chains the building blocks of the [event detection](../eventdetection/README.md) and the
[thresholding](../thresholding/README.md).

## How it works

1. `EventPreprocessor` (`method`, `dx_sda`, `f_filt`): preprocessing of the comparator input, e.g. absolute value or NEO.
2. `Thresholding` (`mode_thr`, window `t_frame_length`): threshold of the preprocessed signal. For `Constant` the value
   is set with `apply_threshold(thr)`.
3. `EventDetection` (without hysteresis): start positions of the events.
4. Frame extraction: for each event a larger frame (from `dt_offset` before the event) is cut out of the **input**
   signal. The `FrameAligner` (`mode_align`, `t_frame_start`) finds the feature in it, then the aligned frame of
   `t_frame_length` is cut out. Frames which do not fit into the signal are skipped.

The output is a `DataWaveform` with the frames `(num_frames, frame_length)`, their start positions (`xpos`) and the
label 255 (unknown). With a quantized input the frames keep its format (`total_bits`, `is_signed`).

Notes:

- The number of frames depends on the data: process each channel on its own (not in a `PreprocessingSequential`).
- Every new crossing of the threshold starts a new frame. Ringing signals can result in several frames per event.
- `get_frames_from_positions(xraw, xpos, xoffset)` cuts aligned frames at given positions (e.g. ground truth).

## Settings

Configuration is done with `SDASettings`:

| Attribute        | Type                        | Description                                                          |
| ---------------- | --------------------------- | -------------------------------------------------------------------- |
| `method`         | `EventPreprocessorsTargets` | Preprocessing of the comparator input (`normal`, `absolute`, `neo`, ...) |
| `mode_thr`       | `ThresholdTargets`          | Threshold method (`Constant` with `apply_threshold`, `mad`, ...)     |
| `mode_align`     | `FrameAlignmentTargets`     | Aligning feature (`max`, `min`, `absmax`, ...)                       |
| `dx_sda`         | `list[int]`                 | Distance `k` of the preprocessing operators                          |
| `sampling_rate`  | `float`                     | Sampling rate [Hz] (set from the input in `__call__`)                |
| `t_frame_length` | `float`                     | Length of the aligned frame [s]                                      |
| `t_frame_start`  | `float`                     | Position of the feature in the aligned frame [s]                     |
| `dt_offset`      | `float`                     | Time before the event where the larger frame starts [s]              |
| `f_filt`         | `list[float]`               | Filter frequencies for `eed` and `sbp` [Hz]                          |

A default configuration (20 kHz, `eed`, `Constant`, `min`, 1.6 ms frames) is available as `DefaultSDASettings`.

## Usage

```python
import numpy as np

from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor.eventdetection import EventPreprocessorsTargets, FrameAlignmentTargets
from elasticai.preprocessor.sda import SDASettings, SpikeDetection
from elasticai.preprocessor.thresholding import ThresholdTargets

settings = SDASettings(
    method=EventPreprocessorsTargets.Absolute,
    mode_thr=ThresholdTargets.Constant,
    mode_align=FrameAlignmentTargets.AbsMax,
    dx_sda=[1],
    sampling_rate=1000.0,
    t_frame_length=0.2,
    t_frame_start=0.05,
    dt_offset=0.1,
    f_filt=[],
)
dut = SpikeDetection(settings=settings)
dut.apply_threshold(20e-3)

x = 1e-3 * np.random.randn(10000)
frames = dut(DataTransient(data=x, sampling_rate=1000.0))   # DataWaveform with data (num_frames, 200)
```

An example for applying input data (top) and returning the overlaid frames of each channel (bottom), see [`docu/_example.py`](docu/_example.py):
<p>
<img src="docu/example.svg" width="600">
</p>

### Hardware design generation

There is no hardware design yet: `create_design` raises a `NotImplementedError` for all targets. The building blocks
have their own designs, see [event detection](../eventdetection/README.md) and [thresholding](../thresholding/README.md).
