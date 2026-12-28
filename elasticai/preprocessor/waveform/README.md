# Waveform Generator

The `WaveformGenerator` **generates transient signals from waveform templates**, e.g. as stimulation signal or as test
input for the preprocessing pipeline. It also exports a waveform as look-up table (LUT) for hardware.

## How it works

`generate_waveform(time_points, time_duration, waveform_select, polarity_cathodic)` places one waveform for each
entry of the lists: the waveform `waveform_select[i]` with the length `time_duration[i]` starts at `time_points[i]`
(all times in seconds). `polarity_cathodic[i]=True` inverts it. The signal has the length
`2 * time_points[-1] + time_duration[-1]` and is returned as `WaveformSignal` (`time`, `signal`, `fs`, `rms`).

| Waveform        | Shape                                       |
| --------------- | ------------------------------------------- |
| `RECT_HALF`     | constant 1                                  |
| `RECT_FULL`     | rectangle: +1, then -1                      |
| `LIN_RISE`      | linear rise from 0 to 1                     |
| `LIN_FALL`      | linear fall from 1 to 0                     |
| `SINE_HALF`     | positive half of a sine                     |
| `SINE_HALF_INV` | 1 minus the positive half of a sine         |
| `SINE_FULL`     | one period of a sine                        |
| `TRI_HALF`      | triangle from 0 to 1 and back to 0          |
| `TRI_FULL`      | one period of a triangle                    |
| `SAW_POS`       | rising sawtooth from -1 to 1                |
| `SAW_NEG`       | falling sawtooth from 1 to -1               |
| `GAUSS`         | Gaussian pulse                              |
| `ZERO`          | zero                                        |
| `EAP`           | extracellular action potential (spike, 1.6 ms) |

`get_dictionary_classes()` returns this list. Further functions:

- `generate_waveform_quant_fxp(..., bitwidth, bitfrac, signed, do_opt)`: the same signal as fixed-point values (only
  `SINE_FULL`, `RECT_FULL`, `TRI_FULL`). `do_opt=True` returns only the first quarter (the rest follows by symmetry).
- `generate_biphasic_waveform(anodic_wvf, anodic_duration, cathodic_wvf, cathodic_duration, intermediate_duration,
  do_cathodic_first, do_charge_balancing)`: biphasic stimulation pulse with an optional pause and charge balancing,
  returned as dictionary with `t` and `y`.
- `build_random_timestamps(count, min_gap, max_gap)`: sorted random time points.
- `check_charge_balancing(signal)`: remaining charge (area) of a signal.

The `WaveformGenerator` is no `PreprocessingModule`: it generates data and is not used in a `PreprocessingSequential`.

## Usage

```python
from elasticai.preprocessor.waveform import WaveformGenerator

dut = WaveformGenerator(sampling_rate=20e3)
signal = dut.generate_waveform(
    time_points=[1e-3, 5e-3],
    time_duration=[2e-3, 2e-3],
    waveform_select=["SINE_FULL", "TRI_FULL"],
    polarity_cathodic=[False, True],
)
```

An example with some of the waveforms, see [`docu/_example.py`](docu/_example.py):
<p>
<img src="docu/example.svg" width="600">
</p>

### Hardware design generation

`create_design(waveform, num_params, is_signed, target, bitwidth, id, path2save, use_bram, do_opt)` exports one
period of the waveform as LUT with `num_params` values and returns the values.

| `target` (case-insensitive) | Status                                                                        |
| --------------------------- | ----------------------------------------------------------------------------- |
| `"mcu"`, `"pc"` (C code)    | LUT in C (`use_bram` raises an `AttributeError`)                              |
| `"fpga"` (Verilog)          | LUT in logic (`waveform_lut_*`) or in a block RAM with `use_bram=True` (`waveform_ram_*`) |

- Only `SINE_FULL`, `RECT_FULL` and `TRI_FULL` are supported.
- `do_opt=True` stores only a quarter of the period (`*_opt` designs), the rest is built by symmetry.

```python
dut.create_design(
    waveform="SINE_FULL", num_params=32, is_signed=True, target="fpga", bitwidth=8, id="0", path2save=path
)
```

With `add_skeleton=True` the folder also gets `skeleton_waveform.v`, which plays the waveform on an FPGA and records it for
the host (see its header for the addresses). The tests on the elasticAI.env6-mini use it:
`uv run --group hardware pytest -m hardware`.
