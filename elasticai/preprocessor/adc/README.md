# ConversionResampler (ADC)

Preprocessing module that emulates an **Analog-Digital Converter (ADC)** on pre-recorded transient data. It optionally **resamples** the input signal to a new sampling rate and then **quantizes** it to a fixed-point (FxP) or integer representation. The result can be exported as a hardware design (C for MCU/PC, Verilog for FPGA) that replays the data stream.

## How it works

`ConversionResampler` processes data in two stages inside `forward_float()`:

1. **Resampling** (`_do_resample`)
   - The ratio `srate_new / srate_orig` is converted into a fraction `p/q`.
   - The signal is resampled with `scipy.signal.resample_poly` (Hamming window, `padtype="mean"`).
   - To avoid edge artifacts, the first sample is subtracted before and added after resampling (DC offset removal).
   - Resampling is skipped if `srate_new == 0.0`, `srate_new == srate_orig` or the data contains only one sample.

2. **Quantization**, depending on `method`:

   | `method`                                  | Input data                          | Behaviour                                                                                                                       |
   | ----------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
   | `ConversionResamplerTargets.FromVoltage`  | Analog values in `[vneg, vpos]`     | Clamps to the voltage range, maps to ADC codes with the step size `lsb = (vpos - vneg) / 2**total_bits` and converts to FxP/int |
   | `ConversionResamplerTargets.FromFxp`      | Fixed-point (rational) values       | Clamps to the representable FxP range and re-quantizes to the new bit configuration                                              |
   | `ConversionResamplerTargets.FromInteger`  | Integer codes                       | Clamps to the integer range, converts to rational values and re-quantizes                                                        |

   The output representation is selected by `is_int_output`:
   - `True`: integer codes (`int8/16/32/64` or `uint8/16/32/64`, chosen from `total_bits` and `is_signed`)
   - `False`: fixed-point values as rational numbers (`float32`)

   For `FromVoltage`, `vneg` is mapped to the lowest code and `vpos` to the highest code of the configured FxP format. E.g. for a signed `FxP(12, 11)` the voltage range `[-0.1 V, 0.1 V]` is mapped to `[-1.0, 1.0)`.

## Settings

Configuration is done with `ConversionResamplerSettings`:

| Attribute       | Type                         | Description                                                            |
| --------------- | ---------------------------- | ---------------------------------------------------------------------- |
| `method`        | `ConversionResamplerTargets` | Type of the input data (`FromVoltage`, `FromFxp`, `FromInteger`)       |
| `total_bits`    | `int`                        | Total number of bits of the output format                              |
| `frac_bits`     | `int`                        | Number of fractional bits (`0` = integer only)                         |
| `is_signed`     | `bool`                       | Signed (`True`) or unsigned (`False`) conversion                       |
| `is_int_output` | `bool`                       | Output as integer (`True`) or fixed-point (`False`)                    |
| `srate_orig`    | `float`                      | Sampling rate of the input data stream [Hz]                            |
| `srate_new`     | `float`                      | Sampling rate of the output data stream [Hz] (`0.0` = no resampling)   |
| `vneg`          | `float`                      | Minimum (negative) input voltage (default `-1.0`)                      |
| `vpos`          | `float`                      | Maximum (positive) input voltage (default `1.0`)                       |

Derived properties:

- `vcm`: common-mode voltage `(vpos + vneg) / 2`
- `lsb`: voltage of the least significant bit `(vpos - vneg) / 2**total_bits`

A ready-to-use unsigned 8-bit configuration for a 0 … 1.8 V range is available as `ConversionResamplerSettingsDefault`.

## Usage

```python
from elasticai.preprocessor import PreprocessingSequential
from elasticai.preprocessor.adc import (
    ConversionResampler,
    ConversionResamplerSettings,
    ConversionResamplerTargets,
)

settings = ConversionResamplerSettings(
    method=ConversionResamplerTargets.FromVoltage,
    total_bits=12,
    frac_bits=11,
    is_signed=True,
    is_int_output=False,
    srate_orig=1000.0,
    srate_new=2000.0,
    vneg=-0.1,
    vpos=0.1,
)

dut = PreprocessingSequential(ConversionResampler(settings=settings))
out = dut(x=data, fs=sampling_rate)   # out.data, out.sampling_rate
```
An example for applying input data (top) and returning the conversion data (bottom):
<p>
<img src="elasticai/preprocessor/adc/docu/example_adc.svg" width="600">
</p>
Notes:

- When called with a `DataTransient` (`__call__`), `srate_orig` is overwritten by the sampling rate of the incoming data. The output carries `srate_new` as its sampling rate.
- `forward_float(x)` can also be used directly on a `numpy` array (shape `(num_samples,)`).

### Additional helpers

| Method                                                                   | Description                                                                         |
| ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- |
| `do_cut_transient(data, t_range_sec, use_srate_orig=True)`               | Cuts the transient signal to `[start, stop]` in seconds (empty list = no cut)       |
| `do_cut_labels(label_id, label_pos, t_range_sec, use_srate_orig=True)`   | Cuts event labels and their positions to the same time range                        |
| `add_trigger_list(trgg)`                                                 | Adds trigger positions that are included in the generated hardware design           |

Both cut functions raise a `ValueError` if `srate_orig` or `srate_new` is `0.0`, if the time range has a wrong order or if it does not have exactly 0 or 2 entries.

### Hardware design generation

`create_design(id, target, path2save, ...)` exports the quantized data as a replayer:

| `target`        | Output                                                                                |
| --------------- | ------------------------------------------------------------------------------------- |
| `"mcu"`, `"pc"` | C code (`c_compile.build_replayer` / `build_replayer_with_trigger` if triggers exist)  |
| `"fpga"`        | Verilog replayer plus `replayer_<id>_data.mem` (and `replayer_<id>_trgg.mem` with triggers) |

Requirements and behaviour:

- `forward_float()` must have been called before, otherwise a `ValueError` is raised.
- If the output was fixed-point (`is_int_output=False`), the data is automatically converted to integer codes for the export.
- When using `PreprocessingSequential`, the call `dut.create_design(settings=CreateSequentialSettings(...))` forwards this to all modules.

# Rescaler

Preprocessing module that **redefines the sample values of a digital data stream** to a desired output bit width and number format. It expects integer data (e.g. the output of an ADC or a filter) and maps it with one **affine mapping** onto the value range of the following model (fixed-point, or integer symmetric / asymmetric). The sampling rate is not changed.

Typical use case: the sensor delivers e.g. 24-bit signed codes, but the model works with 8 bits (e.g. `uint8` with zero point 128).

## How it works

`Rescaler.forward_float()` requires **integer input data**. Float arrays raise an `AttributeError`. All methods apply the same mapping

```
q = clip(round(x / scale) + zero_point, qmin, qmax)
```

and differ only in how `scale` and `zero_point` are calibrated (`qmin`/`qmax` = integer limits of the output format):

| `method`                  | Calibration                                                                  | Output                                       |
| ------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------- |
| `RescalerTargets.FxP`     | `x_min -> qmin`, `x_max -> qmax` (centered), uses the full range of the Q-format | float `q * 2**-frac_bits`                    |
| `RescalerTargets.IntAsym` | same as `FxP`                                                                | integer code `q`                             |
| `RescalerTargets.IntSym`  | `scale = max(abs(x_min), abs(x_max)) / qmax`, `zero_point = 0` (signed) or mid-range (unsigned) | integer code `q`, `[-qmax, qmax]` if signed |

The integer output dtype is chosen from `total_bits` and `is_signed` (`int8/16/32/64` or `uint8/16/32/64`). The hardware outputs always the integer code `q`, for `FxP` the binary point is given by `frac_bits`.

## Calibration (Python) and fixed mapping (hardware)

The data-adaptive part exists only in Python. The hardware applies the **fixed** affine mapping only. As in PyTorch, the module is switched between both modes by `train()` and `eval()` (`PreprocessingModule`, also available for `PreprocessingSequential`):

```python
dut = Rescaler(settings=settings)   # train mode (default): `forward_float` calibrates
dut(x_train)                        # min/max over the calibration data (can be called for several batches / channels)
dut.eval()                          # parameters are fixed now, `forward_float` does not adapt to the data anymore
y = dut(x)                          # fixed mapping in Python
dut.create_design(...)              # exports exactly these parameters
```

- In **train mode** (default, or after `train()`) every call of `forward_float` extends the accumulated value range (min of the minima, max of the maxima) and calibrates before the mapping. Use the training data set, not a single window. Data of a call is mapped with the range accumulated so far, so only the output after `eval()` is consistent for all data.
- In **eval mode** (`dut.eval()` or `dut.train(False)`) the parameters are fixed. Back to calibration with `dut.train()`; a calibration from scratch needs a new `Rescaler`.
- `apply_params(scaling, bias)` sets the parameters directly (e.g. from an earlier calibration) and switches to eval mode.
- `Rescaler(settings, update_params=False)` starts in eval mode (fixed parameters are required before the first `forward_float`, otherwise a `RuntimeError` is raised, as for `create_design`).
- `scale_safe` (> 1.0) leaves headroom for data that was not part of the calibration.
- Apply the same fixed parameters to the data of the model training, so the model sees the same value distribution as the hardware.
- `PreprocessingSequential.train()` / `.eval()` switch all modules, modules without data-dependent parameters ignore the mode.

## Power-of-two scale

With `scale_pow2=True` the scale is rounded up to a power of two (`scale = 2**shift`), so the hardware only needs a bit shift (no multiplier, no division):

```
shift > 0:  q = ((x + 2**(shift-1)) >> shift) + zero_point     (rounding half-up)
shift <= 0: q = (x << -shift) + zero_point
```

Python (`forward_float`), the C code and the Verilog module give **identical codes**. It costs up to 50 % of the output range (the scale is only rounded up, so calibration data never clips). `get_hw_params().shift` returns the exponent.

Without `scale_pow2` the scale is a float. Python and the C code (float division, rounding half-to-even) then differ at most by one code at ties, the Verilog module uses the integer approximation `mult / 2**mult_shift` of `1/scale` (`scale_mult_bits`, default 16 bit).

`get_hw_params()` returns the integer parameters (`zero_point`, `mult`, `mult_shift`, `shift`, `qmin`, `qmax`), `forward_quant(x, total_bits, is_signed)` is a bit-accurate model of the hardware (integer arithmetic, returns the integer codes, calibrates before in train mode).

## Settings

Configuration is done with `RescalerSettings`:

| Attribute          | Type              | Description                                                                              |
| ------------------ | ----------------- | ---------------------------------------------------------------------------------------- |
| `method`           | `RescalerTargets` | Rescaling method (`FxP`, `IntSym`, `IntAsym`)                                            |
| `scale_safe`       | `float`           | Safety margin on the value range (>= 1.0)                                                |
| `total_bits`       | `int`             | Total bit width of the output data                                                       |
| `frac_bits`        | `int`             | Number of fractional bits of the output format (only `FxP`)                              |
| `is_signed`        | `bool`            | Signed (`True`) or unsigned (`False`) **output**                                         |
| `scale_pow2`       | `bool`            | Scale is a power of two (bit shift in hardware)                                          |
| `is_signed_in`     | `bool \| None`    | Signed **input** of the hardware design, `None`: taken from the input format  |
| `scale_mult_bits`  | `int`             | Multiplier width if the scale is not a power of two                                      |

A default configuration (`FxP`, unsigned, 8 bits, 2 fractional bits) is available as `RescalerSettingsDefault`.

## Usage

```python
import numpy as np

from elasticai.preprocessor import DataTransient
from elasticai.preprocessor.adc import Rescaler, RescalerSettings, RescalerTargets

settings = RescalerSettings(
    method=RescalerTargets.IntSym,
    scale_safe=1.0,
    total_bits=8,
    frac_bits=0,
    is_signed=False,        # output: uint8, zero point 128
    scale_pow2=True,        # hardware: bit shift only
)

dut = Rescaler(settings=settings)
dut(DataTransient(data=np.array([-20000, 0, 18000], dtype=np.int32), sampling_rate=fs))   # calibration (train mode), e.g. 16-bit signed sensor codes
dut.eval()                                                                  # fixed parameters
y = dut(x=DataTransient(data=x, sampling_rate=fs)).data                 # uint8 values in [1, 255]
print(dut.get_hw_params())                                             # shift, zero_point, ...
```

An example for applying input data (top) and returning the rescaling data (bottom):
<p>
<img src="elasticai/preprocessor/adc/docu/example_rescaler.svg" width="600">
</p>

Notes:

- Called with a `DataTransient` (`__call__`), the module returns a new `DataTransient` with rescaled data and the **unchanged sampling rate**.
- The module can be placed behind an ADC module (`ConversionResampler` with `is_int_output=True`) or a filter to adapt the bit width of the data stream.

### Hardware design generation

`create_design(id, target, path2save)` exports the calibrated mapping as hardware block:

The input format (`total_bitwidth`, `is_signed`) is the one of the last quantized run (`dut(x)` with `total_bits`) or is set with `set_input_format(total_bits, is_signed)`.

| `target`                                                       | Output                                                                                              |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| `BuildPlatformTargets.Workstation`, `BuildPlatformTargets.MCU` | C code (`c_compile.build_rescaler`): integer shift if `scale_pow2`, otherwise float32 division (FPU)  |
| `BuildPlatformTargets.FPGA`                                    | Verilog `rescaler_pow2` (`SHIFT`) or `rescaler_mult` (`SCALE_MULT`, `SCALE_SHIFT`)                    |

Requirements and behaviour:

- `total_bitwidth` and `is_signed` describe the **input data** of the block (`settings.is_signed_in` overrides `is_signed`). The output format comes from the settings. Signed input with unsigned output (e.g. sensor codes to `uint8`) is supported.
- The module has to be calibrated (`forward_float` in train mode or `apply_params`; call `eval()` before to fix the parameters), otherwise a `RuntimeError` is raised.
- `target` can be given as string or as `BuildPlatformTargets`.
- Signed `IntSym` output uses the symmetric range `[-qmax, qmax]` in Python, C and Verilog (`SYMMETRIC_RANGE`).
- The generated C code is written for a 32-bit MCU with a single-precision FPU (RP2350 ARM cores, Cortex-M33):
  - `scale_pow2`: integer only, `q = clip((data * mult + add) >> shift)` with the rounding offset and the zero point folded into `add`. The accumulator is `int32_t` if the value range allows it, otherwise `int64_t`. A right shift of negative values has to be an arithmetic shift (as for all common compilers).
  - other scales: `q = clip(rint(data / scale) + zero_point)` in `float` (no `double`, no 64 bit integer). `float` is exact for outputs up to 24 bit, wider outputs are rejected (`ValueError`, use `scale_pow2=True`).
  - Without an FPU (e.g. the Hazard3 RISC-V cores of the RP2350) use a power-of-two scale.
- The Verilog blocks need no input register for one sample and fold the rounding offset and the zero point into one constant. For several samples (`NUM_SAMPLES > 1`) they work serially with one calculation unit and one shared shift register for the input word and the results (slot width `max(BITWIDTH_IN, BITWIDTH_OUT)`), so `DATA_OUT` holds intermediate values during the calculation and is valid from the `DATA_VALID` pulse until the next `DO_CALC`. The blocks use the sample interface: a rising edge of `DO_CALC` takes `DATA_IN`, `DATA_VALID` is high for one cycle (1 clock cycle later for one sample, else `NUM_SAMPLES + 1`), the reset is synchronous. `rescaler_mult` rounds half-up like `rescaler_pow2` and `Rescaler.forward_quant` (the float model `forward_float` rounds half-even, so both differ at exact ties by one code at most).
- The Verilog blocks are tested in a codesign flow (`elasticai/preprocessor_plugins/adc/tests/rescaler_{pow2,mult}_verilog_test.py::test_codesign`): calibrated `Rescaler` -> `create_design` -> simulation (cocotb, Icarus) -> the output has to equal the bit-accurate model `Rescaler.forward_quant` (marker `simulation`).
