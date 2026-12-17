# Overview of supported layers

The following layers can be used to apply for time series analysis.

## Methods for Pre-Processing Data Streams
The named layers are used to enable a hardware-aware time series analysis with deploying on different hardware types.
The layers are sorted for the position to use in the processing stage. We recommend to follow the instruction orders.

| Type                                                 | Subpackage name   | Function                                                                                      
|:-----------------------------------------------------|:------------------|:----------------------------------------------------------------------------------------------|
| [**ConversionResampler**](adc/README.md)            | *adc*             | Requantization the input data stream (data can be replayed via Testbench or MCU in hardware)  |
| [**Rescaler**](adc/README.md)                        | *adc*             | Rescaling the input data stream (from ADC to model)                                           |
| [**Downsampling**](downsampling/README.md)           | *downsampling*    | Adapting the bit resolution and sampling rate of the input data stream                        | 
| [**Referencing**](referencing/README.md)             | *referencing*     | Artefact suppress technique like CAR for multi-channel processing                             |
| [**Filtering**](filter/README.md)                    | *filter*          | Applying data filtering on data stream (FIR, IIR)                                             | 
| [**Event-Detecion**](eventdetection/README.md)       | *eventdetection*  | Apply a comparator on a data stream (normal, hysteresis)                                      | 
| [**FrameAligner**](eventdetection/README.md)         | *eventdetection*  | Aligning all detected frames to specified technique (min, max, ...)                           | 
| [**Preprocessor**](eventdetection/README.md)         | *eventdetection*  | Preprocessor Method (normal, abs, NEO) to comparator input to increase SNR                    | 
| [**Thresholding**](thresholding/README.md)           | *thresholding*    | Extract threshold values from input data stream for event-detection                           | 
| [**Normalization**](normalization/README.md)         | *normalization*   | Apply a data normalization (min-max, ...) on data segments to apply to DNNs                   | 
| [**Transformation**](transformation/README.md)       | *transformation*  | Apply a time-to-frequence transformation (FFT, Wavelet, ...)                                  | 
| [**Windower**](windower/README.md)                   | *windower*        | Extracting windows from data stream (sliding, sequence, event)                                | 
| [**Spike Detection Algorithm (SDA)**](sda/README.md) | *sda*             | Extracting event-based and aligned windows                                                    | 

## Quantized forward path

Every module has `forward_float` (ideal computation) and `forward_quant` (integer codes, behaves like the hardware).
The data objects carry the format of integer codes (`total_bits`, `is_signed`). With `total_bits=None` (default) all
modules compute in float.

```python
out = pipeline(codes, fs, total_bits=12)  # integer input data, signed
```

`ConversionResampler` with `is_int_output=True` sets the format itself, all following modules then compute on codes.
`frac_bits` is not needed: it stays an internal setting of the modules (e.g. of the filter coefficients).

| Module | Quantized computation (behaves like the Verilog design) |
|---|---|
| `Filtering` (FIR, biquad) | signed arithmetic |
| `DownSampling` subsampling, simple | signed arithmetic |
| `DownSampling` CIC | keeps the gain, signed output with `1 + num_stages * clog2(dsr)` additional bits |
| `DownSampling` polyphase | `log2(dsr)` stages with kernel `[1, 1]` or `[1, 2, 1]` (`poly_order`), signed output with `1 + poly_order * log2(dsr)` additional bits |
| `Thresholding` constant (also median_abs, mad, rms), moving average | signed arithmetic, non power of two windows round towards zero |
| `EventDetection.get_events_quant` | unsigned hysteresis wraps below `THR_OFF` |
| `WindowSequencer` sequence, sliding | windows always slide (the overlap is used) |
| `Rescaler` | integer multiply, shift and zero point |
| all others (no design) | float, rounded (half up) and saturated |
| `DataNormalization`, `EventPreprocessor` | output is float again |

Known limits of the designs, which the models reproduce (a warning is logged):

- Filters, mean and moving average compute signed: unsigned codes >= 2^(total_bits-1) are read as negative.
- The polyphase designs need a power of two as `dsr`.

Absolute values in the settings (e.g. `thr_val`) are given in codes if the input is quantized.

Every module remembers the input format of its last quantized run, `create_design` uses it. Without a run it is set
with `set_input_format(total_bits, is_signed)`. `CreateSequentialSettings` only takes `target` and `path2build`.
In eval mode the format is fixed, a run with another one raises an error. `ConversionResampler` defines the format
by its settings.

## Methods for Data Adaption / Augmentation
The following layers are used to generate data signals in order to fed-in in the pre-processing pipeline or other use-cases.

| Type                                         | Subpackage name | Function                                                                                     |
|:---------------------------------------------|:----------------|:---------------------------------------------------------------------------------------------|
| **Augmentation**                             | *downsampling*  | Augmentating the data based on subsampling downsampling                                      |
| [**Waveform Generator**](waveform/README.md) | *waveform*      | Generating a LUT-based waveform to run                                                       | 

## Building a Sequential
Further information for building a sequential and the necessary skeleton, please look into its [readme](sequential/README.md).