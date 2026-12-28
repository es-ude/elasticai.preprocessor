# Pre-processing sequential (Verilog)

`PreprocessingSequential.create_design` builds the Verilog design of each module and chains them in the
module `SEQUENTIAL_0`. With `add_skeleton=True` it adds `SKELETON_PREPROCESSOR`, which lets a host operate
the chain. A top module (SPI, pins, constraints) is not generated.

```python
pipeline = PreprocessingSequential(cic, rescaler_in, windower, rescaler_out)
pipeline(data, sampling_rate, total_bits=8, is_signed=True)  # one quantized run sets the formats
pipeline.eval()
pipeline.create_design(
    CreateSequentialSettings(target=BuildPlatformTargets.FPGA, path2build=path, add_skeleton=True)
)
```

`create_design` first builds every module into a temporary folder and raises `NotImplementedError` with all
modules which fail, before anything is written. The same check is available on its own:

```python
pipeline.check_hardware(BuildPlatformTargets.FPGA)  # [] or one entry for each failing module
```

Generated files:

```text
path/
├── sequential_0.v            SEQUENTIAL_0, the chain
├── skeleton_preprocessor.v   SKELETON_PREPROCESSOR (only with add_skeleton)
└── src/                      one file per module (<name>_<index>.v) and their helper modules
```

The Verilog code of the frame and the skeleton belongs to the plugins
[sequential](../../preprocessor_plugins/sequential/README.md) and `preprocessor_plugins/skeleton`.

## Structure

The examples of this page use a chain of a CIC decimator (rate 4), a rescaler, a sliding windower
(4 samples, step 2) and a second rescaler.

```mermaid
flowchart LR
    HOST[Host<br/>top module, not generated]
    subgraph SKEL[SKELETON_PREPROCESSOR]
        IN[input register]
        CTRL[start, BUSY]
        OUT[output buffer]
        subgraph SEQ[SEQUENTIAL_0]
        M0[MODULE_0<br/>CIC] -->|data_0 / valid_0| M1[MODULE_1<br/>Rescaler]
        M1 -->|data_1 / valid_1| M2[MODULE_2<br/>Windower]
        M2 -->|data_2 / valid_2| M3[MODULE_3<br/>Rescaler]
        end
    end
    HOST -->|ADR, RnW, DATA_IN, TRGG_START_CALC| SKEL
    SKEL -->|DATA_OUT, BUSY, DOWNSTREAM_READY| HOST
    IN -->|DATA_IN| M0
    CTRL -->|DO_CALC| M0
    M3 -->|DATA_OUT, DATA_VALID| OUT
```

## Sample interface between the modules

| Signal | Direction | Meaning |
|---|---|---|
| `CLK_SYS`, `RSTN`, `EN` | in | clock, synchronous reset (low active), enable; shared by all modules |
| `DO_CALC` | in | a rising edge takes `DATA_IN` |
| `DATA_IN` | in | input sample |
| `DATA_VALID` | out | one cycle high when `DATA_OUT` is new |
| `DATA_OUT` | out | result, sample or window vector |

The chain connects `DATA_VALID` and `DATA_OUT` of module *i-1* to `DO_CALC` and `DATA_IN` of module *i*.
There is no back pressure: the next `DO_CALC` of the chain may only follow when the slowest module is ready.

![One sample through the chain](docu/wave_sample.svg)

* The rescaler is combinational, its `DATA_VALID` is high in the same cycle as its `DO_CALC`.
* CIC and windower need two clock cycles here. Filters with a MAC core need several cycles, depending on
  the number of taps and multipliers.

Decimators and windowers do not answer every sample:

![Rates of the chain](docu/wave_rates.svg)

### Special cases of the wiring

| Module | Wiring |
|---|---|
| CIC, polyphase | one additional input bit, sign extension (signed) or zero extension (unsigned) |
| Windower | `NEXT_RDY` is tied high, the output is a vector with the oldest sample at the MSB |
| Module after a windower | needs the parameter `NUM_SAMPLES` (rescaler), otherwise the build fails |
| Constant threshold | has no clock, its value is valid together with the input |
| Replayer | data source, only as first module, the input sample is ignored |

## Skeleton

1. Write the input sample.
2. Send the start command, `TRGG_START_CALC` gives one `DO_CALC` pulse to the chain.
3. Wait until the status is not *busy* anymore. If it is *done*, read the output values.

With a decimator or windower, most runs give no result, so *done* stays low. The chain is in reset while `EN` is low, so
the skeleton has to stay selected between the samples, otherwise the states of the chain are lost. The stop command
resets the chain as well.

The modules have no ready signal and decimators do not answer every sample. So `BUSY` ends with the result or after
`LOCK_CYCLES` clock cycles (`localparam`, 256, for a single filter 65535). It has to be at least the latency of the chain and shorter than the
time between two samples. A start is ignored while `BUSY` is high.

### Interface

The skeleton has the interface of the test environment (`test_dut.v`) of
[elasticAI.hw_measurements](https://github.com/es-ude/elastic-ai.hw-measurements), like all skeletons. The test environment
delivers status, clock cycles, number of results, header (type 8, sizes and bitwidths) and ID. The ID is the hash of the
Verilog files of the chain. The bitwidths of data bus and address (`BITWIDTH_SYS`, `BITWIDTH_ADR`) follow the design.

| Access | Address | Content |
|---|---|---|
| Write | `k` | word *k* of the input sample |
| Read | `i*WORDS_OUT + k` | word *k* of output value *i*, value 0 is the MSB of the vector |

A value which is wider than the data bus takes several addresses, the lowest word first. Output values are sign extended.

```python
device.select_device_for_testing(slot)
device.write_data([sample], bitwidth=12, is_signed=True)
device.start()
if device.wait_until_ready().is_done:
    values = device.read_data(num_values, bitwidth=12, is_signed=True)
```

A pipeline with only a filter gets the type 5 (filter) instead of 8 in the header. A filter has a result for every sample,
so `BUSY` ends with the result.

### Test on the device

`preprocessor_plugins/skeleton/device_cases.py` contains the test cases for `run_embedded_test` of elasticAI.hw_measurements:
`PreprocessorCase` compares the chain with the quantized pipeline, `FilterCase` measures the Bode diagram of a filter and
compares each value with `Filtering.forward_quant`. The package is not on PyPI: `uv add "elasticai-hw-measurements @ git+https://github.com/es-ude/elastic-ai.hw-measurements.git"`.

```python
from functools import partial

from elasticai.fpga_testing import run_embedded_test
from elasticai.fpga_testing.definitions import ConfigurationID
from elasticai.preprocessor_plugins.skeleton.device_cases import FilterCase, PreprocessorCase

reference = pipeline(samples, fs, total_bits=12).data
run_embedded_test(
    device=DeviceEnv6Mini,  # host file of copy_design_files()
    cases={
        ConfigurationID.Preprocessor: partial(PreprocessorCase, samples=samples, reference=reference),
        ConfigurationID.Filters: partial(FilterCase, design=my_filter),
    },
)
```

The tests `*_hw_test.py` build a bitstream, write it into the elasticAI.env6-mini and compare the results with Python: MAC,
filters and waveform modules. They are skipped without a connected board:

```bash
uv run --group hardware pytest -m hardware
```

The waveforms are drawn from the code of the modules, they are not recorded from a simulation.
