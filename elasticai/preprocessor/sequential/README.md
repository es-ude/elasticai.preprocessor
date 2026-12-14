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
        CTRL[start, status, cycle counter]
        OUT[output buffer]
        subgraph SEQ[SEQUENTIAL_0]
        M0[MODULE_0<br/>CIC] -->|data_0 / valid_0| M1[MODULE_1<br/>Rescaler]
        M1 -->|data_1 / valid_1| M2[MODULE_2<br/>Windower]
        M2 -->|data_2 / valid_2| M3[MODULE_3<br/>Rescaler]
        end
    end
    HOST -->|ADR, RnW, DATA_IN, TRGG_START_CALC| SKEL
    SKEL -->|DATA_OUT, DATA_VALID| HOST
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

![One run of the skeleton](docu/wave_skeleton.svg)

1. Write the input sample (area 1, lowest byte first).
2. Raise `TRGG_START_CALC`. The rising edge gives one `DO_CALC` pulse to the chain.
3. Wait for `STATUS.done` (or `DATA_VALID`), then read the output values (area 2).

With a decimator or windower, most runs give no result: `done` stays low and `waiting` stays high until the
next start. Start the next sample after the latency of the chain and use `RESULTS` to see if a new result
arrived. The chain is in reset while `EN` is low, so `EN` has to stay high between the samples, otherwise the
states of the chain are lost.

### Identification

The hash (`HASH`) and the header (`HEAD`, also the port `DATA_HEAD`) can be read from outside. The header
has 26 bit: type (4 bit, 8), number of inputs (6 bit), number of outputs (6 bit, at most 63), input and
output bitwidth (5 bit each).

### Address map

`ADR` has 14 bit, the upper two bits select the area. The data bus has 8 bit.

| Address | Access | Name | Content |
|---|---|---|---|
| `0x0000` | R | STATUS | bit 0 waiting, bit 1 result valid |
| `0x0001`, `0x0002` | R | CYCLES | clock cycles from the start to the last result |
| `0x0003`, `0x0004` | R | SIZE_IN | number of input values (1) |
| `0x0005`, `0x0006` | R | SIZE_OUT | number of output values |
| `0x0007` - `0x000E` | R | HASH | hash of the Verilog files of the chain, highest byte first |
| `0x000F`, `0x0010` | R | BYTES_IN, BYTES_OUT | bytes of one value |
| `0x0011` | R | RESULTS | number of results since reset, modulo 256 |
| `0x0012` - `0x0015` | R | HEAD | `DATA_HEAD`, highest byte first |
| `0x1000 + k` | W | input | byte *k* of the input sample |
| `0x2000 + i*BYTES_OUT + k` | R | output | byte *k* of output value *i*, value 0 is the MSB of the vector |

The waveforms are drawn from the code of the modules, they are not recorded from a simulation.
