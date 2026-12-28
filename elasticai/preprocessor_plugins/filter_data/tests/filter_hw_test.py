from pathlib import Path

import numpy as np
import pytest
from elasticai.fpga_testing import InterfaceRunner
from elasticai.fpga_testing.on_device import HardwareTestFixture
from matplotlib import pyplot as plt

from elasticai.preprocessor.filter import Filtering, FilterSettings, FilterTargets
from elasticai.preprocessor.filter.filtering import FilterBTypes, FilterFTypes
from elasticai.preprocessor.sequential import CreateSequentialSettings, PreprocessingSequential
from elasticai.preprocessor_plugins.filter_data.tests import (
    filter_biquad_df1_test,
    filter_fir_delay_test,
    filter_fir_full_test,
    filter_fir_half_test,
    filter_fir_low_test,
)
from elasticai.preprocessor_plugins.skeleton.device_cases import (
    FilterCase,
    SettingsFilter,
    plot_time_signals,
)

BITWIDTH = 10
SLOT = 1  # slot 0 is the echo of the template
CYCLES_SKELETON = 2  # registers of the skeleton for the start and the result
FIR, IIR = FilterTargets.FIR, FilterTargets.IIR
# Sampling rate, method, type, order and frequencies. Only their ratio to the sampling rate defines the design, so both rates
# have different ones. The moving average (fir_low) and the delay do not depend on the rate
all_filters = pytest.mark.parametrize(
    "settings",
    [
        pytest.param((2050.0, IIR, FilterBTypes.Lowpass, 2, [200.0]), id="iir_biquad_low_2k"),
        pytest.param((2050.0, IIR, FilterBTypes.Bandpass, 1, [100.0, 400.0]), id="iir_biquad_band_2k"),
        pytest.param((2050.0, FIR, FilterBTypes.Lowpass, 20, [200.0]), id="fir_full_2k"),
        pytest.param((2050.0, FIR, FilterBTypes.Lowpass, 21, [200.0]), id="fir_half_2k"),
        pytest.param((2050.0, FIR, FilterBTypes.Lowpass, 1, [1025.0]), id="fir_low_2k"),
        pytest.param((2050.0, FIR, FilterBTypes.Allpass, 1, [200.0]), id="fir_delay_2k"),
        pytest.param((20500.0, IIR, FilterBTypes.Lowpass, 2, [3000.0]), id="iir_biquad_low_20k"),
        pytest.param(
            (20500.0, IIR, FilterBTypes.Bandpass, 1, [2000.0, 6000.0]), id="iir_biquad_band_20k"
        ),
        pytest.param((20500.0, FIR, FilterBTypes.Lowpass, 20, [3000.0]), id="fir_full_20k"),
        pytest.param((20500.0, FIR, FilterBTypes.Lowpass, 21, [3000.0]), id="fir_half_20k"),
    ],
)


def build_filter(fixture: HardwareTestFixture, settings: tuple) -> Filtering:
    """Building the bitstream with the filter"""
    fs, method, b_type, n_order, f_filt = settings
    design = Filtering(FilterSettings(method, fs, n_order, f_filt, FilterFTypes.Butter, b_type))
    pipeline = PreprocessingSequential(design)
    pipeline(build_testdata(), fs, total_bits=BITWIDTH)
    pipeline.eval()

    path2build = fixture.artifact_dir / "generated"
    pipeline.create_design(CreateSequentialSettings("fpga", path2build, add_skeleton=True))
    fixture.add_skeleton(path2build).build()
    return design


def get_latency(settings: tuple) -> int:
    """Clock cycles of the filter module (one multiplier), which are checked in the simulation of the module"""
    _, method, b_type, n_order, _ = settings
    if method == IIR:
        return filter_biquad_df1_test.get_latency(num_mult=1)
    if n_order == 1:
        return (
            filter_fir_low_test.LATENCY
            if b_type == FilterBTypes.Lowpass
            else filter_fir_delay_test.LATENCY
        )
    if n_order % 2:
        return filter_fir_half_test.get_latency(length=n_order // 2 + 1, num_mult=1)
    return filter_fir_full_test.get_latency(length=n_order, num_mult=1)


def build_testdata(num_samples: int = 128) -> np.ndarray:
    """Step over the full scale, then a sine with noise"""
    limit = 2 ** (BITWIDTH - 1)
    noise = np.random.default_rng(0).uniform(-0.3, 0.3, num_samples)
    data = np.round(limit * (0.6 * np.sin(2 * np.pi * 0.03 * np.arange(num_samples)) + noise))
    data[:20], data[20:40] = limit - 1, -limit
    return data.astype(np.int64)


def save_time_signals(
    path: Path, fs: float, samples: np.ndarray, results: list[int], reference: list[int]
) -> None:
    """Saving input, output and reference as figure and as table"""
    plot_time_signals({"Step and sine with noise": [samples, results, reference]}, fs, path, "time_plot")
    plt.close("all")
    columns = np.transpose([1e3 * np.arange(len(samples)) / fs, samples, results, reference])
    np.savetxt(path / "time.csv", columns, "%g", ",", header="time_ms,input,hardware,python")


def bit_exact_bench(device: InterfaceRunner, settings: tuple, design: Filtering, path: Path) -> None:
    device.select_device_for_testing(SLOT)
    samples, results = build_testdata(), []
    for sample in samples:
        results += device.run_inference([sample], bitwidth=BITWIDTH, is_signed=True)
    reference = design.forward_quant(samples, BITWIDTH, is_signed=True).astype(int).tolist()
    save_time_signals(path, settings[0], samples, results, reference)
    assert results == reference
    assert device.get_dut_config(SLOT).clock_cycles == get_latency(settings) + CYCLES_SKELETON


def frequency_response_bench(
    device: InterfaceRunner, settings: tuple, design: Filtering, path: Path
) -> None:
    sweep = SettingsFilter(
        freq_start=0.02, freq_stop=1 / 2.05, num_freq=30, num_periods=4, amplitude=0.5, timeout=1.0
    )
    case = FilterCase(device, SLOT, design, sweep)
    device.select_device_for_testing(SLOT)
    result = case.measure()
    case.plot(result, path, block_plot=False)
    plt.close("all")
    responses = [result["response"], result["response_ref"]]
    columns = [
        result["freq"] * settings[0],
        *(np.abs(response) for response in responses),
        *(np.angle(response, deg=True) for response in responses),
    ]
    header = "frequency_hz,gain_hardware,gain_design,phase_hardware_deg,phase_design_deg"
    np.savetxt(path / "bode.csv", np.transpose(columns), "%.5g", ",", header=header)
    assert case.check(result)  # each sample of the sweep is bit-exact as well
    # Complex values (gain and phase), the error is caused by the quantized coefficients
    np.testing.assert_allclose(result["response"], result["response_ref"], atol=0.03)


@pytest.mark.hardware
@all_filters
def test_filter_is_bit_exact(hardware_test_fixture: HardwareTestFixture, settings: tuple) -> None:
    """Each output value is equal to Filtering.forward_quant() and has the clock cycles which are checked in the simulation of
    the module. The signals over the time are saved in build_hw"""
    design = build_filter(hardware_test_fixture, settings)
    path = hardware_test_fixture.result_dir
    hardware_test_fixture.write({"design": design, "path": path}).run(bit_exact_bench)


@pytest.mark.hardware
@all_filters
def test_filter_frequency_response(hardware_test_fixture: HardwareTestFixture, settings: tuple) -> None:
    """Gain and phase of a frequency sweep (up to 1 kHz or 10 kHz) are the ones of the designed filter. Bode diagram,
    values and signals over the time are saved in build_hw"""
    design = build_filter(hardware_test_fixture, settings)
    path = hardware_test_fixture.result_dir
    hardware_test_fixture.write({"design": design, "path": path}).run(frequency_response_bench)
