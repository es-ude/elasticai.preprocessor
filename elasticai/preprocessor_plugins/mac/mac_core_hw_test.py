from pathlib import Path

import numpy as np
import pytest
from elasticai.fpga_testing import InterfaceRunner
from elasticai.fpga_testing.on_device import HardwareTestFixture

from elasticai.preprocessor_plugins.mac.mac_core_test import get_latency, model_mac

PATH_PLUGINS = Path(__file__).parents[1]
BITWIDTH_BUS = 16
SLOT = 1  # slot 0 is the echo of the template
CYCLES_SKELETON = 2  # registers of the skeleton for the start and the result


def build_testdata(bitwidth: int, num_params: int, num_runs: int = 40) -> list[list[int]]:
    """Runs with bias, data and weights. The first two are at the limits, half of the others has small weights,
    otherwise most of the results are clamped"""
    limit = 2 ** (bitwidth - 1)
    data = np.random.default_rng(0).integers(-limit, limit, size=(num_runs, 1 + 2 * num_params))
    data[::2, 1 + num_params :] //= max(2, limit // 8)
    data[0], data[1] = -limit, limit - 1
    return data.tolist()


def mac_bench(
    device: InterfaceRunner,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    frac_bits: int,
    multiplier: str,
    data: list[list[int]],
) -> None:
    device.select_device_for_testing(SLOT)
    shift = BITWIDTH_BUS - bitwidth  # the values of this skeleton are at the MSB of the data bus
    results, reference = [], []
    for bias, *values in data:
        [result] = device.run_inference([value << shift for value in (bias, *values)], is_signed=True)
        results.append(result >> shift)
        data_in, weights = values[:num_params], values[num_params:]
        reference.append(model_mac(bias << frac_bits, weights, data_in, bitwidth, True, frac_bits))
    assert results == reference
    clock_cycles = device.get_dut_config(SLOT).clock_cycles
    assert clock_cycles == get_latency(num_params, num_mult) + CYCLES_SKELETON


@pytest.mark.hardware
@pytest.mark.parametrize(
    "bitwidth, num_params, num_mult, frac_bits, multiplier",
    [
        (8, 8, 1, 7, "mult_dsp_signed"),
        (8, 8, 1, 0, "mult_dsp_signed"),  # integers, most of the results are clamped
        (8, 7, 2, 7, "mult_dsp_signed"),  # last step with only one value
        (8, 16, 1, 5, "mult_lut_signed"),
        (10, 8, 1, 9, "mult_lut_signed"),
        (8, 8, 2, 7, "mult_dadda_s8"),
        (6, 8, 4, 5, "mult_dadda_s6"),
    ],
)
def test_mac_is_bit_exact(
    hardware_test_fixture: HardwareTestFixture,
    bitwidth: int,
    num_params: int,
    num_mult: int,
    frac_bits: int,
    multiplier: str,
) -> None:
    """MAC_CORE in the skeleton of elasticAI.hw_measurements, compared with the model of the simulation. It needs the
    clock cycles which are checked in the simulation of the module (mac_core_test.py)"""
    path2mult = PATH_PLUGINS / "multipliers" / "verilog"
    hardware_test_fixture.add_skeleton(
        "mac",
        {
            "BITWIDTH_IN": bitwidth,
            "NUM_PARAMS": num_params,
            "NUM_MULT": num_mult,
            "BITS_SCALE_BIAS": frac_bits,
            "BITS_SCALE_DOUT": frac_bits,
        },
    ).add_srcs(
        PATH_PLUGINS / "mac" / "verilog" / "mac_core.v",
        path2mult / f"{multiplier}.v",
        path2mult / "adder_half.v",
        path2mult / "adder_full.v",
    )
    hardware_test_fixture.build()
    hardware_test_fixture.write({"data": build_testdata(bitwidth, num_params)}).run(mac_bench)
