from random import randint

import cocotb
import numpy as np
import pytest

from elasticai.preprocessor.arithmetic import FxpParams
from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    apply_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor.windower import WindowerTargets, WindowSequencer, WindowSettings


def build_testdata(bitwidth: int, is_signed: bool, samples: int, repeats: int = 8) -> list[int]:
    params = FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed)

    data = [
        randint(a=params.minimum_as_integer, b=params.maximum_as_integer)
        for _ in range(repeats * samples)
    ]
    data.append(params.minimum_as_integer)
    data.append(params.maximum_as_integer)
    return data


def unpack_window(packed: int, bitwidth: int, samples: int) -> list[int]:
    """Values of a window, the oldest one (highest bits) first"""
    return [(packed >> (idx * bitwidth)) & ((1 << bitwidth) - 1) for idx in reversed(range(samples))]


@cocotb.test()
@eai_testbench
async def check_transfer_function(
    dut, bitwidth: int, samples: int, num_shift: int, data_in: list[int], check: list[int]
):
    dut.NEXT_RDY.value = 1
    await start_sample_module(dut)

    windows: list[list[int]] = []
    for idx, value in enumerate(data_in):
        result = await apply_sample(dut, value)
        if result is not None:
            assert result[0] == 2, f"latency of sample {idx} is {result[0]}"
            windows.append(unpack_window(result[1].to_unsigned(), bitwidth, samples))

    if not data_in == check:
        assert windows == check, f"{len(windows)} windows, {len(check)} expected, first: {windows[:1]}"

    dut.NEXT_RDY.value = 0
    for value in data_in[: 2 * num_shift]:
        assert await apply_sample(dut, value) is None, "new window although NEXT_RDY is low"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("samples", [32])
@pytest.mark.parametrize("num_shift", [4])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
    num_shift: int,
):
    data_in = build_testdata(bitwidth=bitwidth, is_signed=False, samples=samples, repeats=8)

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write({"data_in": data_in, "check": data_in})
        cocotb_test_fixture.set_top_module_name("WINDOWER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package(
            "windower",
            "verilog/shift_register.v",
        )
        cocotb_test_fixture.add_srcs_from_package(
            "windower",
            "verilog/windower.v",
        )

        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "SAMPLES": samples,
                "NUM_SHIFT": num_shift,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("samples", [32])
@pytest.mark.parametrize("num_shift", [4])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
    num_shift: int,
):
    sampling_rate = 100
    dut = WindowSequencer(
        WindowSettings(
            method_window=WindowerTargets.Sequence,
            sampling_rate=sampling_rate,
            window_sec=samples / sampling_rate,
            overlap_sec=(samples - num_shift) / sampling_rate,
        )
    )

    data_in = build_testdata(bitwidth=bitwidth, is_signed=False, samples=samples, repeats=8)

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.set_input_format(bitwidth, True)
        dut.create_design(
            target="fpga",
            id="",
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"data_in": data_in, "check": data_in})
        cocotb_test_fixture.set_top_module_name("WINDOWER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("samples", [32])
@pytest.mark.parametrize("num_shift", [4])
def test_sliding_build_equal(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
    num_shift: int,
):
    sampling_rate = 100
    dut = WindowSequencer(
        WindowSettings(
            method_window=WindowerTargets.Sliding,
            sampling_rate=sampling_rate,
            window_sec=samples / sampling_rate,
            overlap_sec=(samples - num_shift) / sampling_rate,
        )
    )
    data_in = build_testdata(bitwidth=bitwidth, is_signed=False, samples=samples, repeats=8)
    data_checked = dut.forward_float(np.asarray(data_in)).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.set_input_format(bitwidth, True)
        dut.create_design(
            target="fpga",
            id="",
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"data_in": data_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("WINDOWER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("samples", [32])
@pytest.mark.parametrize("num_shift", [32])
def test_sequence_build_equal(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
    num_shift: int,
):
    sampling_rate = 100
    dut = WindowSequencer(
        WindowSettings(
            method_window=WindowerTargets.Sequence,
            sampling_rate=sampling_rate,
            window_sec=samples / sampling_rate,
            overlap_sec=(samples - num_shift) / sampling_rate,
        )
    )
    data_in = build_testdata(bitwidth=bitwidth, is_signed=False, samples=samples, repeats=8)
    data_checked = dut.forward_float(np.asarray(data_in)).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.set_input_format(bitwidth, True)
        dut.create_design(
            target="fpga",
            id="",
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"data_in": data_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("WINDOWER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )
