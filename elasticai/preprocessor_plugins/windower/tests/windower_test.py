from random import randint

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge, Timer

from elasticai.preprocessor.arithmetic import FxpParams
from elasticai.preprocessor.testing import CocotbTestFixture, eai_testbench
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


@cocotb.test()
@eai_testbench
async def check_transfer_function(
    dut, bitwidth: int, samples: int, num_shift: int, data_in: list[int], check: list[int]
):
    period_clk = 5

    # Initialize signals
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.DO_SHIFT.value = 0
    dut.DATA_IN.value = 0

    # Start clock and making reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())

    for _ in range(8):
        await RisingEdge(dut.CLK_SYS)

    for idx in range(4):
        await RisingEdge(dut.CLK_SYS)
        dut.RSTN.value = idx % 2
        await RisingEdge(dut.CLK_SYS)

    dut.RSTN.value = 1

    for _ in range(2):
        await RisingEdge(dut.CLK_SYS)

    await FallingEdge(dut.CLK_SYS)

    # Set Trigger
    dut.EN.value = 1
    await Timer(1, unit="ps")
    assert dut.DVALID.value == 0

    data_buf_out: list[list[int]] = []

    async def collect_if_valid() -> None:
        await Timer(1, unit="ps")
        if dut.DVALID.value == 1:
            # DATA_BUF is one packed Verilog bit vector.
            packed_window = dut.DATA_BUF.value.to_unsigned()

            # Unpack DATA_BUF into 'samples' values of 'bitwidth' bits each.
            window = [
                (packed_window >> (sample_idx * bitwidth)) & ((1 << bitwidth) - 1)
                for sample_idx in range(samples)
            ]

            # Convert from DUT order (newest first) to reference order (oldest first).
            data_buf_out.append(list(reversed(window)))

    for value in data_in:
        await RisingEdge(dut.CLK_SYS)
        await collect_if_valid()

        dut.DATA_IN.value = value
        dut.DO_SHIFT.value = 1

        await RisingEdge(dut.CLK_SYS)
        await collect_if_valid()

        dut.DO_SHIFT.value = 0

        for _ in range(2):
            await RisingEdge(dut.CLK_SYS)
            await collect_if_valid()

    for _ in range(num_shift + 2):
        await RisingEdge(dut.CLK_SYS)
        await collect_if_valid()

    print("out first window:", data_buf_out[0])
    print("check first window:", check[0])
    print("out second window:", data_buf_out[1])
    print("check second window:", check[1])

    if not data_in == check:
        assert data_buf_out == check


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

        dut.create_design(
            target="fpga",
            total_bitwidth=bitwidth,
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

        dut.create_design(
            target="fpga",
            total_bitwidth=bitwidth,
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

        dut.create_design(
            target="fpga",
            total_bitwidth=bitwidth,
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
