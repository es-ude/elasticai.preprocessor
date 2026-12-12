from typing import Any

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge

from elasticai.preprocessor.arithmetic import FxpConverter, FxpParams
from elasticai.preprocessor.testing import CocotbTestFixture, eai_testbench
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.adc.tests.rescaler_codesign_utils import (
    build_codesign_data,
    calibrated_rescaler,
)
from elasticai.preprocessor_plugins.adc.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def emulator(
    dut,
    data_tb: list[int],
    expected: list[int],
    **_: Any,
):
    period_clk = 5

    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN.value = 0
    dut.IN_VALID.value = 0
    dut.DATA_IN.value = 0

    # Step #1: Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    for idx in range(4):
        await ClockCycles(dut.CLK_SYS, 4)
        dut.RSTN.value = idx % 2
    await ClockCycles(dut.CLK_SYS, 4)

    # Step #2: Make inference with disabled module
    dut.EN.value = 0
    dut.IN_VALID.value = 1
    await ClockCycles(dut.CLK_SYS, 1)
    assert dut.DATA_IN.value == 0
    dut.IN_VALID.value = 0
    await ClockCycles(dut.CLK_SYS, 8)

    # Step #3: Make inference with enabled module
    dut.EN.value = 1
    data_out = list()
    for data in data_tb:
        await ClockCycles(dut.CLK_SYS, 8)
        dut.DATA_IN.value = data
        dut.IN_VALID.value = 1
        await ClockCycles(dut.CLK_SYS, 1)
        dut.IN_VALID.value = 0
        await RisingEdge(dut.DATA_RDY)
        await ClockCycles(dut.CLK_SYS, 1)
        data_out.append(dut.DATA_OUT.value.to_unsigned())

    await ClockCycles(dut.CLK_SYS, 20)

    if len(expected) > 0:
        passed = data_out == expected
        if not passed:
            wrong = [idx for idx, (val, ref) in enumerate(zip(data_out, expected)) if val != ref]
            print(f"Wrong words: {wrong[:10]} of {len(expected)}")
            for idx in wrong[:5]:
                print(f"  in={data_tb[idx]:#x}, out={data_out[idx]:#x}, expected={expected[idx]:#x}")
        assert passed


def build_data(
    bitwidth: int, is_signed: bool, num_samples: int, num_repeats: int
) -> tuple[list[int], list[int]]:
    data_tb = list()
    data_ch = list()
    arith = FxpConverter(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    for ite in range(num_repeats):
        num = np.random.randint(
            low=arith._config.minimum_as_integer,
            high=arith._config.maximum_as_integer,
            size=(num_samples,),
        ).tolist()
        data_ch.append(num)

        val = ""
        for val0 in num:
            val += arith.integer_to_binary_string_verilog(val0).split("b")[-1]
        data_tb.append(int(val, 2))
    return data_ch, data_tb


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth_in, bitwidth_out, is_signed, num_samples, num_repeat", [(8, 8, True, 4, 2)]
)
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth_in: int,
    bitwidth_out: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
) -> None:

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        data_ck, data_tb = build_data(
            bitwidth=bitwidth_in, is_signed=is_signed, num_samples=num_samples, num_repeats=num_repeat
        )
        cocotb_test_fixture.write({"data_tb": data_tb, "expected": []})
        cocotb_test_fixture.set_top_module_name("RESCALER_POW2")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("adc", "verilog/rescaler_pow2.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH_IN": bitwidth_in,
                "IS_SIGNED_IN": is_signed,
                "BITWIDTH_OUT": bitwidth_out,
                "IS_SIGNED_OUT": is_signed,
                "NUM_SAMPLES": num_samples,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth_in, bitwidth_out, is_signed, num_samples, num_repeat", [(8, 8, True, 12, 2)]
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth_in: int,
    bitwidth_out: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
) -> None:

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        data_ck, data_tb = build_data(
            bitwidth=bitwidth_in, is_signed=is_signed, num_samples=num_samples, num_repeats=num_repeat
        )

        load_and_plugin(
            type="rescaler_pow2",
            id="0",
            params={
                "BITWIDTH_IN": bitwidth_in,
                "BITWIDTH_OUT": bitwidth_out,
                "NUM_SAMPLES": num_samples,
                "IS_SIGNED_IN": int(is_signed),
                "IS_SIGNED_OUT": int(is_signed),
                "SHIFT": 0,
                "ZERO_POINT": 0,
                "SYMMETRIC_RANGE": 0,
            },
            packages=["adc"],
            path2save=build_dir,
        )
        assert (build_dir / "rescaler_pow2_0.v").exists()

        cocotb_test_fixture.write({"data_tb": data_tb, "expected": []})
        cocotb_test_fixture.set_top_module_name("RESCALER_POW2_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "method, bitwidth_in, is_signed_in, bitwidth_out, is_signed_out, num_samples",
    [
        pytest.param("fxp", 16, True, 8, True, 4, id="fxp_int8_from_int16"),
        pytest.param("int_sym", 16, True, 8, False, 4, id="sym_uint8_from_int16"),
        pytest.param("int_sym", 12, True, 8, True, 1, id="sym_int8_symmetric_range"),
        pytest.param("int_asym", 8, False, 12, True, 3, id="asym_int12_from_uint8_left_shift"),
        pytest.param("int_asym", 12, False, 8, False, 2, id="asym_uint8_from_uint12"),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    method: str,
    bitwidth_in: int,
    is_signed_in: bool,
    bitwidth_out: int,
    is_signed_out: bool,
    num_samples: int,
) -> None:
    dut = calibrated_rescaler(
        method=method,
        bitwidth_in=bitwidth_in,
        is_signed_in=is_signed_in,
        bitwidth_out=bitwidth_out,
        is_signed_out=is_signed_out,
        scale_pow2=True,
    )
    data_tb, expected = build_codesign_data(
        dut=dut, bitwidth_in=bitwidth_in, is_signed_in=is_signed_in, num_words=24, num_samples=num_samples
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.create_design(
            id="0",
            target="fpga",
            path2save=build_dir,
            total_bitwidth=bitwidth_in,
            frac_bitwidth=0,
            is_signed=is_signed_in,
        )
        assert (build_dir / "rescaler_pow2_0.v").exists()

        cocotb_test_fixture.write({"data_tb": data_tb, "expected": expected})
        cocotb_test_fixture.set_top_module_name("RESCALER_POW2_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={"NUM_SAMPLES": num_samples},
            defines={},
        )
