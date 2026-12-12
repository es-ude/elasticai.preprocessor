import random

import cocotb
import pytest
from cocotb.clock import Clock, Timer
from cocotb.triggers import RisingEdge
from cocotb.utils import get_sim_time

from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpConverter, FxpParams
from elasticai.preprocessor.testing import CocotbTestFixture, eai_testbench
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor.waveform import WaveformGenerator
from elasticai.preprocessor_plugins.waveform.utils import load_and_plugin, prepare_waveform


def reconstruct_signal(waveform: list[int], bitwidth: int, is_signed: bool, num_trials: int) -> list[int]:
    check = [waveform[-1]]
    for _ in range(num_trials):
        check.extend(reversed(waveform[:-1]))
        check.extend(waveform[1:])
        check.extend([-val for val in reversed(waveform[:-1])])
        check.extend([-val for val in waveform[1:]])
    offset = ((0) if is_signed else (+1)) * 2 ** (bitwidth - 1)
    check = [offset + val for val in check]
    return check


@cocotb.test()
@eai_testbench
async def wvf_lut_read_several_trials(
    dut,
    bitwidth: int,
    num_params: int,
    num_trials: int,
    waveform: list[int],
    check: list[int],
    is_signed: bool,
):
    period_clk = 5
    mode_trgg = False if "WAIT_CYC" in dir(dut) else True
    mode_accs = True if "LUT_DATA_EXT" in dir(dut) else False

    ramrange = 4 * num_params - 3

    if mode_trgg:
        dut.TRGG_CNT.value = 0
    else:
        dut.WAIT_CYC.value = 2 ** (dut.WAIT_WIDTH.value.to_unsigned() - 1) - 1
    if mode_accs:
        sum_val = 0
        for v in reversed(waveform):
            sum_val = sum_val << bitwidth - 1
            sum_val |= v & ((1 << bitwidth - 1) - 1)
        dut.LUT_DATA_EXT.value = sum_val
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN_FLAG.value = 0

    # Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    for idx in range(4):
        await RisingEdge(dut.CLK_SYS)
    for idx in range(4):
        await RisingEdge(dut.CLK_SYS)
        dut.RSTN.value = idx % 2
    await RisingEdge(dut.CLK_SYS)
    dut.RSTN.value = 1
    for idx in range(4):
        await RisingEdge(dut.CLK_SYS)

    # Make test (several shots, full cycle through RAM)
    dut.EN_FLAG.value = 1
    if mode_trgg:
        cocotb.start_soon(Clock(dut.TRGG_CNT, 40 * period_clk, unit="ns").start())
        await Timer(period_clk, unit="ns")

    ram_data_out = list()
    for num_ite in range(num_trials):
        cnt_ram = ramrange if num_ite == 0 or num_ite == num_trials else ramrange - 1
        for idx in range(cnt_ram):
            if mode_trgg:
                await RisingEdge(dut.TRGG_CNT)
            else:
                dt0 = get_sim_time("ns")
                await RisingEdge(dut.TRGG_NEW_SAMPLE)
                dt1 = get_sim_time("ns")
                ref = dut.WAIT_CYC.value.to_unsigned()
                assert (dt1 - dt0) / period_clk in [ref, ref + 1]

            dut.EN_FLAG.value = num_ite < num_trials
            if is_signed:
                ram_data_out.append(dut.LUT_OUT.value.to_signed())
            else:
                ram_data_out.append(dut.LUT_OUT.value.to_unsigned())
        assert dut.LUT_END.value == 1

    if not ram_data_out == check:
        print("REF: ", len(check), check)
        print("OUT: ", len(ram_data_out), ram_data_out)
    assert ram_data_out == check


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params, num_trials", [(6, 9, 3)])
@pytest.mark.parametrize("is_signed", [True, False])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_trials: int,
    is_signed: bool,
):
    waveform = [31, 28, 24, 20, 16, 12, 8, 4, 0]
    check = reconstruct_signal(
        waveform=waveform, bitwidth=bitwidth, is_signed=is_signed, num_trials=num_trials
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.set_top_module_name("LUT_WAVEFORM_OPT")
        cocotb_test_fixture.write({"waveform": waveform, "check": check})
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("waveform", "verilog/waveform_lut_opt.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "WAIT_WIDTH": bitwidth,
                "LUTWIDTH": num_params,
                "SIGNED_OUT": 1 if is_signed else 0,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params, num_trials", [(6, 9, 3)])
@pytest.mark.parametrize("is_signed", [True, False])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_trials: int,
    is_signed: bool,
):
    conv = FxpConverter(FxpParams(total_bits=bitwidth - 1, frac_bits=0, signed=False))
    waveform = prepare_waveform(
        waveform="SINE_FULL", bitwidth=bitwidth, num_params=num_params, do_opt=True
    )
    check = reconstruct_signal(
        waveform=waveform, bitwidth=bitwidth, is_signed=is_signed, num_trials=num_trials
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="waveform_lut_opt",
            id="0",
            params={
                "BITWIDTH": bitwidth,
                "WAIT_WIDTH": bitwidth,
                "LUTWIDTH": len(waveform),
                "LUT_DATA": conv.integer_to_decimal_string_array_verilog(waveform),
                "SIGNED_OUT": 1 if is_signed else 0,
            },
            path2save=build_dir,
            use_bram=False,
        )

        cocotb_test_fixture.write({"waveform": waveform, "check": check})
        cocotb_test_fixture.set_top_module_name("WAVEFORM_LUT_OPT_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params, num_trials", [(6, 5, 3)])
@pytest.mark.parametrize("is_signed", [True, False])
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_trials: int,
    is_signed: bool,
):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        data0 = WaveformGenerator(100.0).create_design(
            waveform="SINE_FULL",
            num_params=num_params,
            is_signed=is_signed,
            target="fpga",
            bitwidth=bitwidth,
            id="1",
            path2save=build_dir,
            use_bram=False,
            do_opt=True,
        )
        check = reconstruct_signal(
            waveform=data0, bitwidth=bitwidth, is_signed=is_signed, num_trials=num_trials
        )
        cocotb_test_fixture.write({"waveform": data0, "check": check})
        cocotb_test_fixture.set_top_module_name("WAVEFORM_LUT_OPT_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params, num_trials", [(6, 9, 3)])
@pytest.mark.parametrize("is_signed", [True, False])
def test_template_external_trigger(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_trials: int,
    is_signed: bool,
):
    waveform = [31, 28, 24, 20, 16, 12, 8, 4, 0]
    check = reconstruct_signal(
        waveform=waveform, bitwidth=bitwidth, is_signed=is_signed, num_trials=num_trials
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.set_top_module_name("LUT_WAVEFORM_OPT")
        cocotb_test_fixture.write({"waveform": waveform, "check": check})
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("waveform", "verilog/waveform_lut_opt.v")
        cocotb_test_fixture.run(
            params={"BITWIDTH": bitwidth, "LUTWIDTH": num_params, "SIGNED_OUT": 1 if is_signed else 0},
            defines={"TRGG_EXTERNAL": True},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, num_params, num_trials",
    [
        (8, 11, 3),
    ],
)
@pytest.mark.parametrize("is_signed", [True, False])
def test_template_external(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    num_trials: int,
    is_signed: bool,
):
    conv = FxpArithmetic(FxpParams(total_bits=bitwidth - 1, frac_bits=0, signed=False))
    waveform = [
        random.randint(a=conv.minimum_as_integer, b=conv.maximum_as_integer) for _ in range(num_params)
    ]
    waveform[-1] = 0
    waveform[-2] = 0  # zero inside the wave: negating it must give zero again
    check = reconstruct_signal(
        waveform=waveform, bitwidth=bitwidth, is_signed=is_signed, num_trials=num_trials
    )
    waveform.reverse()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.set_top_module_name("LUT_WAVEFORM_OPT")
        cocotb_test_fixture.write({"waveform": waveform, "check": check})
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("waveform", "verilog/waveform_lut_opt.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "WAIT_WIDTH": 4,
                "LUTWIDTH": num_params,
                "SIGNED_OUT": 1 if is_signed else 0,
            },
            defines={"ACCESS_EXTERNAL": True},
        )
