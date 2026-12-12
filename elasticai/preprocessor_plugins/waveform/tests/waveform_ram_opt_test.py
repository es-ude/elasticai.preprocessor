import random

import cocotb
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, RisingEdge
from cocotb.utils import get_sim_time

import elasticai.preprocessor_plugins.bram as bram
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.testing import CocotbTestFixture, eai_testbench
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor.waveform import WaveformGenerator
from elasticai.preprocessor_plugins.bram.utils import translate_path_to_int, write_mem_file
from elasticai.preprocessor_plugins.waveform.tests.waveform_lut_opt_test import reconstruct_signal
from elasticai.preprocessor_plugins.waveform.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def wvf_ram_write_one_value_read_one_trial(
    dut, bitwidth: int, num_params: int, is_signed: bool, check: list[int]
):
    period_clk = 5
    ramrange = num_params
    ram_data_out = [0 for _ in check]
    mode_trgg = False if "WAIT_CYC" in dir(dut) else True

    if mode_trgg:
        dut.TRGG_CNT.value = 0
    else:
        dut.WAIT_CYC.value = bitwidth - 1
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 0
    dut.EN_FLAG.value = 0
    dut.RAM_WE.value = 0
    dut.RAM_ADR.value = 0
    dut.RAM_IN.value = 0

    # Start clock and make reset
    cocotb.start_soon(Clock(dut.CLK_SYS, period_clk, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    for idx in range(4):
        await RisingEdge(dut.CLK_SYS)
        dut.RSTN.value = idx % 2
    await ClockCycles(dut.CLK_SYS, 4)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 4)

    # Test #1: Read single frame
    dut.EN_FLAG.value = 1
    if mode_trgg:
        await ClockCycles(dut.CLK_SYS, 1)
        cocotb.start_soon(Clock(dut.TRGG_CNT, 20 * period_clk, unit="ns").start())

    for idx, _ in enumerate(check):
        if mode_trgg:
            await RisingEdge(dut.TRGG_CNT)
        else:
            dt0 = get_sim_time("ns")
            await FallingEdge(dut.TRGG_NEW_SAMPLE)
            dt1 = get_sim_time("ns")
            ref = dut.WAIT_CYC.value.to_unsigned()
            assert (dt1 - dt0) / period_clk in [ref - 2, ref, ref + 1, ref + 3]

        dut.EN_FLAG.value = 0
        if is_signed:
            ram_data_out[idx] = dut.RAM_OUT.value.to_signed()
        else:
            ram_data_out[idx] = dut.RAM_OUT.value.to_unsigned()

    assert dut.RAM_END.value == 1
    if not ram_data_out == check:
        print("REF", check)
        print("OUT", ram_data_out)
    assert ram_data_out == check

    # Test #2 --- Change data
    change_idx = [random.randint(0, ramrange - 1) for _ in range(4)]
    change_val = [random.randint(0, ramrange - 1) for _ in change_idx]

    ram_data_chck0 = [val for val in reversed(dut.BRAM.bram_block.value)]
    for idx, val in zip(change_idx, change_val):
        ram_data_chck0[idx] = val

        dut.RAM_ADR.value = idx
        dut.RAM_IN.value = val

        await RisingEdge(dut.CLK_SYS)
        dut.RAM_WE.value = 1
        await RisingEdge(dut.CLK_SYS)
        dut.RAM_WE.value = 0
        await RisingEdge(dut.CLK_SYS)

        dut.RAM_ADR.value = 0
        dut.RAM_IN.value = 0

    ram_data_chck1 = [val for val in reversed(dut.BRAM.bram_block.value)]
    assert ram_data_chck0 != ram_data_chck1


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params", [(6, 9)])
@pytest.mark.parametrize("is_signed", [False])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    is_signed: bool,
):
    # zero inside the wave: the negative half has to stay at mid scale
    waveform = [31, 28, 24, 20, 16, 12, 8, 0, 0]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        path2file = tmpdir / "data" / "data.mem"

        check = reconstruct_signal(
            waveform=waveform, bitwidth=bitwidth, is_signed=is_signed, num_trials=1
        )
        waveform.reverse()
        write_mem_file(path=path2file, data=waveform, bitwidth=bitwidth - 1)

        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("RAM_WAVEFORM_OPT")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("waveform", "verilog/waveform_ram_opt.v")
        cocotb_test_fixture.add_srcs_from_package(bram, "verilog/bram_single_port.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "WAIT_WIDTH": bitwidth,
                "RAMWIDTH": len(waveform),
                "PATH2MEM": translate_path_to_int(path2file),
                "SIGNED_OUT": 1 if is_signed else 0,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params", [(6, 11)])
@pytest.mark.parametrize("is_signed", [True])
def test_template_trigger(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    is_signed: bool,
):
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth - 1, frac_bits=0, signed=False))
    waveform = [
        random.randint(a=arith.minimum_as_integer, b=arith.maximum_as_integer) for _ in range(num_params)
    ]
    waveform[-1] = 0
    waveform[-2] = 0  # zero inside the wave: negating it must give zero again
    check = reconstruct_signal(waveform=waveform, bitwidth=bitwidth, is_signed=is_signed, num_trials=1)
    waveform.reverse()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        path2file = tmpdir / "data" / "data.mem"
        write_mem_file(path=path2file, data=waveform, bitwidth=bitwidth)

        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("RAM_WAVEFORM_OPT")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("waveform", "verilog/waveform_ram_opt.v")
        cocotb_test_fixture.add_srcs_from_package(bram, "verilog/bram_single_port.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "RAMWIDTH": num_params,
                "PATH2MEM": translate_path_to_int(path2file),
                "SIGNED_OUT": 1 if is_signed else 0,
            },
            defines={"TRGG_EXTERNAL": True},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params", [(6, 12)])
@pytest.mark.parametrize("is_signed", [False])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    is_signed: bool,
):
    waveform = [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 31]
    waveform.reverse()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        path2file = tmpdir / "data" / "data.mem"

        check = reconstruct_signal(
            waveform=waveform, bitwidth=bitwidth, is_signed=is_signed, num_trials=1
        )
        waveform.reverse()
        write_mem_file(path=path2file, data=waveform, bitwidth=bitwidth - 1)

        load_and_plugin(
            type="waveform_ram_opt",
            id="0",
            params={
                "BITWIDTH": bitwidth,
                "WAIT_WIDTH": bitwidth,
                "RAMWIDTH": len(waveform),
                "PATH2MEM": translate_path_to_int(path2file),
                "SIGNED_OUT": 1 if is_signed else 0,
            },
            path2save=build_dir,
            use_bram=True,
        )

        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("WAVEFORM_RAM_OPT_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params", [(6, 5)])
@pytest.mark.parametrize("is_signed", [True, False])
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, num_params: int, is_signed: bool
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
            use_bram=True,
            do_opt=True,
        )
        data0.reverse()
        check = reconstruct_signal(waveform=data0, bitwidth=bitwidth, is_signed=is_signed, num_trials=1)
        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("WAVEFORM_RAM_OPT_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})
