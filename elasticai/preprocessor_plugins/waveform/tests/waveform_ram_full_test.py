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
from elasticai.preprocessor_plugins.waveform.tests.waveform_lut_full_test import reconstruct_signal
from elasticai.preprocessor_plugins.waveform.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def wvf_ram_write_one_value_read_one_trial(
    dut, bitwidth: int, num_params: int, is_signed: bool, check: list[int]
):
    period_clk = 5
    period_trg = 20 * period_clk

    ramrange = num_params
    ram_data_out = []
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
    await ClockCycles(dut.CLK_SYS, 4, RisingEdge)
    for idx in range(4):
        await ClockCycles(dut.CLK_SYS, 2, RisingEdge)
        dut.RSTN.value = idx % 2
    await RisingEdge(dut.CLK_SYS)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 4, RisingEdge)

    # Test #1: Read single frame
    dut.EN_FLAG.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    dut.EN_FLAG.value = 0

    if mode_trgg:
        await ClockCycles(dut.CLK_SYS, 10)
        cocotb.start_soon(Clock(dut.TRGG_CNT, period_trg, unit="ns").start())
        if is_signed:
            ram_data_out.append(dut.RAM_OUT.value.to_signed())
        else:
            ram_data_out.append(dut.RAM_OUT.value.to_unsigned())
        offset = 1
    else:
        offset = 0

    for idx in range(num_params - offset):
        dt0 = get_sim_time("ns")
        await FallingEdge(dut.TRGG_NEW_SAMPLE)
        dt1 = get_sim_time("ns")

        if not mode_trgg:
            ref = dut.WAIT_CYC.value.to_unsigned()
        else:
            ref = int(period_trg / period_clk)
        if idx > 0:
            assert (dt1 - dt0) / period_clk in [ref - 1, ref, ref + 1]

        if is_signed:
            ram_data_out.append(dut.RAM_OUT.value.to_signed())
        else:
            ram_data_out.append(dut.RAM_OUT.value.to_unsigned())

    assert dut.RAM_END.value == 1
    passed = ram_data_out == check
    if not passed:
        print("OUT", len(ram_data_out), ram_data_out)
        print("REF", len(check), check)
    assert passed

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
@pytest.mark.parametrize("bitwidth, num_params", [(6, 23)])
@pytest.mark.parametrize("is_signed", [False])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    is_signed: bool,
):
    waveform = [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 31, 29, 26, 23, 20, 17, 14, 11, 8, 5, 2, 0]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        path2file = tmpdir / "data" / "data.mem"
        write_mem_file(path=path2file, data=waveform, bitwidth=bitwidth)

        check = [waveform[0]]
        for _ in range(1):
            check.extend(waveform[1:])

        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("RAM_WAVEFORM_FULL")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("waveform", "verilog/waveform_ram_full.v")
        cocotb_test_fixture.add_srcs_from_package(bram, "verilog/bram_single_port.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "WAIT_WIDTH": bitwidth,
                "RAMWIDTH": num_params,
                "PATH2MEM": translate_path_to_int(path2file),
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params", [(6, 23)])
@pytest.mark.parametrize("is_signed", [False, True])
def test_template_trigger(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    is_signed: bool,
):
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth - 1, frac_bits=0, signed=is_signed))
    waveform = [
        arith.to_twos(random.randint(a=arith.minimum_as_integer, b=arith.maximum_as_integer))
        for _ in range(num_params)
    ]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        path2file = tmpdir / "data" / "data.mem"
        write_mem_file(path=path2file, data=waveform, bitwidth=bitwidth)

        check = [waveform[0]]
        for _ in range(1):
            check.extend(waveform[1:])

        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("RAM_WAVEFORM_FULL")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("waveform", "verilog/waveform_ram_full.v")
        cocotb_test_fixture.add_srcs_from_package(bram, "verilog/bram_single_port.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "RAMWIDTH": num_params,
                "PATH2MEM": translate_path_to_int(path2file),
            },
            defines={"TRGG_EXTERNAL": True},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params", [(6, 23)])
@pytest.mark.parametrize("is_signed", [False])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    num_params: int,
    is_signed: bool,
):
    waveform = [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 31, 29, 26, 23, 20, 17, 14, 11, 8, 5, 2, 0]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        path2file = tmpdir / "data" / "data.mem"

        write_mem_file(path=path2file, data=waveform, bitwidth=bitwidth)
        load_and_plugin(
            type="waveform_ram_full",
            id="0",
            params={
                "BITWIDTH": bitwidth,
                "WAIT_WIDTH": bitwidth,
                "RAMWIDTH": num_params,
                "PATH2MEM": translate_path_to_int(path2file),
            },
            path2save=build_dir,
            use_bram=True,
        )

        check = reconstruct_signal(waveform=waveform, num_trials=1)

        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("WAVEFORM_RAM_FULL_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, num_params", [(6, 21)])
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
            do_opt=False,
        )
        check = reconstruct_signal(waveform=data0, num_trials=1)
        cocotb_test_fixture.write({"check": check})
        cocotb_test_fixture.set_top_module_name("WAVEFORM_RAM_FULL_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})
