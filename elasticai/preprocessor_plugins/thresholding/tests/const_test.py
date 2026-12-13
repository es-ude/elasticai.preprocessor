import cocotb
import numpy as np
import pytest
from cocotb.triggers import Timer

from elasticai.preprocessor.testing import CocotbTestFixture, eai_testbench
from elasticai.preprocessor.thresholding import Thresholding, ThresholdSettings
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.thresholding import load_and_plugin


@cocotb.test()
@eai_testbench  # add this
async def const_threshold_test(
    dut,
    bitwidth: int,
    is_signed: int,
    const: int,
):
    await Timer(1, units="step")
    assert len(dut.DATA_OUT) == bitwidth
    if is_signed:
        assert dut.DATA_OUT.value.to_signed() == const
    else:
        assert dut.DATA_OUT.value.to_unsigned() == const


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, const",
    [
        (8, True, 100),
    ],
)
def test_template(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, const: int):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("thresholding", "verilog/const.v")
        cocotb_test_fixture.set_top_module_name("CONST_THRESHOLD")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, is_signed, const", [(8, True, 101), (6, True, -4), (6, False, 60)])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, const: int):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="const",
            id="0",
            params={
                "BITWIDTH": bitwidth,
                "CONST_THR": const,
            },
            packages=["thresholding"],
            path2save=build_dir,
        )

        cocotb_test_fixture.set_top_module_name("CONST_THRESHOLD")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, const",
    [
        (6, True, 10),
    ],
)
def test_build_equal(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    is_signed: bool,
    const: int,
):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        sets = ThresholdSettings(
            method="constant", sampling_rate=100.0, window_sec=1.0, do_quant=False, thr_val=const
        )
        dut = Thresholding(settings=sets)
        dut.forward_float(
            x=np.array([0, 0, 0, 0, 0]),
        )
        dut.create_design(
            id="0",
            target="fpga",
            total_bitwidth=bitwidth,
            is_signed=True,
            path2save=build_dir,
        )

        cocotb_test_fixture.set_top_module_name("CONST_THRESHOLD")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )
