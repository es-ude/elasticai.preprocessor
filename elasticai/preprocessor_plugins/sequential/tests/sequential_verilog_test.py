import cocotb
import pytest

from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    calc_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory


@cocotb.test()
@eai_testbench
async def sequential_verilog_tb(
    dut,
    bitwidth: int,
    size_input: int,
    size_output: int,
):
    await start_sample_module(dut)

    for _ in range(8):
        await calc_sample(dut, 0, latency=1)


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, size_input, size_output", [(8, 4, 2)])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    size_input: int,
    size_output: int,
) -> None:
    cocotb_test_fixture.set_top_module_name("PREPROCESSOR")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package(package="sequential", glob_pattern="verilog/sequential.v")
    cocotb_test_fixture.run(
        params={
            "BITWIDTH_INPUT": bitwidth,
            "BITWIDTH_OUTPUT": bitwidth,
            "SIZE_INPUT": size_input,
            "SIZE_OUTPUT": size_output,
        },
        defines={},
    )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, size_input, size_output", [(12, 1, 32)])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    size_input: int,
    size_output: int,
) -> None:
    from elasticai.preprocessor_plugins.sequential.utils import load_and_plugin

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        load_and_plugin(
            type="sequential",
            id="0",
            params={
                "BITWIDTH_INPUT": bitwidth,
                "BITWIDTH_OUTPUT": bitwidth,
                "SIZE_INPUT": size_input,
                "SIZE_OUTPUT": size_output,
            },
            path2save=build_dir,
        )

        cocotb_test_fixture.set_top_module_name("SEQUENTIAL_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )
