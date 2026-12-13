import cocotb
import numpy as np
import pytest

from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    calc_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.windower.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def shifting_data(dut, bitwidth: int, elements: int):
    data_in_array = [int(np.random.randint(low=0, high=2**bitwidth - 1)) for _ in range(elements)]
    await start_sample_module(dut)

    for ite, val in enumerate(3 * data_in_array):
        out = await calc_sample(dut, val, latency=1)
        expected = 0 if ite < elements else data_in_array[ite % elements]
        assert out.to_unsigned() == expected, f"sample {ite}"
        newest = dut.DATA_BUF.value.to_unsigned() & (2**bitwidth - 1)
        assert newest == val, f"newest value in DATA_BUF of sample {ite}"


@pytest.mark.simulation
@pytest.mark.parametrize(
    ["bitwidth", "elements"],
    [
        (4, 6),
        (8, 16),
        (10, 31),
        (16, 256),
    ],
)
def test_template(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, elements: int):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("windower", "verilog/shift_register.v")
        cocotb_test_fixture.set_top_module_name("SHIFT_REGISTER")
        cocotb_test_fixture.run(params={"BITWIDTH": bitwidth, "SAMPLES": elements}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(["bitwidth", "elements"], [(8, 6)])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, elements: int):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="shift_register",
            id="0",
            params={"BITWIDTH": bitwidth, "SAMPLES": elements},
            packages=["windower"],
            path2save=build_dir,
            add_ringbuffer=False,
        )
        assert (build_dir / "shift_register_0.v").exists()

        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.set_top_module_name("SHIFT_REGISTER_0")
        cocotb_test_fixture.run(params={}, defines={})
