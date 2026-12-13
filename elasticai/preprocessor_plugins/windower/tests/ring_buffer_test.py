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
async def ring_register_tb(
    dut,
    bitwidth: int,
    samples: int,
):
    used_bitwidth = int(dut.BITWIDTH.value)
    used_adrwidth = int(dut.SAMPLES.value)
    data_in_array = [
        int(2 ** (used_bitwidth - 1) * (1 + np.cos(2 * np.pi * idx / used_adrwidth)))
        for idx in range(used_adrwidth)
    ]
    data_in_array = [min(max(val, 0), 2**used_bitwidth - 1) for val in data_in_array]
    await start_sample_module(dut)

    for ite, val in enumerate(3 * data_in_array):
        out = await calc_sample(dut, val, latency=1)
        expected = 0 if ite < used_adrwidth else data_in_array[ite % used_adrwidth]
        assert out.to_unsigned() == expected, f"sample {ite}"
        newest = dut.DATA_BUF.value.to_unsigned() & (2**used_bitwidth - 1)
        assert newest == val, f"newest value in DATA_BUF of sample {ite}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [4, 8, 12])
@pytest.mark.parametrize("samples", [8, 32])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package(
            "windower",
            "verilog/ring_buffer.v",
        )

        cocotb_test_fixture.set_top_module_name("RING_BUFFER")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "SAMPLES": samples,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("samples", [32])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="ring_buffer",
            id="",
            params={
                "BITWIDTH": bitwidth,
                "SAMPLES": samples,
            },
            packages=["windower"],
            path2save=build_dir,
            add_ringbuffer=True,
        )

        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.set_top_module_name("RING_BUFFER")
        cocotb_test_fixture.run(params={}, defines={})
