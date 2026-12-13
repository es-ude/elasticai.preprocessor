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


@cocotb.test()
@eai_testbench
async def both_register_tb(dut, bitwidth: int, samples: int):
    data_in_array = [
        int(2 ** (bitwidth - 1) * (1 + np.cos(2 * np.pi * idx / samples))) for idx in range(samples)
    ]
    data_in_array = [min(max(val, 0), 2**bitwidth - 1) for val in data_in_array]
    await start_sample_module(dut)

    for ite, val in enumerate(3 * data_in_array):
        await calc_sample(dut, val, latency=1, signal="DATA_OUT0")
        assert dut.DATA_BUF0.value == dut.DATA_BUF1.value, f"buffer of sample {ite}"
        assert dut.DATA_OUT0.value == dut.DATA_OUT1.value, f"output of sample {ite}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, samples", [(8, 12), (6, 128)])
def test_output_shift_and_ringbuffer(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, samples: int):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.set_top_module_name("BOTH_REGISTER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("windower", "verilog/both_register.v")
        cocotb_test_fixture.add_srcs_from_package("windower", "verilog/shift_register.v")
        cocotb_test_fixture.add_srcs_from_package("windower", "verilog/ring_buffer.v")
        cocotb_test_fixture.run(params={"BITWIDTH": bitwidth, "SAMPLES": samples}, defines={})
