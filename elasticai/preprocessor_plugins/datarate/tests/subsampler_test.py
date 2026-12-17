import cocotb
import numpy as np
import pytest

from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.downsampling import DownSampling, DownSamplingSettings, DownSamplingTargets
from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    apply_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.datarate.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def subsampler_access(
    dut, sig_in: list[int], check: list[int], bitwidth: int, num_dsr: int, index: int, is_signed: bool
):
    await start_sample_module(dut)

    data_out = []
    for idx, sample in enumerate(sig_in):
        result = await apply_sample(dut, sample)
        assert (result is not None) == (idx % num_dsr == index), f"DATA_VALID of sample {idx}"
        if result is not None:
            assert result[0] == 1, f"latency of sample {idx} is {result[0]}"
            data_out.append(result[1].to_signed() if is_signed else result[1].to_unsigned())

    assert data_out == check, f"Input: {sig_in}, output: {data_out}, expected: {check}"


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, num_dsr, index",
    [
        (12, True, 4, 0),
        (12, False, 4, 1),
        (8, False, 8, 1),
    ],
)
def test_template(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int, index: int
):
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    sig_in = np.linspace(
        start=arith.minimum_as_integer, stop=arith.maximum_as_integer, num=10 * num_dsr, dtype=int
    ).tolist()
    check = sig_in[index::num_dsr]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write({"sig_in": sig_in, "check": check})
        cocotb_test_fixture.set_top_module_name("SUBSAMPLER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("datarate", "verilog/subsampler.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "DEC_RATE": num_dsr,
                "INDEX": index,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, num_dsr, index",
    [
        (12, True, 4, 0),
        (12, False, 4, 1),
        (8, False, 8, 1),
    ],
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int, index: int
):
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    sig_in = np.linspace(
        start=arith.minimum_as_integer, stop=arith.maximum_as_integer, num=10 * num_dsr, dtype=int
    ).tolist()
    check = sig_in[index::num_dsr]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        load_and_plugin(
            type="subsampler",
            id="0",
            params={"BITWIDTH": bitwidth, "DEC_RATE": num_dsr, "INDEX": index},
            packages=["datarate"],
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": sig_in, "check": check})
        cocotb_test_fixture.set_top_module_name("SUBSAMPLER_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, num_dsr, index",
    [
        (12, True, 4, 0),
        (12, False, 4, 0),
        (8, False, 8, 0),
    ],
)
def test_build_equal(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int, index: int
):
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    sig_in = np.linspace(
        start=arith.minimum_as_integer, stop=arith.maximum_as_integer, num=10 * num_dsr, dtype=int
    ).tolist()

    dut = DownSampling(
        DownSamplingSettings(
            method=DownSamplingTargets.Subsampling,
            num_stages=5,
            sampling_rate=1000.0,
            dsr=num_dsr,
            poly_order=2,
        )
    )
    data_checked = dut.do_subsampling(data=np.asarray(sig_in), take_sample=0).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.set_input_format(bitwidth, is_signed)
        dut.create_design(
            target="fpga",
            id="1",
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": sig_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("SUBSAMPLER_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(params={}, defines={})
