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
async def downsampler_mean_access(
    dut,
    sig_in: list[int],
    check: list[int],
    bitwidth: int,
    is_signed: bool,
    num_dsr: int,
    exact: bool = False,
):
    await start_sample_module(dut)

    data_out = []
    for idx, sample in enumerate(sig_in):
        result = await apply_sample(dut, sample)
        is_last = idx % num_dsr == num_dsr - 1
        assert (result is not None) == is_last, f"DATA_VALID of sample {idx}"
        if result is not None:
            assert result[0] == 2, f"latency of sample {idx} is {result[0]}"
            data_out.append(result[1].to_signed() if is_signed else result[1].to_unsigned())

    if exact:
        passed = data_out == check
    else:
        passed = len(data_out) >= len(check) and all(
            abs(out - exp) <= 1 for out, exp in zip(data_out, check)
        )
    assert passed, f"Input: {sig_in}, output: {data_out}, expected: {check}"


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, num_dsr",
    [
        (12, True, 3),
        (8, False, 3),
    ],
)
def test_func_po2(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int):
    sig_in_po2 = [1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8]
    check_po2 = [2, 6]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write({"sig_in": sig_in_po2, "check": check_po2})
        cocotb_test_fixture.set_top_module_name("DOWNSAMPLER_MEAN")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("datarate", "verilog/downsampler_mean.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "DEC_RATE": num_dsr,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, num_dsr",
    [
        (12, True, 3),
        (8, False, 3),
    ],
)
def test_func_mean(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int):
    sig_in = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9]
    check = [2, 5, 8]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write({"sig_in": sig_in, "check": check})
        cocotb_test_fixture.set_top_module_name("DOWNSAMPLER_MEAN")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("datarate", "verilog/downsampler_mean.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "DEC_RATE": num_dsr,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, num_dsr",
    [
        (12, True, 3),
        (8, False, 3),
    ],
)
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int):
    sig_in = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9]
    check = [2, 5, 8]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        load_and_plugin(
            type="downsampler_mean",
            id="0",
            params={"BITWIDTH": bitwidth, "DEC_RATE": 3},
            packages=["datarate"],
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": sig_in, "check": check})
        cocotb_test_fixture.set_top_module_name("DOWNSAMPLER_MEAN_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, is_signed, num_dsr",
    [
        (12, True, 4),
        (12, False, 4),
        (8, False, 6),
        (10, True, 6),
    ],
)
def test_build_equal(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int
):
    dut = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=num_dsr,
            method=DownSamplingTargets.Simple,
            num_stages=1,
            poly_order=2,
        )
    )

    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    sig_in = np.linspace(
        start=arith.minimum_as_integer, stop=arith.maximum_as_integer, num=10 * num_dsr, dtype=int
    ).tolist()
    sig_in.extend([sig_in[-1] for _ in range(num_dsr)])
    data_checked = (dut._do_simple(uin=np.asarray(sig_in)).astype(int)).tolist()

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
        cocotb_test_fixture.set_top_module_name("DOWNSAMPLER_MEAN_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, is_signed, num_dsr", [(8, True, 4), (10, True, 6)])
def test_quant_equal(
    cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool, num_dsr: int
):
    dut = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=num_dsr,
            method=DownSamplingTargets.Simple,
            num_stages=1,
            poly_order=2,
        )
    )
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    sig_in = np.random.default_rng(5).integers(
        arith.minimum_as_integer, arith.maximum_as_integer + 1, size=20 * num_dsr
    )
    check = dut.forward_quant(sig_in, bitwidth, is_signed).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        dut.set_input_format(bitwidth, is_signed)
        dut.create_design(
            target="fpga",
            id="2",
            path2save=build_dir,
        )
        cocotb_test_fixture.write({"sig_in": sig_in.tolist(), "check": check, "exact": True})
        cocotb_test_fixture.set_top_module_name("DOWNSAMPLER_MEAN_2")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})
