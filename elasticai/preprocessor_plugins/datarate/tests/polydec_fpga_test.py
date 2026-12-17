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


def build_test_signal(bitwidth: int, frac: int = 0, num_periods: int = 2, n_samples: int = 22) -> list:
    arith_data = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=frac, signed=False))
    mid_cm = 2 ** (bitwidth - 1)

    sig_in = mid_cm + (mid_cm - 2) * np.sin(
        np.linspace(0, num_periods * 2 * np.pi, n_samples, dtype=float)
    )
    return [arith_data.cut_as_integer(float(v)) for v in sig_in]


FIXED_SIG_IN = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
FIXED_CHECK = {
    1: [1, 5, 1, 5, 1, 5],  # y_k = x[2k+1] + x[2k]
    2: [1, 8, 4, 8, 4, 8],  # y_k = x[2k+1] + 2*x[2k] + x[2k-1]
}


@cocotb.test()
@eai_testbench
async def polyphase_access(
    dut, sig_in: list[int], check: list[int], dsr: int = 2, num_stages: int = 1, **_
):
    await start_sample_module(dut)

    data_out = list()
    for idx, value in enumerate(sig_in):
        result = await apply_sample(dut, int(value) % (1 << len(dut.DATA_IN)))
        assert (result is not None) == (idx % dsr == dsr - 1), f"DATA_VALID of sample {idx}"
        if result is not None:
            assert result[0] == num_stages, f"latency of sample {idx} is {result[0]}"
            data_out.append(result[1].to_unsigned())

    ref = [int(value) % (1 << len(dut.DATA_OUT)) for value in check]
    assert data_out == ref, f"Input: {sig_in}, output: {data_out}, expected: {ref}"


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, poly_order",
    [
        (3, 1),
        (3, 2),
    ],
)
def test_template(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, poly_order: int):
    sig_in = FIXED_SIG_IN
    check = FIXED_CHECK[poly_order]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write({"sig_in": sig_in, "check": check})
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("datarate", "verilog/polydec_fpga.v")
        cocotb_test_fixture.set_top_module_name("FILTER_POLYDEC_FPGA")
        cocotb_test_fixture.run(
            params={"BITWIDTH": bitwidth, "POLY_ORDER": poly_order, "NUM_STAGES": 1}, defines={}
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, poly_order",
    [
        (3, 1),
    ],
)
def test_build_first_order(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, poly_order: int):
    sig_in = FIXED_SIG_IN
    check = FIXED_CHECK[poly_order]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="polydec_fpga",
            id="0",
            params={"BITWIDTH": bitwidth, "POLY_ORDER": poly_order, "NUM_STAGES": 1},
            packages=["datarate"],
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": sig_in, "check": check})
        cocotb_test_fixture.set_top_module_name("POLYDEC_FPGA_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth, poly_order",
    [
        (3, 2),
    ],
)
def test_build_second_order(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, poly_order: int):
    sig_in = FIXED_SIG_IN
    check = FIXED_CHECK[poly_order]

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="polydec_fpga",
            id="0",
            params={"BITWIDTH": bitwidth, "POLY_ORDER": poly_order, "NUM_STAGES": 1},
            packages=["datarate"],
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": sig_in, "check": check})
        cocotb_test_fixture.set_top_module_name("POLYDEC_FPGA_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, poly_order", [(3, 1)])
def test_build_equal_first_order(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, poly_order: int):
    dut = DownSampling(
        DownSamplingSettings(
            method=DownSamplingTargets.Polyphase,
            num_stages=1,
            sampling_rate=1000.0,
            dsr=2,
            poly_order=poly_order,
        )
    )
    data_in = build_test_signal(
        bitwidth=bitwidth,
        num_periods=2,
        n_samples=22,
    )

    data_checked = dut._do_decimation_polyphase_order_one(uin=np.asarray(data_in)).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        dut.set_input_format(bitwidth, True)
        dut.create_design(
            target="fpga",
            id="1",
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": data_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("POLYDEC_FPGA_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, poly_order", [(3, 2)])
def test_build_equal_second_order(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, poly_order: int):
    dut = DownSampling(
        DownSamplingSettings(
            method=DownSamplingTargets.Polyphase,
            num_stages=1,
            sampling_rate=1000.0,
            dsr=2,
            poly_order=poly_order,
        )
    )
    data_in = build_test_signal(
        bitwidth=bitwidth,
        num_periods=2,
        n_samples=22,
    )

    data_checked = dut._do_decimation_polyphase_order_two(uin=np.asarray(data_in)).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.set_input_format(bitwidth, True)
        dut.create_design(
            target="fpga",
            id="1",
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": data_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("POLYDEC_FPGA_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, poly_order", [(3, 1), (3, 2)])
def test_build_signed(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, poly_order: int):
    dut = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=2,
            method=DownSamplingTargets.Polyphase,
            num_stages=1,
            poly_order=poly_order,
        )
    )
    data_in = [3, -1, -4, 2, 0, -3, 1, 3, -2, -2, 3, -4]
    if poly_order == 1:
        data_checked = dut._do_decimation_polyphase_order_one(uin=np.asarray(data_in)).tolist()
    else:
        data_checked = dut._do_decimation_polyphase_order_two(uin=np.asarray(data_in)).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="polydec_fpga",
            id="0",
            params={"BITWIDTH": bitwidth, "POLY_ORDER": poly_order, "NUM_STAGES": 1},
            packages=["datarate"],
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": data_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("POLYDEC_FPGA_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, poly_order, dsr", [(4, 1, 4), (4, 2, 4), (4, 2, 8)])
def test_build_cascade(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, poly_order: int, dsr: int):
    dut = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=dsr,
            poly_order=poly_order,
            method=DownSamplingTargets.Polyphase,
            num_stages=1,
        )
    )
    data_in = [3, -1, -4, 2, 0, -3, 1, 3, -2, -2, 3, -4, 5, 7, -8, 6] * 2
    data_checked = dut._do_decimation_polyphase(uin=np.asarray(data_in)).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        dut.set_input_format(bitwidth, True)
        dut.create_design(target="fpga", id="2", path2save=build_dir)

        cocotb_test_fixture.write(
            {"sig_in": data_in, "check": data_checked, "dsr": dsr, "num_stages": dsr.bit_length() - 1}
        )
        cocotb_test_fixture.set_top_module_name("POLYDEC_FPGA_2")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(params={}, defines={})
