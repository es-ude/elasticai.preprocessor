import cocotb
import numpy as np
import pytest

import elasticai.preprocessor_plugins.windower as windower
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.filter import Filtering, FilterSettings, FilterTargets
from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    calc_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.filter_data.utils import load_and_plugin


def build_testdata(
    bitwidth: int, frac: int, order: int, taps_signal: int = 10, num_repeats: int = 1
) -> list:
    arith_data = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=frac, signed=True))

    used_taps = taps_signal * order
    waveform = [
        2 ** (bitwidth - frac) * 0.495 * np.cos(2 * np.pi * idx / used_taps) for idx in range(used_taps)
    ]
    data = list()
    for _ in range(num_repeats):
        data.extend(waveform)
    return list(map(arith_data.cut_as_integer, data))


@cocotb.test()
@eai_testbench
async def fir_delay(
    dut,
    bitwidth: int,
    fracwidth: int,
    length: int,
    data: list[int],
    check: list[int],
):
    await start_sample_module(dut)

    data_out = []
    for val in data:
        data_out.append((await calc_sample(dut, val, latency=1)).to_signed())

    assert data_out == check, f"DATA_OUT: {data_out}, expected: {check}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, fracwidth", [(8, 7)])
@pytest.mark.parametrize("length", [11])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    fracwidth: int,
    length: int,
):
    data_in = build_testdata(
        bitwidth=bitwidth, frac=fracwidth, order=length, taps_signal=10, num_repeats=1
    )
    data_check = [0 for _ in range(length - 1)]
    data_check.extend(data_in[: -length + 1])

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write({"data": data_in, "check": data_check})
        cocotb_test_fixture.set_top_module_name("FIR_DELAY")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("filter_data", "verilog/filter_fir_delay.v")
        cocotb_test_fixture.add_srcs_from_package(windower, "verilog/ring_buffer.v")
        cocotb_test_fixture.run(
            params={"BITWIDTH": bitwidth, "LENGTH": length},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, fracwidth", [(8, 7)])
@pytest.mark.parametrize("length", [21])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    fracwidth: int,
    length: int,
):
    data_in = build_testdata(
        bitwidth=bitwidth, frac=fracwidth, order=length, taps_signal=10, num_repeats=1
    )
    data_check = [0 for _ in range(length - 1)]
    data_check.extend(data_in[: -length + 1])

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="fir_delay",
            id="0",
            params={
                "BITWIDTH": bitwidth,
                "LENGTH": length,
            },
            packages=["filter_data"],
            path2save=build_dir,
            add_ringbuffer=True,
            add_mac=False,
            use_dsp_mult=False,
        )

        cocotb_test_fixture.write({"data": data_in, "check": data_check})
        cocotb_test_fixture.set_top_module_name("FIR_DELAY_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, fracwidth", [(4, 4), (8, 6), (12, 4)])
@pytest.mark.parametrize("length", [11, 20, 40])
def test_codesign(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, fracwidth: int, length: int):
    dut = Filtering(
        FilterSettings(
            method=FilterTargets("fir"),
            sampling_rate=2e3,
            n_order=1,
            f_filt=[2e3 / length],
            f_type="butter",
            b_type="allpass",
        )
    )
    data_in = build_testdata(
        bitwidth=bitwidth, frac=fracwidth, order=length, taps_signal=4, num_repeats=1
    )

    arith_data = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=fracwidth, signed=True))
    data_fxp = dut.filt_quantized(
        xin=np.asarray(data_in) * arith_data._config.minimum_step_as_rational,
        total_bitwidth=bitwidth,
        fraction_width=fracwidth,
        is_signed=True,
    )
    data_checked = (data_fxp / arith_data._config.minimum_step_as_rational).astype(int).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.create_design(
            target="fpga", total_bitwidth=bitwidth, id="0", path2save=build_dir, is_signed=True
        )
        assert (build_dir / "*.v").exists

        cocotb_test_fixture.write({"data": data_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("FIR_DELAY_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )
