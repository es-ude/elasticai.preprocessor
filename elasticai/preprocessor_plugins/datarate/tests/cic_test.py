import random

import cocotb
import numpy as np
import pytest

from elasticai.preprocessor.downsampling import DownSampling, DownSamplingSettings, DownSamplingTargets
from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    apply_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.datarate.utils import load_and_plugin


def build_test_signal(
    bitwidth: int,
    num_samples: int,
    seed: int = 42,
) -> list[int]:
    rng = random.Random(seed)
    valrange = 2**bitwidth
    return [rng.randint(0, valrange - 1) for _ in range(num_samples)]


@cocotb.test()
@eai_testbench
async def cic_access(dut, bitwidth: int, dec_rate: int, n_dec: int, sig_in: list[int], check: list[int]):
    gain_cic = dec_rate**n_dec
    await start_sample_module(dut)

    data_out = list()
    for idx, value in enumerate(sig_in):
        result = await apply_sample(dut, int(value) % (1 << len(dut.DATA_IN)))
        assert (result is not None) == (idx % dec_rate == 0), f"DATA_VALID of sample {idx}"
        if result is not None:
            assert result[0] == 2, f"latency of sample {idx} is {result[0]}"
            data_out.append(result[1].to_unsigned())

    ref = [(c * gain_cic) % (1 << len(dut.DATA_OUT)) for c in check]
    assert data_out == ref, f"Input: {sig_in}, output: {data_out}, expected: {ref}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [2, 6, 8, 12, 16])
@pytest.mark.parametrize("dec_rate", [1])
@pytest.mark.parametrize("n_dec", [2])
def test_template(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, dec_rate: int, n_dec: int):
    data_in = build_test_signal(
        bitwidth=bitwidth,
        num_samples=20,
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write({"sig_in": data_in, "check": data_in})
        cocotb_test_fixture.set_top_module_name("FILTER_CIC")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("datarate", "verilog/cic.v")
        cocotb_test_fixture.run(
            params={"BITWIDTH": bitwidth, "DEC_RATE": dec_rate, "N_DEC": n_dec}, defines={}
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("dec_rate", [1])
@pytest.mark.parametrize("n_dec", [2])
def test_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, dec_rate: int, n_dec: int):
    data_in = build_test_signal(
        bitwidth=bitwidth,
        num_samples=20,
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="cic",
            id="0",
            params={"BITWIDTH": bitwidth, "DEC_RATE": dec_rate, "N_DEC": n_dec},
            packages=["datarate"],
            path2save=build_dir,
        )
        cocotb_test_fixture.write({"sig_in": data_in, "check": data_in})
        cocotb_test_fixture.set_top_module_name("CIC_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("dec_rate", [2])
@pytest.mark.parametrize("n_dec", [2])
def test_build_equal(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, dec_rate: int, n_dec: int):
    dut = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=dec_rate,
            method=DownSamplingTargets.CIC,
            num_stages=n_dec,
            poly_order=2,
        )
    )
    data_in = build_test_signal(
        bitwidth=bitwidth,
        num_samples=20,
    )
    data_checked = dut._do_cic(uin=np.asarray(data_in)).tolist()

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
        cocotb_test_fixture.set_top_module_name("CIC_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(
            params={"BITWIDTH": bitwidth, "DEC_RATE": dec_rate, "N_DEC": n_dec},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("dec_rate", [2, 3])
@pytest.mark.parametrize("n_dec", [2])
def test_build_signed(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, dec_rate: int, n_dec: int):
    dut = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=dec_rate,
            method=DownSamplingTargets.CIC,
            num_stages=n_dec,
            poly_order=2,
        )
    )
    data_in = [value - 2 ** (bitwidth - 1) for value in build_test_signal(bitwidth, num_samples=30)]
    data_checked = dut._do_cic(uin=np.asarray(data_in)).tolist()

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.set_input_format(bitwidth, True)
        dut.create_design(
            target="fpga",
            id="2",
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"sig_in": data_in, "check": data_checked})
        cocotb_test_fixture.set_top_module_name("CIC_2")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=build_dir, glob_pattern="*.v")
        cocotb_test_fixture.run(params={}, defines={})
