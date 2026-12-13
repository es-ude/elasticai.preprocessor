from typing import Any

import cocotb
import numpy as np
import pytest

from elasticai.preprocessor.arithmetic import FxpConverter, FxpParams
from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    apply_sample,
    calc_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.adc.tests.rescaler_codesign_utils import (
    build_codesign_data,
    calibrated_rescaler,
)
from elasticai.preprocessor_plugins.adc.utils import load_and_plugin


@cocotb.test()
@eai_testbench
async def emulator(
    dut,
    data_tb: list[int],
    expected: list[int],
    **_: Any,
):
    await start_sample_module(dut)
    num_samples = int(dut.NUM_SAMPLES.value)
    latency = 1 if num_samples == 1 else num_samples + 1

    # no result while the module is disabled
    dut.EN.value = 0
    assert await apply_sample(dut, 0, latency + 3) is None, "DATA_VALID while EN is low"
    dut.EN.value = 1

    data_out = list()
    for data in data_tb:
        data_out.append((await calc_sample(dut, data, latency)).to_unsigned())

    if len(expected) > 0:
        wrong = [idx for idx, (val, ref) in enumerate(zip(data_out, expected)) if val != ref]
        details = [(hex(data_tb[idx]), hex(data_out[idx]), hex(expected[idx])) for idx in wrong[:5]]
        assert data_out == expected, (
            f"{len(wrong)} of {len(expected)} words wrong, (in, out, expected): {details}"
        )


def build_data(
    bitwidth: int, is_signed: bool, num_samples: int, num_repeats: int
) -> tuple[list[int], list[int]]:
    data_tb = list()
    data_ch = list()
    arith = FxpConverter(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    for ite in range(num_repeats):
        num = np.random.randint(
            low=arith._config.minimum_as_integer,
            high=arith._config.maximum_as_integer,
            size=(num_samples,),
        ).tolist()
        data_ch.append(num)

        val = ""
        for val0 in num:
            val += arith.integer_to_binary_string_verilog(val0).split("b")[-1]
        data_tb.append(int(val, 2))
    return data_ch, data_tb


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth_in, bitwidth_out, is_signed, num_samples, num_repeat", [(8, 8, True, 4, 2)]
)
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth_in: int,
    bitwidth_out: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
) -> None:

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        data_ck, data_tb = build_data(
            bitwidth=bitwidth_in, is_signed=is_signed, num_samples=num_samples, num_repeats=num_repeat
        )
        cocotb_test_fixture.write({"data_tb": data_tb, "expected": []})
        cocotb_test_fixture.set_top_module_name("RESCALER_MULT")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("adc", "verilog/rescaler_mult.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH_IN": bitwidth_in,
                "IS_SIGNED_IN": is_signed,
                "BITWIDTH_OUT": bitwidth_out,
                "IS_SIGNED_OUT": is_signed,
                "NUM_SAMPLES": num_samples,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "bitwidth_in, bitwidth_out, is_signed, num_samples, num_repeat", [(8, 8, True, 12, 2)]
)
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth_in: int,
    bitwidth_out: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
) -> None:

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        data_ck, data_tb = build_data(
            bitwidth=bitwidth_in, is_signed=is_signed, num_samples=num_samples, num_repeats=num_repeat
        )

        load_and_plugin(
            type="rescaler_mult",
            id="0",
            params={
                "BITWIDTH_IN": bitwidth_in,
                "BITWIDTH_OUT": bitwidth_out,
                "NUM_SAMPLES": num_samples,
                "IS_SIGNED_IN": int(is_signed),
                "IS_SIGNED_OUT": int(is_signed),
                "SCALE_MULT": 1,
                "SCALE_SHIFT": 0,
                "ZERO_POINT": 0,
                "SYMMETRIC_RANGE": 0,
            },
            packages=["adc"],
            path2save=build_dir,
        )
        assert (build_dir / "rescaler_mult_0.v").exists()

        cocotb_test_fixture.write({"data_tb": data_tb, "expected": []})
        cocotb_test_fixture.set_top_module_name("RESCALER_MULT_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize(
    "method, bitwidth_in, is_signed_in, bitwidth_out, is_signed_out, scale_mult_bits, num_samples",
    [
        pytest.param("fxp", 16, True, 8, True, 16, 4, id="fxp_int8_from_int16"),
        pytest.param("int_sym", 16, True, 8, False, 16, 4, id="sym_uint8_from_int16"),
        pytest.param("int_sym", 12, True, 12, True, 16, 1, id="sym_int12_symmetric_range"),
        pytest.param("int_asym", 8, False, 8, False, 16, 3, id="asym_uint8_from_uint8"),
        pytest.param("int_asym", 12, True, 8, True, 16, 2, id="asym_int8_from_int12"),
        # small multiplier: exact ties occur and are rounded half-up
        pytest.param("int_sym", 12, True, 8, True, 4, 2, id="sym_int8_4bit_multiplier_ties"),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    method: str,
    bitwidth_in: int,
    is_signed_in: bool,
    bitwidth_out: int,
    is_signed_out: bool,
    scale_mult_bits: int,
    num_samples: int,
) -> None:
    dut = calibrated_rescaler(
        method=method,
        bitwidth_in=bitwidth_in,
        is_signed_in=is_signed_in,
        bitwidth_out=bitwidth_out,
        is_signed_out=is_signed_out,
        scale_pow2=False,
        scale_mult_bits=scale_mult_bits,
    )
    data_tb, expected = build_codesign_data(
        dut=dut, bitwidth_in=bitwidth_in, is_signed_in=is_signed_in, num_words=24, num_samples=num_samples
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.create_design(
            id="0",
            target="fpga",
            path2save=build_dir,
            total_bitwidth=bitwidth_in,
            frac_bitwidth=0,
            is_signed=is_signed_in,
        )
        assert (build_dir / "rescaler_mult_0.v").exists()

        cocotb_test_fixture.write({"data_tb": data_tb, "expected": expected})
        cocotb_test_fixture.set_top_module_name("RESCALER_MULT_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={"NUM_SAMPLES": num_samples},
            defines={},
        )
