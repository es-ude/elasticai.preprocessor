from typing import Any

import cocotb
import numpy as np
import pytest
from cocotb.triggers import Timer

from elasticai.preprocessor.adc import Rescaler, RescalerSettings, RescalerTargets
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpConverter, FxpParams
from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    eai_testbench,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.adc.utils import load_and_plugin


def calibrated_rescaler(
    method: str,
    bitwidth_in: int,
    is_signed_in: bool,
    bitwidth_out: int,
    is_signed_out: bool,
    use_uprounding: bool = True,
    seed: int = 42,
) -> Rescaler:
    settings = RescalerSettings(
        method=RescalerTargets(method),
        total_bits=bitwidth_out,
        frac_bits=0,
        is_signed=is_signed_out,
        use_uprounding=use_uprounding,
    )
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth_in, frac_bits=0, signed=is_signed_in))
    in_min, in_max = int(arith.minimum_as_integer), int(arith.maximum_as_integer)
    rng = np.random.default_rng(seed)

    dut = Rescaler(settings=settings)
    dut.train()
    dut.forward_float(rng.integers(in_min // 4, in_max // 4 + 1, size=500))
    return dut.eval()


def build_input_samples(
    bitwidth_in: int, is_signed_in: bool, num_words: int, num_samples: int, seed: int = 7
) -> np.ndarray:
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth_in, frac_bits=0, signed=is_signed_in))
    in_min, in_max = int(arith.minimum_as_integer), int(arith.maximum_as_integer)
    total = num_words * num_samples

    corners = [in_min, in_min + 1, in_max, in_max - 1, 0, 1, 2, 3, -1, -2, -3]
    corners = [val for val in corners if in_min <= val <= in_max]
    rng = np.random.default_rng(seed)
    data = np.concatenate([corners, rng.integers(in_min, in_max + 1, size=total)])[:total]
    return data.astype(np.int64).reshape(num_words, num_samples)


def pack_words(samples: np.ndarray, bitwidth: int) -> list[int]:
    """Packing the rows (num_words, num_samples) of two's complement codes to words: sample i at bits [i*bitwidth +: bitwidth]"""
    mask = (1 << bitwidth) - 1
    return [sum((int(val) & mask) << (idx * bitwidth) for idx, val in enumerate(row)) for row in samples]


def build_codesign_data(
    dut: Rescaler,
    bitwidth_in: int,
    is_signed_in: bool,
    num_words: int,
    num_samples: int,
) -> tuple[list[int], list[int]]:
    data = build_input_samples(bitwidth_in, is_signed_in, num_words, num_samples)
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth_in, frac_bits=0, signed=is_signed_in))
    dtype = np.dtype(
        f"{'int' if is_signed_in else 'uint'}{32 if bitwidth_in > 16 else 16 if bitwidth_in > 8 else 8}"
    )
    assert arith.minimum_as_integer >= np.iinfo(dtype).min

    x = data.astype(dtype)
    expected = dut.eval().forward_quant(x, bitwidth_in, is_signed_in)
    deviation = np.abs(expected - dut.forward_float(x).astype(np.int64))
    assert deviation.max() == 0

    bitwidth_out = dut._settings.total_bits
    return pack_words(data, bitwidth_in), pack_words(expected, bitwidth_out)


@cocotb.test()
@eai_testbench
async def emulator(
    dut,
    data_tb: list[int],
    expected: list[int],
    **_: Any,
):
    # combinational block: no clock, the outputs follow the inputs
    dut.CLK_SYS.value = 0
    dut.RSTN.value = 1
    dut.DATA_IN.value = 0
    for enable, do_calc in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        dut.EN.value = enable
        dut.DO_CALC.value = do_calc
        await Timer(1, unit="ns")
        assert int(dut.DATA_VALID.value) == (enable and do_calc), (
            f"DATA_VALID with EN={enable}, {do_calc=}"
        )

    data_out = list()
    for data in data_tb:
        dut.DATA_IN.value = data
        await Timer(1, unit="ns")
        data_out.append(dut.DATA_OUT.value.to_unsigned())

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
        cocotb_test_fixture.set_top_module_name("RESCALER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("adc", "verilog/rescaler.v")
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
            type="rescaler",
            id="0",
            params={
                "BITWIDTH_IN": bitwidth_in,
                "BITWIDTH_OUT": bitwidth_out,
                "NUM_SAMPLES": num_samples,
                "IS_SIGNED_IN": int(is_signed),
                "IS_SIGNED_OUT": int(is_signed),
                "SHIFT": 0,
                "ZERO_POINT": 0,
                "SYMMETRIC_RANGE": 0,
            },
            packages=["adc"],
            path2save=build_dir,
        )
        assert (build_dir / "rescaler_0.v").exists()

        cocotb_test_fixture.write({"data_tb": data_tb, "expected": []})
        cocotb_test_fixture.set_top_module_name("RESCALER_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("use_uprounding", [True, False])
@pytest.mark.parametrize(
    "method, bitwidth_in, is_signed_in, bitwidth_out, is_signed_out, num_samples",
    [
        pytest.param("fxp", 16, True, 8, True, 4, id="fxp_int8_from_int16"),
        pytest.param("int_sym", 16, True, 8, False, 4, id="sym_uint8_from_int16"),
        pytest.param("int_sym", 12, True, 8, True, 1, id="sym_int8_symmetric_range"),
        pytest.param("int_asym", 8, False, 12, True, 3, id="asym_int12_from_uint8_left_shift"),
        pytest.param("int_asym", 12, False, 8, False, 2, id="asym_uint8_from_uint12"),
    ],
)
def test_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    method: str,
    bitwidth_in: int,
    is_signed_in: bool,
    bitwidth_out: int,
    is_signed_out: bool,
    num_samples: int,
    use_uprounding: bool,
) -> None:
    dut = calibrated_rescaler(
        method=method,
        bitwidth_in=bitwidth_in,
        is_signed_in=is_signed_in,
        bitwidth_out=bitwidth_out,
        is_signed_out=is_signed_out,
        use_uprounding=use_uprounding,
    )
    data_tb, expected = build_codesign_data(
        dut=dut, bitwidth_in=bitwidth_in, is_signed_in=is_signed_in, num_words=24, num_samples=num_samples
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.set_input_format(bitwidth_in, is_signed_in)
        dut.create_design(
            id="0",
            target="fpga",
            path2save=build_dir,
        )
        assert (build_dir / "rescaler_0.v").exists()

        cocotb_test_fixture.write({"data_tb": data_tb, "expected": expected})
        cocotb_test_fixture.set_top_module_name("RESCALER_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={"NUM_SAMPLES": num_samples},
            defines={},
        )
