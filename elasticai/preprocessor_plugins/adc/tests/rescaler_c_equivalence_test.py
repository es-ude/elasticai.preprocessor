from pathlib import Path
from shutil import which
from uuid import uuid4

import numpy as np
import pytest
from elasticai.equichecker import CompileLoader

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor.adc import Rescaler, RescalerSettings, RescalerTargets
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor.translation.ir2c import get_embedded_datatype
from elasticai.preprocessor_plugins.adc.src.c_compile import build_rescaler

pytestmark = pytest.mark.skipif(which("cc") is None, reason="requires a C compiler")


def _settings(
    method: RescalerTargets, total_bits: int, is_signed: bool, scale_pow2: bool
) -> RescalerSettings:
    return RescalerSettings(
        method=method,
        total_bits=total_bits,
        frac_bits=0,
        is_signed=is_signed,
        scale_safe=1.0,
        scale_pow2=scale_pow2,
    )


ADC_CONFIGS = [
    pytest.param(
        _settings(RescalerTargets.FxP, 8, True, True), 16, True, "signed char", id="fxp_int8_pow2"
    ),
    pytest.param(
        _settings(RescalerTargets.IntSym, 8, False, True),
        16,
        True,
        "unsigned char",
        id="sym_uint8_from_int16_pow2",
    ),
    pytest.param(
        _settings(RescalerTargets.IntSym, 8, True, True),
        12,
        True,
        "signed char",
        id="sym_int8_symmetric_range_pow2",
    ),
    pytest.param(
        _settings(RescalerTargets.IntAsym, 12, True, True),
        8,
        False,
        "signed short",
        id="asym_int12_from_uint8_left_shift_pow2",
    ),
    pytest.param(
        _settings(RescalerTargets.IntAsym, 8, False, False),
        16,
        False,
        "unsigned char",
        id="asym_uint8_float_scale",
    ),
    pytest.param(
        _settings(RescalerTargets.IntSym, 12, True, False),
        16,
        True,
        "signed short",
        id="sym_int12_float_scale",
    ),
    # 32 bit input: the integer path needs a 64 bit accumulator
    pytest.param(
        _settings(RescalerTargets.IntSym, 8, True, True),
        32,
        True,
        "signed char",
        id="sym_int8_from_int32_pow2_int64",
    ),
    # widest output of the float32 path
    pytest.param(
        _settings(RescalerTargets.IntAsym, 24, True, False),
        16,
        True,
        "int",
        id="asym_int24_float_scale",
    ),
]


def _py_adc(settings: RescalerSettings) -> int:
    if settings.is_signed:
        min_int = -(2 ** (settings.total_bits - 1))
        max_int = 2 ** (settings.total_bits - 1) - 1
    else:
        min_int = 0
        max_int = 2**settings.total_bits - 1
    ival = min_int
    return max(min_int, min(max_int, ival))


def test_build_adc_quant_generates_c_files(tmp_path: Path) -> None:
    settings = RescalerSettings(
        method=RescalerTargets.FxP, total_bits=12, frac_bits=0, is_signed=True, scale_safe=1.0
    )
    build_rescaler(settings=settings, path2save=tmp_path, id="0", bitwidth_input=8)
    assert (tmp_path / "rescaler_template.h").exists()
    assert (tmp_path / "rescaler_0.h").exists()
    assert (tmp_path / "rescaler_0.c").exists()


def _int_macro(
    path: Path, settings: RescalerSettings, bitwidth_in: int, is_signed_in: bool, **kwargs
) -> str:
    build_rescaler(
        settings=settings,
        path2save=path,
        id="0",
        bitwidth_input=bitwidth_in,
        is_signed_in=is_signed_in,
        **kwargs,
    )
    lines = (path / "rescaler_0.c").read_text().splitlines()
    return next(line for line in lines if line.startswith("DEF_RESCALER_"))


def test_int_path_constants_and_accumulator_type(tmp_path: Path) -> None:
    settings = _settings(RescalerTargets.IntSym, 8, False, True)
    # right shift: rounding offset (half-up) and zero point are folded into one constant
    macro = _int_macro(tmp_path / "a", settings, 16, True, shift=6, zero_point=128.0)
    assert (
        macro == f"DEF_RESCALER_INT_IMPL(0, int16_t, uint8_t, int32_t, 0, 255, 1, {32 + (128 << 6)}, 6)"
    )
    # left shift: multiplier 2**k, no shift
    macro = _int_macro(tmp_path / "b", settings, 8, False, shift=-4, zero_point=-5.0)
    assert macro == "DEF_RESCALER_INT_IMPL(0, uint8_t, uint8_t, int32_t, 0, 255, 16, -5, 0)"
    # a shift above the input width gives the same result, it is limited
    macro = _int_macro(tmp_path / "c", settings, 16, True, shift=50, zero_point=128.0)
    assert (
        macro
        == f"DEF_RESCALER_INT_IMPL(0, int16_t, uint8_t, int32_t, 0, 255, 1, {(1 << 16) + (128 << 17)}, 17)"
    )
    # 32 bit input does not fit into int32_t
    assert ", int64_t, " in _int_macro(tmp_path / "d", settings, 32, True, shift=3, zero_point=128.0)
    # 32 bit output does not fit either, symmetric signed output has the limits [-qmax, qmax]
    wide = _settings(RescalerTargets.IntAsym, 32, False, True)
    assert ", int64_t, 0, 4294967295, " in _int_macro(
        tmp_path / "e", wide, 16, True, shift=0, zero_point=0.0
    )
    sym = _settings(RescalerTargets.IntSym, 8, True, True)
    assert ", int32_t, -127, 127, " in _int_macro(tmp_path / "f", sym, 12, True, shift=3, zero_point=0.0)
    # the scale cannot be realized with 64 bit
    with pytest.raises(ValueError):
        _int_macro(tmp_path / "g", settings, 32, True, shift=-40, zero_point=0.0)


def test_float_path_constants_and_limits(tmp_path: Path) -> None:
    settings = _settings(RescalerTargets.IntSym, 8, False, False)
    macro = _int_macro(tmp_path / "a", settings, 16, True, scaling_factor=0.5, zero_point=128.4)
    assert macro == "DEF_RESCALER_FLOAT_IMPL(0, int16_t, uint8_t, 0, 255, 0.5f, 128)"
    # float32 has a 24 bit mantissa: wider outputs need a power-of-two scale
    wide = _settings(RescalerTargets.IntAsym, 25, True, False)
    with pytest.raises(ValueError):
        _int_macro(tmp_path / "b", wide, 16, True, scaling_factor=3.0)
    assert "int32_t" in _int_macro(
        tmp_path / "c", _settings(RescalerTargets.IntAsym, 24, True, False), 16, True, scaling_factor=3.0
    )


@pytest.mark.simulation
@pytest.mark.parametrize("settings,bitwidth_in,is_signed_in,c_type", ADC_CONFIGS)
def test_adc_c_matches_python(
    tmp_path: Path,
    settings: RescalerSettings,
    bitwidth_in: int,
    is_signed_in: bool,
    c_type: str,
) -> None:
    backup = get_path_to_project() / "build_test" / f"rescaler_{settings.method.value}_{uuid4().hex[:6]}"
    with temporary_directory(backup) as tmp_path:
        arith_in = FxpArithmetic(FxpParams(total_bits=bitwidth_in, frac_bits=0, signed=is_signed_in))
        in_min, in_max = int(arith_in.minimum_as_integer), int(arith_in.maximum_as_integer)
        rng = np.random.default_rng(42)

        data_calib = rng.integers(in_min // 4, in_max // 4 + 1, size=500)
        dut = Rescaler(settings=settings)
        dut.forward_float(data_calib)
        dut.eval()
        hw = dut.get_hw_params()

        output_dir = tmp_path / "src"
        in_type = get_embedded_datatype(bitwidth_in, is_signed_in)
        build_rescaler(
            settings=settings,
            path2save=output_dir,
            id="0",
            define_path=".",
            bitwidth_input=bitwidth_in,
            scaling_factor=dut._scaling_factor,
            zero_point=dut._zero_point,
            is_signed_in=is_signed_in,
            shift=hw.shift,
        )

        adapter = tmp_path / "adapter.h"
        adapter.write_text(f"_Bool rescaling_data_0({in_type} data, {c_type} *out);\n")
        loader = CompileLoader(
            headers=str(adapter),
            sources=[str(output_dir / "rescaler_0.c")],
            build_dir=str(tmp_path / "cffi-build"),
            module_name=f"rescaler_equivalence_{uuid4().hex}",
        )
        loader.load()

        out = loader.ffi().new(f"{c_type} *")
        calc_adc = loader.get("rescaling_data_0")
        data_in = np.concatenate(
            [
                [in_min, in_max, 0, 1, -1 if is_signed_in else 2],
                rng.integers(in_min, in_max + 1, size=1000),
                data_calib,
            ]
        ).astype(np.int64)

        dtype_in = np.dtype(
            f"{'int' if is_signed_in else 'uint'}{max(8, 2 ** int(np.ceil(np.log2(bitwidth_in))))}"
        )
        data_py = dut.forward_float(x=data_in.astype(dtype_in))
        data_hw = dut.eval().forward_quant(data_in.astype(dtype_in), bitwidth_in, is_signed_in)
        tolerance = 0 if settings.scale_pow2 else 1
        for idx, (inp, outp, outp_hw) in enumerate(zip(data_in, data_py, data_hw)):
            ready = calc_adc(int(inp), out)
            assert ready
            c_value = int(out[0])
            expected = int(round(float(outp) / settings.lsb))
            case = f"index={idx}: input={inp}, python={expected}, hw model={int(outp_hw)}, c={c_value}"
            assert abs(c_value - expected) <= tolerance, case
            # the multiplier of the hardware model has 16 bit, so it is only precise for outputs up to 16 bit
            if settings.scale_pow2 or settings.total_bits <= 16:
                assert abs(c_value - int(outp_hw)) <= tolerance, case
