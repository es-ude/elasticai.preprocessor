import re
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from elasticai.preprocessor import BuildPlatformTargets, DataTransient
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams

from .rescaler import Rescaler, RescalerSettings, RescalerSettingsDefault, RescalerTargets

BIT_CONFIGS = [
    (4, 2, False),
    (4, 2, True),
    (8, 2, False),
    (8, 4, True),
    (12, 4, False),
    (16, 8, True),
    (17, 8, False),
]
ALL_METHODS = list(RescalerTargets)
ALL_CASES = [(m, *cfg) for m, cfg in product(ALL_METHODS, BIT_CONFIGS)]
AFFINE_METHODS = [RescalerTargets.FxP, RescalerTargets.IntAsym]


def get_rescaler(
    method: RescalerTargets = RescalerTargets.FxP,
    total_bits: int = 8,
    frac_bits: int = 2,
    is_signed: bool = False,
    update_params: bool = True,
    use_uprounding: bool = True,
    **settings_kwargs,
) -> Rescaler:
    sets = deepcopy(RescalerSettingsDefault)
    sets.method, sets.total_bits, sets.frac_bits, sets.is_signed = (
        method,
        total_bits,
        frac_bits,
        is_signed,
    )
    sets.use_uprounding = use_uprounding
    for name, value in settings_kwargs.items():
        setattr(sets, name, value)
    return Rescaler(settings=sets, update_params=update_params)


def limits(method: RescalerTargets, total_bits: int, is_signed: bool) -> tuple[int, int, int, np.dtype]:
    arith = FxpArithmetic(FxpParams(total_bits=total_bits, frac_bits=0, signed=is_signed))
    qmin, qmax = int(arith.minimum_as_integer), int(arith.maximum_as_integer)
    lower = -qmax if (method == RescalerTargets.IntSym and is_signed) else qmin
    bits = next(b for b in (8, 16, 32, 64) if total_bits <= b)
    return qmin, qmax, lower, np.dtype(f"{'int' if is_signed else 'uint'}{bits}")


def to_codes(out: np.ndarray, rescaler: Rescaler) -> np.ndarray:
    return np.round(out.astype(np.float64) / rescaler._settings.lsb).astype(np.int64)


def make_data(
    kind: str = "rand",
    dtype=np.int32,
    n: int = 1000,
    seed: int = 0,
    low: int = 0,
    high: int = 1,
    amplitude: float = 1500.0,
    offset: float = 0.0,
    noise: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "rand":
        return rng.integers(low, high, size=n).astype(dtype)
    t = np.linspace(0, 8 * np.pi, n)
    return np.round(offset + amplitude * np.sin(t) + rng.normal(0.0, noise, n)).astype(dtype)


def run_hw(rescaler: Rescaler, x: np.ndarray) -> np.ndarray:
    """Hardware model with fixed parameters (switches the rescaler to eval mode)"""
    return rescaler.eval().forward_quant(x, 8 * x.dtype.itemsize, x.dtype.kind == "i")


def test_settings() -> None:
    for name in ["fxp", "FXP", "int_sym", "INT_ASYM"]:
        sets = RescalerSettings(method=name, total_bits=8, frac_bits=2, is_signed=False)
        assert sets.method == RescalerTargets(name.lower())

        sets = deepcopy(RescalerSettingsDefault)
        sets.method = name
        rescaler = Rescaler(settings=sets)
        assert rescaler._settings.method == RescalerTargets(name.lower())
        assert sets.method == name
        assert rescaler._settings is not sets

    for name in ["posit", "float", ""]:
        sets = deepcopy(RescalerSettingsDefault)
        sets.method = name
        with pytest.raises(ValueError):
            Rescaler(settings=sets)

    assert RescalerSettingsDefault.method == RescalerTargets.FxP
    assert RescalerSettingsDefault.use_uprounding is False
    for method, lsb in [
        (RescalerTargets.FxP, 0.125),
        (RescalerTargets.IntSym, 1),
        (RescalerTargets.IntAsym, 1),
    ]:
        assert RescalerSettings(method, 8, 3, False).lsb == lsb


def test_forward_input_handling() -> None:
    for method in ALL_METHODS:
        for data_type in ["float32", "float64"]:
            with pytest.raises(AttributeError):
                get_rescaler(method).forward_float(make_data(low=-100, high=100, n=101).astype(data_type))
        for data_type in ["int8", "uint8", "int16", "uint16", "int32", "int64"]:
            data = np.arange(0, 100, dtype=data_type)
            assert get_rescaler(method).forward_float(data).shape == data.shape
        with pytest.raises(ValueError):
            get_rescaler(method).forward_float(np.array([], dtype=np.int16))
        fixed = get_rescaler(method, update_params=False)
        fixed.apply_params(1.0, 0.0)
        assert fixed.forward_float(np.array([], dtype=np.int16)).size == 0


def test_call_matches_forward_and_keeps_sampling_rate() -> None:
    data = make_data(low=0, high=256, n=501, dtype=np.uint16)
    for method in ALL_METHODS:
        rescaler = get_rescaler(method)
        out = rescaler(DataTransient(data=data, sampling_rate=1000.0))
        assert out.sampling_rate == 1000.0
        np.testing.assert_array_equal(out.data, rescaler.forward_float(data))


def test_output_dtype_and_code_range() -> None:
    data = np.sort(make_data(low=-300, high=700, n=1001, seed=6))
    data[0], data[-1] = -300, 699

    for method, total_bits, frac_bits, is_signed in ALL_CASES:
        case = f"{method}, {total_bits}, {frac_bits}, {is_signed}"
        qmin, qmax, lower, dtype = limits(method, total_bits, is_signed)
        rescaler = get_rescaler(method, total_bits, frac_bits, is_signed)
        out = rescaler.forward_float(data)
        codes = to_codes(out, rescaler)

        if method == RescalerTargets.FxP:
            assert out.dtype == np.float32, case
            lsb = 2.0**-frac_bits
            np.testing.assert_array_equal(out.astype(np.float64) / lsb, codes, err_msg=case)
            assert out.min() >= qmin * lsb and out.max() <= qmax * lsb, case
        else:
            assert out.dtype == dtype, case

        assert codes.min() >= lower, case
        assert codes.max() <= qmax, case
        assert np.all(np.diff(codes) >= 0), case
        # the scale is rounded up to a power of two: at least half of the range is used
        if method == RescalerTargets.IntSym:
            assert codes.max() >= qmax // 2, case
        else:
            assert codes.max() - codes.min() >= (qmax - qmin) / 2 - 2, case


def test_fxp_codes_equal_int_asym_codes() -> None:
    data = make_data(low=-300, high=700, n=1001, seed=7)
    for total_bits, frac_bits, is_signed in BIT_CONFIGS:
        fxp = get_rescaler(RescalerTargets.FxP, total_bits, frac_bits, is_signed)
        asym = get_rescaler(RescalerTargets.IntAsym, total_bits, frac_bits, is_signed)
        np.testing.assert_array_equal(
            to_codes(fxp.forward_float(data), fxp), asym.forward_float(data).astype(np.int64)
        )


def test_extreme_input_values_span_output_range() -> None:
    qmin, qmax, _, _ = limits(RescalerTargets.FxP, 8, True)
    for data_type in ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64"]:
        info = np.iinfo(data_type)
        data = np.array([info.min, info.min // 2 + info.max // 2, info.max], dtype=data_type)
        for method in AFFINE_METHODS:
            rescaler = get_rescaler(method, 8, 2, True)
            codes = to_codes(rescaler.forward_float(data), rescaler)
            assert qmin <= codes[0] and codes[-1] <= qmax, f"{method}, {data_type}"
            assert codes[-1] - codes[0] >= (qmax - qmin) / 2 - 2, f"{method}, {data_type}"
            assert np.all(np.diff(codes) >= 0), f"{method}, {data_type}"

    for data_type in ["int8", "int16", "int32", "int64"]:
        info = np.iinfo(data_type)
        out = get_rescaler(RescalerTargets.IntSym, 8, 2, True).forward_float(
            np.array([info.min, 0, info.max], dtype=data_type)
        )
        assert -127 <= out[0] <= -63 and out[1] == 0 and 63 <= out[2] <= 127, data_type


def test_int_sym() -> None:
    for total_bits, frac_bits, is_signed in BIT_CONFIGS:
        _, qmax, _, _ = limits(RescalerTargets.IntSym, total_bits, is_signed)
        rescaler = get_rescaler(RescalerTargets.IntSym, total_bits, frac_bits, is_signed)
        zero_point = 0 if is_signed else (qmax + 1) // 2
        # value range which gives exactly the scale 8
        out = rescaler.forward_float(np.array([0, 8 * (qmax - zero_point)], dtype=np.int32))
        assert out[0] == zero_point and rescaler._zero_point == zero_point
        assert out[1] == qmax and rescaler._scaling_factor == 8.0

    d = make_data(low=0, high=1000, n=500, seed=4)
    out = (
        get_rescaler(RescalerTargets.IntSym, 8, 2, True)
        .forward_float(np.concatenate([d, -d, [0]]))
        .astype(np.int64)
    )
    # rounding half-up: ties differ by one code between positive and negative values
    assert np.max(np.abs(out[:500] + out[500:1000])) <= 1
    assert out[-1] == 0
    out = get_rescaler(RescalerTargets.IntSym, 8, 2, True).forward_float(
        np.array([-1000, 0, 1000], dtype=np.int16)
    )
    np.testing.assert_array_equal(out, [-125, 0, 125])

    out = get_rescaler(RescalerTargets.IntSym, 8, 2, False).forward_float(
        np.array([-100, 0, 50, 100], dtype=np.int16)
    )
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, [28, 128, 178, 228])


def test_int_asym() -> None:
    data = np.arange(256, dtype=np.uint8)
    for is_signed, shift, dtype in [(True, 128, np.int8), (False, 0, np.uint8)]:
        out = get_rescaler(RescalerTargets.IntAsym, 8, 2, is_signed).forward_float(data)
        assert out.dtype == dtype
        np.testing.assert_array_equal(out.astype(np.int64), data.astype(np.int64) - shift)

    data = make_data(low=0, high=500, n=501, seed=8)
    # each data set is calibrated by its own rescaler (train mode accumulates the range of all calls)
    out_a = get_rescaler(RescalerTargets.IntAsym, 8, 2, True).forward_float(data)
    out_b = get_rescaler(RescalerTargets.IntAsym, 8, 2, True).forward_float(data + 1000)
    diff = out_a.astype(np.int64) - out_b.astype(np.int64)
    assert np.max(np.abs(diff)) <= 1


def test_constant_input() -> None:
    for method, is_signed in product(ALL_METHODS, [True, False]):
        qmin, qmax, lower, _ = limits(method, 8, is_signed)
        for value in [0, 42, -42]:
            rescaler = get_rescaler(method, 8, 2, is_signed)
            out = rescaler.forward_float(np.full(10, value, dtype=np.int16))
            codes = to_codes(out, rescaler)
            case = f"{method}, {is_signed}, {value}"
            assert np.all(np.isfinite(out)), case
            assert np.all(codes == codes[0]), case
            assert lower <= codes[0] <= qmax, case
            if method in AFFINE_METHODS:
                assert abs(codes[0] - (qmin + qmax) / 2) <= 1, case

    out = get_rescaler(RescalerTargets.IntSym, 8, 2, True).forward_float(np.zeros(10, dtype=np.int16))
    np.testing.assert_array_equal(out, np.zeros(10))


def test_calibration_and_fixed_params() -> None:
    data = make_data(low=-500, high=500, n=501, seed=11)
    for method in ALL_METHODS:
        calib = get_rescaler(method, 8, 2, True)
        ref = calib.forward_float(data)
        scale, zero_point = calib._scaling_factor, calib._zero_point
        calib.forward_float(data * 10)
        assert calib._scaling_factor > scale, method

        fixed = get_rescaler(method, 8, 2, True, update_params=False)
        fixed.apply_params(scale, zero_point)
        np.testing.assert_array_equal(fixed.forward_float(data), ref)
        fixed.forward_float(data * 10)
        assert fixed._scaling_factor == scale and fixed._zero_point == zero_point, method

        rescaler = get_rescaler(method, 8, 2, False, update_params=True)
        rescaler.apply_params(2.0, 10.0)
        codes = to_codes(rescaler.forward_float(np.array([0, 10, 20], dtype=np.int16)), rescaler)
        np.testing.assert_array_equal(codes, [10, 15, 20])
        assert rescaler._scaling_factor == 2.0 and rescaler._zero_point == 10.0, method


def test_fixed_params_saturate_instead_of_wrap() -> None:
    for method, total_bits, frac_bits, is_signed in ALL_CASES:
        case = f"{method}, {total_bits}, {frac_bits}, {is_signed}"
        _, qmax, lower, _ = limits(method, total_bits, is_signed)
        calib = get_rescaler(method, total_bits, frac_bits, is_signed)
        calib.forward_float(make_data(low=-100, high=100, n=501))

        fixed = get_rescaler(method, total_bits, frac_bits, is_signed, update_params=False)
        fixed.apply_params(calib._scaling_factor, calib._zero_point)
        codes = to_codes(
            fixed.forward_float(np.array([-100000, -100, 0, 100, 100000], dtype=np.int32)), fixed
        )
        assert codes[0] == lower, case
        assert codes[-1] == qmax, case
        assert np.all(np.diff(codes) >= 0), case

    for method in AFFINE_METHODS:
        calib = get_rescaler(method, 8, 2, False)
        calib.forward_float(make_data(low=1000, high=2000, n=501, dtype=np.uint16))
        fixed = get_rescaler(method, 8, 2, False, update_params=False)
        fixed.apply_params(calib._scaling_factor, calib._zero_point)
        codes = to_codes(
            fixed.forward_float(np.array([0, 500, 1500, 3000, 65535], dtype=np.uint16)), fixed
        )
        assert codes[0] == 0 and codes[-1] == 255 and np.all(np.diff(codes) >= 0), method


def test_scale_calibration() -> None:
    data = np.sort(make_data(low=-300, high=700, n=1001, seed=6))
    data[0], data[-1] = -300, 699
    for method, total_bits, frac_bits, is_signed in ALL_CASES:
        case = f"{method}, {total_bits}, {frac_bits}, {is_signed}"
        qmin, qmax, lower, _ = limits(method, total_bits, is_signed)
        rescaler = get_rescaler(method, total_bits, frac_bits, is_signed)
        codes = to_codes(rescaler.forward_float(data), rescaler)

        if method == RescalerTargets.IntSym:
            exact = 699 / (qmax if is_signed else qmax - (qmax + 1) // 2)
        else:
            exact = 999 / (qmax - qmin)
        scale = 2.0 ** rescaler.get_hw_params().shift
        assert rescaler._scaling_factor == pytest.approx(exact), case
        assert exact <= scale < 2 * exact, case
        assert codes.min() >= lower and codes.max() <= qmax, case
        assert np.all(np.diff(codes) >= 0), case
        if method in AFFINE_METHODS:
            assert (codes.max() - codes.min()) >= (qmax - lower) / 2 - 2, case

        reconstructed = (codes - rescaler._zero_point) * scale
        assert np.max(np.abs(reconstructed - data)) <= 0.5 * scale * 1.001, case

    for method in ALL_METHODS:
        rescaler = get_rescaler(method, 8, 2, True)
        rescaler.forward_float(np.zeros(10, dtype=np.int16))
        assert rescaler._scaling_factor == 1.0 and rescaler.get_hw_params().shift == 0, method


def test_scale_matches_integer_shift_reference() -> None:
    inputs = [
        make_data(low=-30000, high=30000, n=2000, seed=1, dtype=np.int16),
        make_data(low=0, high=4096, n=2000, seed=2, dtype=np.uint16),
        make_data(low=-5, high=5, n=500, seed=3, dtype=np.int8),
    ]
    for method, total_bits, frac_bits, is_signed in ALL_CASES:
        _, qmax, lower, _ = limits(method, total_bits, is_signed)
        for x in inputs:
            case = f"{method}, {total_bits}, {frac_bits}, {is_signed}, {x.dtype}"
            rescaler = get_rescaler(method, total_bits, frac_bits, is_signed)
            codes = to_codes(rescaler.forward_float(x), rescaler)

            shift, zero_point, x64 = (
                rescaler.get_hw_params().shift,
                int(rescaler._zero_point),
                x.astype(np.int64),
            )
            if shift > 0:
                reference = ((x64 + (1 << (shift - 1))) >> shift) + zero_point
            else:
                reference = (x64 << -shift) + zero_point
            np.testing.assert_array_equal(codes, np.clip(reference, lower, qmax), err_msg=case)


def test_scale_rounds_half_up() -> None:
    for method in ALL_METHODS:
        rescaler = get_rescaler(method, 8, 2, False, update_params=False)
        rescaler.apply_params(4.0, 100.0)
        x = np.array([-6, -2, 2, 6, 10, 1, 3, -1, -3], dtype=np.int16)
        np.testing.assert_array_equal(
            to_codes(rescaler.forward_float(x), rescaler),
            [99, 100, 101, 102, 103, 100, 101, 100, 99],
            err_msg=str(method),
        )


def test_scale_apply_params() -> None:
    for method in ALL_METHODS:
        rescaler = get_rescaler(method, 8, 2, False)
        for scaling in [0.0, -2.0]:
            with pytest.raises(ValueError):
                rescaler.apply_params(scaling, 0.0)
        for use_uprounding, scaling, shift in [
            (True, 3.0, 2),
            (True, 0.3, -1),
            (False, 2.5, 1),
            (False, 3.5, 2),
        ]:
            other = get_rescaler(method, 8, 2, False, use_uprounding=use_uprounding)
            other.apply_params(scaling, 0.0)
            assert (other._scaling_factor, other.get_hw_params().shift) == (scaling, shift)
        for scaling, shift in [(0.25, -2), (1.0, 0), (8.0, 3)]:
            rescaler.apply_params(scaling, 5.0)
            assert rescaler.get_hw_params().shift == shift and rescaler._zero_point == 5.0


@pytest.mark.parametrize(
    "data, up_scale, best_scale",
    [
        # many small values and one larger value: clipping it costs less than the coarser rounding
        (np.concatenate([np.tile(np.arange(-100, 101), 10), [140]]), 2.0, 1.0),
        # short tails: the clipping of the smaller scale is too expensive
        (np.array([-200, 0, 200]), 2.0, 2.0),
    ],
)
def test_scale_selection_without_uprounding(data: np.ndarray, up_scale: float, best_scale: float) -> None:
    for use_uprounding, scale in [(True, up_scale), (False, best_scale)]:
        rescaler = get_rescaler(RescalerTargets.IntSym, 8, 0, True, use_uprounding=use_uprounding)
        out = rescaler.forward_float(data.astype(np.int16))
        assert rescaler.get_hw_params().shift == np.log2(scale), use_uprounding
        np.testing.assert_array_equal(run_hw(rescaler, data.astype(np.int16)), out)


def test_scale_selection_accumulates_data() -> None:
    low = np.tile(np.arange(-100, 101), 10).astype(np.int16)
    high = np.array([140], dtype=np.int16)
    for method in ALL_METHODS:
        both = get_rescaler(method, 8, 0, True, use_uprounding=False)
        both.forward_float(np.concatenate([low, high]))
        split = get_rescaler(method, 8, 0, True, use_uprounding=False)
        split.forward_float(low)
        split.forward_float(high)
        assert (split._shift, split._zero_point) == (both._shift, both._zero_point), method


def test_scale_similarity_and_saturation() -> None:
    x = make_data("sine", np.int16, amplitude=1500.0, noise=50.0, n=2000)
    for method, total_bits, frac_bits, is_signed in ALL_CASES:
        case = f"{method}, {total_bits}, {frac_bits}, {is_signed}"
        _, qmax, lower, _ = limits(method, total_bits, is_signed)
        rescaler = get_rescaler(method, total_bits, frac_bits, is_signed)
        out = rescaler.forward_float(x)
        assert np.corrcoef(x.astype(np.float64), out.astype(np.float64))[0, 1] >= (
            0.98 if total_bits <= 4 else 0.998
        ), case

        fixed = get_rescaler(method, total_bits, frac_bits, is_signed, update_params=False)
        fixed.apply_params(rescaler._scaling_factor, rescaler._zero_point)
        codes = to_codes(fixed.forward_float(np.array([-32768, 0, 32767], dtype=np.int16)), fixed)
        assert codes[0] >= lower and codes[-1] == qmax, case


def test_create_design_wrong_target(tmp_path: Path) -> None:
    for target in ["mem", "pcie"]:
        with pytest.raises(ValueError):
            get_rescaler().set_input_format(8, False).create_design(
                id="0",
                target=target,
                path2save=tmp_path,
            )


@pytest.mark.parametrize(
    "target, files",
    [
        (BuildPlatformTargets.MCU, ["rescaler_1.c", "rescaler_1.h", "rescaler_template.h"]),
        (BuildPlatformTargets.Workstation, ["rescaler_1.c", "rescaler_1.h", "rescaler_template.h"]),
        (BuildPlatformTargets.FPGA, ["rescaler_1.v"]),
    ],
)
def test_create_design(target: BuildPlatformTargets, files: list[str], tmp_path: Path) -> None:
    dut = get_rescaler()
    dut.forward_float(make_data(low=0, high=256, n=100, seed=1))
    dut.set_input_format(8, False)
    dut.create_design(
        id="1",
        target=target,
        path2save=tmp_path,
    )
    assert sorted(file.name for file in tmp_path.glob("*.*")) == sorted(files)


def calibrate(rescaler: Rescaler, x: np.ndarray) -> Rescaler:
    """Calibration like in PyTorch: run the data in train mode, then switch to eval mode (fixed parameters)"""
    rescaler.train()
    rescaler.forward_float(x)
    return rescaler.eval()


def fitted(
    method: RescalerTargets = RescalerTargets.IntSym,
    total_bits: int = 8,
    is_signed: bool = False,
    data: np.ndarray | None = None,
    **kwargs,
) -> Rescaler:
    rescaler = get_rescaler(method, total_bits, 0, is_signed, **kwargs)
    return calibrate(rescaler, make_data(low=-3000, high=3000, n=500, seed=21) if data is None else data)


def test_train_eval_modes() -> None:
    for method in ALL_METHODS:
        rescaler = get_rescaler(method)
        assert rescaler._training is True
        assert rescaler.eval() is rescaler and rescaler._training is False
        assert rescaler.train() is rescaler and rescaler._training is True
        assert rescaler.train(False)._training is False

        assert get_rescaler(method, update_params=False)._training is False

        fixed = get_rescaler(method)
        fixed.apply_params(2.0, 0.0)
        assert fixed._training is False
        assert fixed.train()._training is True


def test_train_accumulates_value_range_and_eval_fixes_params() -> None:
    low = np.array([-100, 0, 100], dtype=np.int32)
    high = np.array([-1000, 0, 5000], dtype=np.int32)
    for method in ALL_METHODS:
        both = calibrate(get_rescaler(method, 8, 2, True), np.concatenate([low, high]))
        rescaler = get_rescaler(method, 8, 2, True)
        assert not rescaler._calibrated
        rescaler.forward_float(low)
        assert rescaler._calibrated
        rescaler.forward_float(high)
        assert (rescaler._scaling_factor, rescaler._zero_point) == (
            both._scaling_factor,
            both._zero_point,
        )
        rescaler.forward_float(low)  # a smaller range never shrinks the calibration
        assert (rescaler._scaling_factor, rescaler._zero_point) == (
            both._scaling_factor,
            both._zero_point,
        )

        scale, zero_point = rescaler._scaling_factor, rescaler._zero_point
        rescaler.eval()
        rescaler.forward_float(low * 100)
        assert (rescaler._scaling_factor, rescaler._zero_point) == (scale, zero_point), method
        rescaler.train()
        rescaler.forward_float(low * 100)
        assert rescaler._scaling_factor > scale, method

        with pytest.raises(AttributeError):
            get_rescaler(method).forward_float(low.astype(np.float32))
        with pytest.raises(ValueError):
            get_rescaler(method).forward_float(np.array([], dtype=np.int32))


def test_adaptive_forward_calibrates_and_fixed_requires_calibration() -> None:
    data = make_data(low=-100, high=100, n=101, seed=3)
    for method in ALL_METHODS:
        adaptive = get_rescaler(method)
        assert not adaptive._calibrated
        adaptive.forward_float(data)
        assert adaptive._calibrated

        fixed = get_rescaler(method, update_params=False)
        with pytest.raises(RuntimeError):
            fixed.forward_float(data)
        fixed.apply_params(1.0, 0.0)
        assert fixed._calibrated
        fixed.forward_float(data)


def test_hw_params() -> None:
    rescaler = get_rescaler(RescalerTargets.IntSym, 8, 0, False)
    with pytest.raises(RuntimeError):
        rescaler.get_hw_params()
    for scaling, shift in [(8.0, 3), (1.0, 0), (0.25, -2)]:
        rescaler.apply_params(scaling, 128.0)
        hw = rescaler.get_hw_params()
        assert (hw.shift, hw.zero_point) == (shift, 128)
        assert (hw.qmin, hw.qmax) == (0, 255)

    signed = get_rescaler(RescalerTargets.IntSym, 8, 0, True)
    signed.apply_params(2.0, 0.0)
    assert (signed.get_hw_params().qmin, signed.get_hw_params().qmax) == (-127, 127)
    asym = get_rescaler(RescalerTargets.IntAsym, 8, 0, True)
    asym.apply_params(2.0, 0.0)
    assert (asym.get_hw_params().qmin, asym.get_hw_params().qmax) == (-128, 127)


def test_forward_quant_matches_forward() -> None:
    inputs = [
        make_data(low=-30000, high=30000, n=2000, seed=1, dtype=np.int16),
        make_data(low=0, high=4096, n=2000, seed=2, dtype=np.uint16),
        make_data(low=-5, high=5, n=500, seed=3, dtype=np.int8),
    ]
    for method, total_bits, frac_bits, is_signed in ALL_CASES:
        for x in inputs:
            case = f"{method}, {total_bits}, {frac_bits}, {is_signed}, {x.dtype}"
            rescaler = get_rescaler(method, total_bits, frac_bits, is_signed)
            expected = to_codes(rescaler.forward_float(x), rescaler)
            codes = run_hw(rescaler, x)
            assert codes.dtype == np.int64, case
            np.testing.assert_array_equal(codes.astype(np.int64), expected, err_msg=case)

            other = run_hw(rescaler, np.concatenate([x, x[::-1]]) // 4)
            assert other.size == 2 * x.size


def test_forward_quant_input_checks() -> None:
    rescaler = fitted().eval()
    with pytest.raises(AttributeError):
        rescaler.forward_quant(np.zeros(4, dtype=np.float32), 16, True)
    with pytest.raises(AttributeError):
        rescaler.forward_quant(np.zeros(4, dtype=np.int64), 40, True)
    with pytest.raises(RuntimeError):
        get_rescaler().eval().forward_quant(np.zeros(4, dtype=np.int16), 16, True)
    assert rescaler.forward_quant(np.array([], dtype=np.int16), 16, True).size == 0


@given(
    x=arrays(np.int32, shape=st.integers(1, 200), elements=st.integers(-(2**31), 2**31 - 1)),
    shift=st.integers(-8, 40),
    zero_point=st.integers(-300, 300),
    method=st.sampled_from(ALL_METHODS),
    total_bits=st.sampled_from([4, 8, 12, 16]),
    is_signed=st.booleans(),
)
def test_forward_quant_equals_forward_for_any_fixed_params(
    x: np.ndarray, shift: int, zero_point: int, method: RescalerTargets, total_bits: int, is_signed: bool
) -> None:
    rescaler = get_rescaler(method, total_bits, 0, is_signed, update_params=False)
    rescaler.apply_params(2.0**shift, float(zero_point))
    expected = to_codes(rescaler.forward_float(x), rescaler)
    np.testing.assert_array_equal(run_hw(rescaler, x), expected)


def test_create_design_requires_calibration(tmp_path: Path) -> None:
    for target in ["mcu", "fpga"]:
        with pytest.raises(RuntimeError):
            get_rescaler().set_input_format(8, False).create_design(
                id="0",
                target=target,
                path2save=tmp_path,
            )
    assert not list(tmp_path.glob("*"))


def _read(path: Path, suffix: str) -> str:
    return next(path.glob(f"*{suffix}")).read_text()


def _verilog_localparam(code: str, name: str) -> int:
    match = re.search(rf"localparam integer {name} = (-?\d+);", code)
    assert match is not None, name
    return int(match.group(1))


def test_create_design_verilog_uses_calibrated_params(tmp_path: Path) -> None:
    rescaler = fitted(RescalerTargets.IntSym, 8, False, data=np.array([-5000, 0, 4000], dtype=np.int16))
    hw = rescaler.get_hw_params()
    rescaler.set_input_format(16, True)
    rescaler.create_design(
        id="1",
        target="fpga",
        path2save=tmp_path,
    )
    code = _read(tmp_path, ".v")
    assert hw.shift == 6 and hw.zero_point == 128
    assert _verilog_localparam(code, "SHIFT") == hw.shift
    assert _verilog_localparam(code, "ZERO_POINT") == hw.zero_point
    assert _verilog_localparam(code, "SYMMETRIC_RANGE") == 0
    assert "parameter integer BITWIDTH_IN = 16," in code
    assert "parameter integer IS_SIGNED_IN = 1," in code
    assert "parameter integer BITWIDTH_OUT = 8," in code
    assert "parameter integer IS_SIGNED_OUT = 0," in code


def test_create_design_verilog_left_shift_and_symmetric_range(tmp_path: Path) -> None:
    rescaler = get_rescaler(RescalerTargets.IntSym, 12, 0, True)
    calibrate(rescaler, np.array([-100, 100], dtype=np.int8))
    assert rescaler.get_hw_params().shift == -4
    rescaler.set_input_format(8, True)
    rescaler.create_design(
        id="1",
        target="fpga",
        path2save=tmp_path,
    )
    code = _read(tmp_path, ".v")
    assert _verilog_localparam(code, "SHIFT") == -4
    assert _verilog_localparam(code, "ZERO_POINT") == 0
    assert _verilog_localparam(code, "SYMMETRIC_RANGE") == 1
    assert "parameter integer IS_SIGNED_OUT = 1," in code


def test_create_design_input_signedness(tmp_path: Path) -> None:
    # signed input and unsigned output, the input type must not follow the output format
    rescaler = fitted(RescalerTargets.IntSym, 8, False)
    rescaler.set_input_format(16, True)
    rescaler.create_design(
        id="1",
        target="mcu",
        path2save=tmp_path,
    )
    assert "in_type = int16_t, out_type = uint8_t" in _read(tmp_path, ".c")

    # setting is_signed_in overrides the format of the pipeline
    path = tmp_path / "override"
    rescaler = fitted(RescalerTargets.IntSym, 8, False, is_signed_in=False)
    rescaler.set_input_format(16, True)
    rescaler.create_design(
        id="1",
        target="mcu",
        path2save=path,
    )
    assert "in_type = uint16_t, out_type = uint8_t" in _read(path, ".c")


def test_create_design_c_uses_integer_shift(tmp_path: Path) -> None:
    rescaler = fitted(RescalerTargets.IntSym, 8, False)
    rescaler.set_input_format(16, True)
    rescaler.create_design(
        id="1",
        target="mcu",
        path2save=tmp_path,
    )
    shift = rescaler.get_hw_params().shift
    add = (1 << (shift - 1)) + (128 << shift)  # rounding offset and zero point in one constant
    assert f"DEF_RESCALER_INT_IMPL(1, int16_t, uint8_t, int32_t, 0, 255, 1, {add}, {shift})" in _read(
        tmp_path, ".c"
    )


@pytest.mark.parametrize("method", [RescalerTargets.FxP, RescalerTargets.IntSym, RescalerTargets.IntAsym])
def test_quantized_call_is_hardware_model(method: RescalerTargets) -> None:
    data = np.random.default_rng(3).integers(-1000, 1000, size=200)
    dut = get_rescaler(method, total_bits=8, frac_bits=2, is_signed=True)
    out = dut(DataTransient(data, 1e3, total_bits=16))
    np.testing.assert_array_equal(out.data, run_hw(dut, data.astype(np.int32)))
    assert (out.total_bits, out.is_signed) == (8, True)


def test_float_call_marks_integer_output_as_quantized() -> None:
    data = np.arange(-100, 100, dtype=np.int16)
    int_out = get_rescaler(RescalerTargets.IntSym, total_bits=6, is_signed=True)(DataTransient(data, 1e3))
    fxp_out = get_rescaler(RescalerTargets.FxP, total_bits=6, is_signed=True)(DataTransient(data, 1e3))
    assert (int_out.total_bits, fxp_out.total_bits) == (6, None)
