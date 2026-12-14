"""Helpers for the hardware-software codesign tests of the Verilog rescaler (`rescaler_*_verilog_test.py`)"""

import numpy as np

from elasticai.preprocessor.adc import Rescaler, RescalerSettings, RescalerTargets
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams


def calibrated_rescaler(
    method: str,
    bitwidth_in: int,
    is_signed_in: bool,
    bitwidth_out: int,
    is_signed_out: bool,
    scale_pow2: bool,
    scale_mult_bits: int = 16,
    seed: int = 42,
) -> Rescaler:
    settings = RescalerSettings(
        method=RescalerTargets(method),
        scale_safe=1.0,
        total_bits=bitwidth_out,
        frac_bits=0,
        is_signed=is_signed_out,
        scale_pow2=scale_pow2,
        scale_mult_bits=scale_mult_bits,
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
    assert deviation.max() <= (0 if dut._settings.scale_pow2 else 1)

    bitwidth_out = dut._settings.total_bits
    return pack_words(data, bitwidth_in), pack_words(expected, bitwidth_out)
