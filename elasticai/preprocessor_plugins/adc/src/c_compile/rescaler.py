from datetime import datetime
from pathlib import Path

import elasticai.preprocessor_plugins.adc as design_plugin
from elasticai.preprocessor.adc import RescalerSettings
from elasticai.preprocessor.translation.ir2c import (
    generate_c_files,
    get_embedded_datatype,
    replace_variables_with_parameters,
)

# float32 (FPU of the target) represents integers exactly up to 24 bit
MAX_FLOAT_OUTPUT_BITS = 24


def _c_float(v: float) -> str:
    s = f"{v:.8g}"
    if "." not in s and "e" not in s:
        s += ".0"
    return s + "f"


def _limits(total_bits: int, is_signed: bool, symmetric: bool) -> tuple[int, int]:
    """Output code limits: symmetric (only signed) uses [-max, max], otherwise the full range of the datatype"""
    if is_signed:
        qmax = (1 << (total_bits - 1)) - 1
        return (-qmax if symmetric else -qmax - 1), qmax
    return 0, (1 << total_bits) - 1


def _int_constants(
    bitwidth_input: int, is_signed_in: bool, shift: int, zero_point: int, qmin: int, qmax: int
) -> dict[str, str]:
    """Constants of the integer path: q = clip((data * mult + add) >> shift), rounding half-up.
    The rounding offset and the zero point are folded into `add`. The accumulator is int32_t if all values fit
    (native word of a 32-bit MCU), otherwise int64_t."""
    in_min = -(1 << (bitwidth_input - 1)) if is_signed_in else 0
    in_max = (1 << (bitwidth_input - 1)) - 1 if is_signed_in else (1 << bitwidth_input) - 1
    if shift > 0:
        # a larger shift gives the same result (the rounded value is 0 for any input) but could overflow
        shift = min(shift, bitwidth_input + 1)
        mult = 1
        add = (1 << (shift - 1)) + (zero_point << shift)
    else:
        mult = 1 << -shift
        add = zero_point
        shift = 0

    bound = max(abs(in_min * mult + add), abs(in_max * mult + add), abs(qmin), abs(qmax))
    if bound >= 1 << 63:
        raise ValueError("The scale cannot be realized with 64 bit integer arithmetic")
    acc_type = "int32_t" if bound < 1 << 31 and shift <= 30 else "int64_t"
    return {
        "acc_type": acc_type,
        "mult_val": str(mult),
        "add_val": str(add),
        "shift_val": str(shift),
    }


def build_rescaler(
    settings: RescalerSettings,
    path2save: Path,
    id: str,
    bitwidth_input: int,
    define_path: str = "src",
    scaling_factor: float = 1.0,
    zero_point: float = 0.0,
    is_signed_in: bool | None = None,
    shift: int | None = None,
) -> None:
    """Generate C files for rescaling the data stream (integer input → integer output, streaming interface).
    The code is written for a 32-bit MCU with a single-precision FPU (e.g. RP2350, Cortex-M33).
    Args:
        settings:       Rescaler settings defining the output format
        path2save:      Path to save the .h / .c output files
        id:             String with ID appended to the generated function name
        bitwidth_input: Integer with input total bitwidth
        define_path:    Include path written into the generated #include line
        scaling_factor: Floating with data scaling value (used if shift is None)
        zero_point:     Floating with offset to define the zero point
        is_signed_in:   Boolean if the input data is signed (None: same as the output in settings)
        shift:          Exponent of a power-of-two scale (scale = 2**shift). If given, the generated code uses
                        integer arithmetic only (int32_t if possible), otherwise a float32 division (FPU) which
                        is exact for outputs up to 24 bit
    """
    assert settings.total_bits in range(1, 33), "total_bits must be between 1 and 32"

    module_id = id.lower()
    signed_in = settings.is_signed if is_signed_in is None else is_signed_in
    use_shift = shift is not None
    qmin, qmax = _limits(settings.total_bits, settings.is_signed, settings.symmetric_range)
    zero_point_int = int(round(zero_point))

    params = {
        "datetime_created": datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
        "path2include": define_path,
        "template_name": "rescaler_template.h",
        "device_id": module_id.upper(),
        "in_type": get_embedded_datatype(bitwidth_input, signed_in),
        "out_type": get_embedded_datatype(settings.total_bits, settings.is_signed),
        "total_bits": str(settings.total_bits),
        "min_val": str(qmin),
        "max_val": str(qmax),
        "scale_val": _c_float(scaling_factor),
        "zero_point": str(zero_point_int),
    }
    if use_shift:
        params.update(_int_constants(bitwidth_input, signed_in, int(shift), zero_point_int, qmin, qmax))
    elif settings.total_bits > MAX_FLOAT_OUTPUT_BITS:
        raise ValueError(
            f"A scale that is not a power of two is calculated in float32 (24 bit mantissa), "
            f"the output has {settings.total_bits} bit. Use scale_pow2=True or at most {MAX_FLOAT_OUTPUT_BITS} bit"
        )

    template_c = _generate_adc_quant_template(use_shift=use_shift)
    generate_c_files(
        path2save=path2save,
        template_name=params["template_name"],
        file_name="rescaler",
        module_id=module_id,
        proto_file=replace_variables_with_parameters(template_c["head"], params),
        impl_file=replace_variables_with_parameters(template_c["func"], params),
        path2template=Path(design_plugin.__file__).parent / "c",
    )


def _generate_adc_quant_template(use_shift: bool = False) -> dict[str, list[str]]:
    header_template = [
        "// --- Generating ADC quantization",
        "// Copyright @ UDE-IES",
        "// Code generated on: {$datetime_created}",
        "// Params: ID = {$device_id}, in_type = {$in_type}, out_type = {$out_type}, bits = {$total_bits}",
        '#include "{$path2include}/{$template_name}"',
        "DEF_RESCALER_QUANT_PROTO({$device_id}, {$in_type}, {$out_type})",
    ]
    if use_shift:
        macro = "DEF_RESCALER_INT_IMPL({$device_id}, {$in_type}, {$out_type}, {$acc_type}, {$min_val}, {$max_val}, {$mult_val}, {$add_val}, {$shift_val})"
    else:
        macro = "DEF_RESCALER_FLOAT_IMPL({$device_id}, {$in_type}, {$out_type}, {$min_val}, {$max_val}, {$scale_val}, {$zero_point})"
    implementation_template = [
        "// --- Generating ADC quantization",
        "// Copyright @ UDE-IES",
        "// Code generated on: {$datetime_created}",
        "// Params: ID = {$device_id}, in_type = {$in_type}, out_type = {$out_type}, bits = {$total_bits}",
        '#include "{$path2include}/{$template_name}"',
        macro,
    ]
    return {"head": header_template, "func": implementation_template}
