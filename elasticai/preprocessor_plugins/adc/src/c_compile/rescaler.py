from datetime import datetime
from pathlib import Path

import elasticai.preprocessor_plugins.adc as design_plugin
from elasticai.preprocessor.adc import RescalerSettings
from elasticai.preprocessor.translation.ir2c import (
    generate_c_files,
    get_embedded_datatype,
    replace_variables_with_parameters,
)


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
    zero_point: float = 0.0,
    is_signed_in: bool | None = None,
    shift: int = 0,
) -> None:
    """Generate C files for rescaling the data stream (integer input → integer output, streaming interface).
    Integer arithmetic only (int32_t if possible), written for a 32-bit MCU (e.g. RP2350).
    Args:
        settings:       Rescaler settings defining the output format
        path2save:      Path to save the .h / .c output files
        id:             String with ID appended to the generated function name
        bitwidth_input: Integer with input total bitwidth
        define_path:    Include path written into the generated #include line
        zero_point:     Floating with offset to define the zero point
        is_signed_in:   Boolean if the input data is signed (None: same as the output in settings)
        shift:          Exponent of the power-of-two scale (scale = 2**shift)
    """
    assert settings.total_bits in range(1, 33), "total_bits must be between 1 and 32"

    module_id = id.lower()
    signed_in = settings.is_signed if is_signed_in is None else is_signed_in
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
        **_int_constants(bitwidth_input, signed_in, int(shift), zero_point_int, qmin, qmax),
    }
    template_c = _generate_adc_quant_template()
    generate_c_files(
        path2save=path2save,
        template_name=params["template_name"],
        file_name="rescaler",
        module_id=module_id,
        proto_file=replace_variables_with_parameters(template_c["head"], params),
        impl_file=replace_variables_with_parameters(template_c["func"], params),
        path2template=Path(design_plugin.__file__).parent / "c",
    )


def _generate_adc_quant_template() -> dict[str, list[str]]:
    header_template = [
        "// --- Generating ADC quantization",
        "// Copyright @ UDE-IES",
        "// Code generated on: {$datetime_created}",
        "// Params: ID = {$device_id}, in_type = {$in_type}, out_type = {$out_type}, bits = {$total_bits}",
        '#include "{$path2include}/{$template_name}"',
        "DEF_RESCALER_QUANT_PROTO({$device_id}, {$in_type}, {$out_type})",
    ]
    implementation_template = [
        "// --- Generating ADC quantization",
        "// Copyright @ UDE-IES",
        "// Code generated on: {$datetime_created}",
        "// Params: ID = {$device_id}, in_type = {$in_type}, out_type = {$out_type}, bits = {$total_bits}",
        '#include "{$path2include}/{$template_name}"',
        "DEF_RESCALER_INT_IMPL({$device_id}, {$in_type}, {$out_type}, {$acc_type}, {$min_val}, {$max_val}, {$mult_val}, {$add_val}, {$shift_val})",
    ]
    return {"head": header_template, "func": implementation_template}
