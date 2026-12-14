import pytest
from hypothesis import given, settings, strategies

from elasticai.preprocessor.arithmetic.fxp_converter import FxpConverter, FxpParams


@pytest.mark.parametrize(
    "total_bits, frac_bits, number, check",
    [
        (2, 0, 1, "2'b01"),
        (2, 1, -1, "2'b11"),
        (4, 2, 1, "4'b0001"),
        (4, 2, -1, "4'b1111"),
        (4, 2, -3, "4'b1101"),
        (8, 4, 103, "8'b01100111"),
        (8, 6, -7, "8'b11111001"),
    ],
)
def test_convert_integer_to_binary_verilog(total_bits: int, frac_bits: int, number: int, check: str):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).integer_to_binary_string_verilog(number)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, numbers, check",
    [
        (2, 0, [1, -1], "{2'b01, 2'b11}"),
        (4, 2, [-7, -4, -1, 2, 5], "{4'b1001, 4'b1100, 4'b1111, 4'b0010, 4'b0101}"),
    ],
)
def test_convert_integer_to_binary_array_verilog(
    total_bits: int, frac_bits: int, numbers: list[int], check: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).integer_to_binary_string_array_verilog(numbers)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, number, check",
    [
        (2, 0, 1, "2'd1"),
        (2, 1, -1, "2'd3"),
        (4, 2, 1, "4'd1"),
        (4, 2, -1, "4'd15"),
        (4, 2, -3, "4'd13"),
        (8, 4, -101, "8'd155"),
        (8, 4, 35, "8'd35"),
    ],
)
def test_convert_integer_to_decimal_verilog(total_bits: int, frac_bits: int, number: int, check: str):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).integer_to_decimal_string_verilog(number)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, numbers, check",
    [
        (2, 0, [1, -1], "{2'd1, 2'd3}"),
        (4, 2, [-7, -4, -1, 2, 5], "{4'd9, 4'd12, 4'd15, 4'd2, 4'd5}"),
    ],
)
def test_convert_integer_to_decimal_array_verilog(
    total_bits: int, frac_bits: int, numbers: list[int], check: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).integer_to_decimal_string_array_verilog(numbers)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, number, check",
    [
        (2, 0, 1, "2'h1"),
        (2, 1, -1, "2'h3"),
        (4, 2, 1, "4'h1"),
        (4, 2, -1, "4'hF"),
        (4, 2, -3, "4'hD"),
        (8, 4, -101, "8'h9B"),
        (8, 4, 35, "8'h23"),
    ],
)
def test_convert_integer_to_hex_verilog(total_bits: int, frac_bits: int, number: int, check: str):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).integer_to_hex_string_verilog(number)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, numbers, check",
    [
        (2, 0, [1, -1], "{2'h1, 2'h3}"),
        (4, 2, [-7, -4, -1, 2, 5], "{4'h9, 4'hC, 4'hF, 4'h2, 4'h5}"),
    ],
)
def test_convert_integer_to_hex_array_verilog(
    total_bits: int, frac_bits: int, numbers: list[int], check: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).integer_to_hex_string_array_verilog(numbers)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, number, check",
    [
        (2, 0, 1, "2'b01"),
        (2, 1, -0.5, "2'b11"),
        (4, 2, 0.25, "4'b0001"),
        (4, 2, -0.25, "4'b1111"),
        (4, 2, -0.75, "4'b1101"),
        (8, 4, 1.75, "8'b00011100"),
        (8, 6, -0.4345, "8'b11100100"),
    ],
)
def test_convert_rational_to_binary_verilog(total_bits: int, frac_bits: int, number: int, check: str):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).rational_to_binary_string_verilog(number)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, numbers, check",
    [
        (2, 0, [1.0, -1.0], "{2'b01, 2'b11}"),
        (
            4,
            2,
            [-1.75, -1.0, -0.25, 0.5, 1.25],
            "{4'b1001, 4'b1100, 4'b1111, 4'b0010, 4'b0101}",
        ),
    ],
)
def test_convert_rational_to_binary_array_verilog(
    total_bits: int, frac_bits: int, numbers: list[float], check: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).rational_to_binary_string_array_verilog(numbers)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, number, check",
    [
        (2, 0, 1, "2'd1"),
        (2, 1, -0.5, "2'd3"),
        (4, 2, 0.25, "4'd1"),
        (4, 2, -0.25, "4'd15"),
        (4, 2, -0.75, "4'd13"),
        (8, 4, 1.75, "8'd28"),
        (8, 6, -0.4345, "8'd228"),
    ],
)
def test_convert_rational_to_decimal_verilog(total_bits: int, frac_bits: int, number: float, check: str):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).rational_to_decimal_string_verilog(number)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, numbers, check",
    [
        (2, 0, [1.0, -1.0], "{2'd1, 2'd3}"),
        (4, 2, [-1.75, -1.0, -0.25, 0.5, 1.25], "{4'd9, 4'd12, 4'd15, 4'd2, 4'd5}"),
    ],
)
def test_convert_rational_to_decimal_array_verilog(
    total_bits: int, frac_bits: int, numbers: list[float], check: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).rational_to_decimal_string_array_verilog(numbers)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, number, check",
    [
        (2, 0, 1, "2'h1"),
        (2, 1, -0.5, "2'h3"),
        (4, 2, 0.25, "4'h1"),
        (4, 2, -0.25, "4'hF"),
        (4, 2, -0.75, "4'hD"),
        (8, 4, 1.75, "8'h1C"),
        (8, 6, -0.4345, "8'hE4"),
    ],
)
def test_convert_rational_to_hex_verilog(total_bits: int, frac_bits: int, number: float, check: str):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).rational_to_hex_string_verilog(number)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, numbers, check",
    [
        (2, 0, [1.0, -1.0], "{2'h1, 2'h3}"),
        (4, 2, [-1.75, -1.0, -0.25, 0.5, 1.25], "{4'h9, 4'hC, 4'hF, 4'h2, 4'h5}"),
    ],
)
def test_convert_rational_to_hex_array_verilog(
    total_bits: int, frac_bits: int, numbers: list[float], check: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits)
    ).rational_to_hex_string_array_verilog(numbers)
    assert rslt == check


@pytest.mark.parametrize(
    "total_bits, frac_bits, signed, number, expected",
    [
        (2, 0, True, "01", 1),
        (2, 0, False, "11", 3),
        (2, 1, True, "10", -2),
        (4, 2, True, "0100", 4),
        (4, 2, True, "1100", -4),
        (4, 0, True, "1100", -4),
        (4, 0, False, "1100", 12),
        (4, 2, True, "1101", -3),
        (8, 4, True, "10110110", -74),
        (8, 0, True, "'b10110110", -74),
        (8, 0, True, "8'b10110110", -74),
        (8, 4, True, "00100110", 38),
        (2, 1, False, "11", 3),
        (2, 0, True, "10", -2),
    ],
)
def test_convert_binary_to_integer(
    total_bits: int, frac_bits: int, signed: bool, number: str, expected: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=signed)
    ).binary_to_integer(number)
    assert rslt == expected


@pytest.mark.parametrize(
    "total_bits, frac_bits, signed, number, expected",
    [
        (2, 0, True, "01", 1.0),
        (2, 0, False, "11", 3.0),
        (2, 1, True, "10", -1.0),
        (4, 2, True, "0100", 1.0),
        (4, 2, True, "4'b0100", 1.0),
        (4, 2, True, "1100", -1.0),
        (4, 2, True, "1101", -0.75),
        (4, 2, True, "4'b1101", -0.75),
        (8, 4, True, "10110110", -4.625),
        (8, 4, True, "00100110", 2.375),
        (8, 4, True, "8'b00100110", 2.375),
    ],
)
def test_convert_binary_to_float(
    total_bits: int, frac_bits: int, signed: bool, number: str, expected: str
):
    rslt = FxpConverter(
        FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=signed)
    ).binary_to_rational(number)
    assert rslt == expected


@pytest.mark.parametrize("total_bits", [4, 8, 16])
@pytest.mark.parametrize("frac_bits", [0, 1, 2, 3])
@pytest.mark.parametrize("is_signed", [False, True])
@given(data=strategies.data())
@settings(max_examples=8)
def test_convert_binary_string_to_rational_back(
    total_bits: int, frac_bits: int, is_signed: bool, data: strategies.DataObject
):
    config = FxpConverter(FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=is_signed))
    val0 = data.draw(
        strategies.integers(
            min_value=config._config.minimum_as_integer,
            max_value=config._config.maximum_as_integer,
        )
    )
    val = val0 * config._config.minimum_step_as_rational
    bin_verilog_out = config.rational_to_binary_string_verilog(val)
    val_verilog_out = config.binary_to_rational(bin_verilog_out)
    assert val == val_verilog_out


@pytest.mark.parametrize("total_bits", [4, 8, 16])
@pytest.mark.parametrize("frac_bits", [0, 1, 2, 3])
@pytest.mark.parametrize("is_signed", [False, True])
@given(data=strategies.data())
@settings(max_examples=8)
def test_convert_binary_string_to_integer_back(
    total_bits: int, frac_bits: int, is_signed: bool, data: strategies.DataObject
):
    params = FxpParams(total_bits, frac_bits=frac_bits, signed=is_signed)
    config = FxpConverter(FxpParams(total_bits=total_bits, frac_bits=frac_bits, signed=is_signed))
    val = data.draw(
        strategies.integers(min_value=params.minimum_as_integer, max_value=params.maximum_as_integer)
    )
    bin_verilog_out = config.integer_to_binary_string_verilog(val)
    val_verilog_out = config.binary_to_integer(bin_verilog_out)
    assert val == val_verilog_out
