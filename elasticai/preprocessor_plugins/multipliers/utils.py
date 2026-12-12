from random import randint


def generate_mult_testdata(arithmetic) -> list[int]:
    """Random input values of one multiplier input for the testbenches"""
    data = [arithmetic.minimum_as_integer, arithmetic.maximum_as_integer]
    if not arithmetic.config.signed:
        data.extend(
            [randint(a=0, b=arithmetic.maximum_as_integer) for _ in range(4 * arithmetic.total_bits)]
        )
    else:
        for _ in range(4):
            if randint(0, 1) == 0:
                data.extend(
                    [randint(a=arithmetic.minimum_as_integer, b=-1) for _ in range(arithmetic.total_bits)]
                )
            else:
                data.extend(
                    [randint(a=0, b=arithmetic.maximum_as_integer) for _ in range(arithmetic.total_bits)]
                )
    return data
