"""Output bitwidth of the decimators with gain. One additional input bit (unsigned data fits into the signed
output) plus the bits of the gain, like the Verilog designs
"""


def output_bits_cic(bitwidth: int, ratio: int, num_stages: int) -> int:
    return bitwidth + 1 + num_stages * (ratio - 1).bit_length()


def output_bits_polyphase(bitwidth: int, ratio: int) -> int:
    """Second order (gain 4 per decimation stage), the first order has headroom"""
    return bitwidth + 1 + 2 * (ratio.bit_length() - 1)
