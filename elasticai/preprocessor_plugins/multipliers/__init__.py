from .src.mult_dsp_signed import mult_dsp_signed as mult_dsp_signed
from .src.mult_lut_signed import mult_lut_signed as mult_lut_signed

# half and full adder are used by the LUT based multipliers
STATIC_FILES = ("adder_half.v", "adder_full.v")
