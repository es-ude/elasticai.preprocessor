import math
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import numpy as np

from elasticai.preprocessor._basics import DataTransient, PreprocessingModule
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.sequential import BuildPlatformTargets


class RescalerTargets(Enum):
    FxP = "fxp"
    IntSym = "int_sym"
    IntAsym = "int_asym"


@dataclass
class RescalerSettings:
    """Dataclass for defining the processing module to redefine data samples of the input data stream
    Attributes:
        method:             Output rescaling method: RescalerTargets or string -> ["fxp", "int_sym", "int_asym"]
        scale_safe:         Safety margin on the value range (>= 1.0). Values > 1.0 leave headroom, so unseen data
                            clips less often when fixed parameters are used (costs resolution).
        total_bits:         Total bitwidth at output
        frac_bits:          Fraction bitwidth at output (only relevant for FxP, defines the value of one LSB)
        is_signed:          Signed data type at output
        scale_pow2:         Scaling factor is rounded up to a power of two, so hardware only needs a shift
                            (rounding is then half-up: (x + (1 << (s-1))) >> s). Costs up to 50% of the output range.
        is_signed_in:       Signed data type at input (hardware design only). None: taken from the argument
                            `is_signed` of `create_design` (the data format of the pipeline at this stage).
        scale_mult_bits:    Bitwidth of the integer multiplier if the scale is NOT a power of two
                            (hardware: q = round(x * mult / 2**mult_shift) + zero_point)
    """

    method: RescalerTargets | str
    scale_safe: float
    total_bits: int
    frac_bits: int
    is_signed: bool
    scale_pow2: bool = False
    is_signed_in: bool | None = None
    scale_mult_bits: int = 16

    def __post_init__(self) -> None:
        if isinstance(self.method, str):
            self.method = RescalerTargets(self.method.lower())
        if self.scale_mult_bits < 2:
            raise ValueError("scale_mult_bits must be >= 2")

    @property
    def lsb(self) -> float:
        return 2**-self.frac_bits if self.method == RescalerTargets.FxP else 1

    @property
    def symmetric_range(self) -> bool:
        """Signed symmetric output uses the codes [-qmax, qmax] (the most negative code is not used)"""
        return self.method == RescalerTargets.IntSym and self.is_signed


RescalerSettingsDefault = RescalerSettings(
    method=RescalerTargets.FxP, scale_safe=1.0, total_bits=8, frac_bits=2, is_signed=False
)


@dataclass(frozen=True)
class RescalerHwParams:
    """Integer parameters of the affine mapping, as they are used in hardware (C / Verilog)
    q = clip(round(x * mult / 2**mult_shift) + zero_point, qmin, qmax)
    Attributes:
        zero_point: Offset added after scaling
        mult:       Integer multiplier (1 or 2**-shift if the scale is a power of two)
        mult_shift: Right shift after multiplication (0 for a left shift)
        shift:      Exponent of the scale (scale = 2**shift, > 0: right shift, < 0: left shift),
                    None if the scale is not a power of two
        qmin:       Lowest output code (includes the symmetric range)
        qmax:       Highest output code
    """

    zero_point: int
    mult: int
    mult_shift: int
    shift: int | None
    qmin: int
    qmax: int


class Rescaler(PreprocessingModule[DataTransient, DataTransient]):
    """Maps integer input data (e.g. ADC output) onto the value range of the model quantization.

    All methods share one affine mapping with stored parameters:
        q = clip(round(x / scale) + zero_point, q_lo, q_hi)

    The methods differ only in the calibration (how scale and zero_point are derived from the data):
        fxp:      xmin -> qmin, xmax -> qmax, centered (uses the full range of the Q-format).
        int_asym: same calibration as fxp, always returns the integer code.
        int_sym:  zero_point fixed (0 for signed, mid-range for unsigned), scale from max(|xmin|, |xmax|).

    With scale_pow2 the scale is a power of two (scale = 2**shift), the mapping becomes a bit shift.

    Workflow like in PyTorch (calibration in Python, fixed affine mapping in hardware):
        dut = Rescaler(settings)    train mode: `forward_float` accumulates the value range of all calls (min of the
                                    minima, max of the maxima) and determines scale / zero_point from it
        dut(x_calib)                calibration (can be repeated for several batches / channels)
        dut.eval()                  eval mode: parameters are fixed, `forward_float` does not adapt to the data anymore
        dut(x)                      applies the fixed mapping
        dut.create_design(...)      exports exactly this mapping
    `apply_params(scale, zero_point)` sets the parameters directly and switches to eval mode.
    In train mode the data of a call is mapped with the range accumulated so far, so only the output after
    `eval()` is consistent for all data.
    """

    _settings: RescalerSettings
    _arith: FxpArithmetic
    _allowed_input_types = ["int"]
    _scaling_factor: float = 1.0
    _zero_point: float = 0.0

    def __init__(self, settings: RescalerSettings, update_params: bool = True) -> None:
        """Class for resampling transient input data to model desired data stream output (digital only)
        :param settings:        Settings for defining the properties of the data rescaling method
        :param update_params:   Boolean with the initial mode: updating the scaling and bias params (true, train mode)
                                or fixed params (false, eval mode)
        :return:                None
        """
        super().__init__()
        self._settings = replace(settings)
        self._training = update_params
        self._calibrated = False
        self._range: tuple[float, float] | None = None
        self._arith = FxpArithmetic(
            FxpParams(
                total_bits=self._settings.total_bits,
                frac_bits=self._settings.frac_bits if self._settings.method == RescalerTargets.FxP else 0,
                signed=self._settings.is_signed,
            )
        )

    def apply_params(self, scaling: float, bias: float) -> None:
        """Applying custom params for rescaling (disables further calibration)"""
        if self._settings.scale_pow2 and not self._is_pow2(scaling):
            raise ValueError(f"scaling must be a power of two if scale_pow2 is set, got {scaling}")
        self._scaling_factor = scaling
        self._zero_point = bias
        self._range = None
        self._calibrated = True
        self.eval()

    def reset_calibration(self) -> "Rescaler":
        """Dropping the calibration (accumulated value range, scaling factor and zero point)"""
        self._range = None
        self._calibrated = False
        self._scaling_factor = 1.0
        self._zero_point = 0.0
        return self

    @property
    def calibrated(self) -> bool:
        """True if scaling factor and zero point were determined (`forward_float` in train mode or `apply_params`)"""
        return self._calibrated

    @property
    def scaling_factor(self) -> float:
        return self._scaling_factor

    @property
    def zero_point(self) -> float:
        return self._zero_point

    @property
    def shift(self) -> int:
        """Exponent of the scaling factor (scale = 2**shift): > 0 shifts right, < 0 shifts left"""
        if not self._is_pow2(self._scaling_factor):
            raise ValueError("shift is only defined for a scaling factor that is a power of two")
        return int(round(math.log2(self._scaling_factor)))

    @staticmethod
    def _is_pow2(value: float) -> bool:
        return value > 0 and math.frexp(value)[0] == 0.5

    def get_hw_params(self) -> RescalerHwParams:
        """Integer parameters of the mapping for the hardware design (C / Verilog)"""
        if not self._calibrated:
            raise RuntimeError(
                "Rescaler is not calibrated, run data in train mode or call `apply_params` first"
            )
        qmin, qmax, _ = self._get_int_range_and_dtype()
        if self._settings.symmetric_range:
            qmin = -qmax
        if self._settings.scale_pow2:
            shift = self.shift
            mult, mult_shift = (1, shift) if shift > 0 else (2**-shift, 0)
        else:
            shift = None
            mult, mult_shift = self._dyadic_inverse(self._scaling_factor, self._settings.scale_mult_bits)
        return RescalerHwParams(
            zero_point=int(round(self._zero_point)),
            mult=mult,
            mult_shift=mult_shift,
            shift=shift,
            qmin=qmin,
            qmax=qmax,
        )

    @staticmethod
    def _dyadic_inverse(scale: float, mult_bits: int) -> tuple[int, int]:
        inverse = 1.0 / scale
        mult_shift = max(mult_bits - 1 - math.floor(math.log2(inverse)), 0)
        mult = max(int(round(inverse * 2**mult_shift)), 1)
        while mult % 2 == 0 and mult_shift > 0:
            mult, mult_shift = mult // 2, mult_shift - 1
        return mult, mult_shift

    def forward_hw(self, x: np.ndarray) -> np.ndarray:
        self._check_input(x, allow_empty=True)
        if x.dtype.itemsize > 4:
            raise AttributeError("The hardware model supports input data up to 32 bit")
        hw = self.get_hw_params()
        prod = x.astype(np.int64) * hw.mult
        # same arithmetic as the Verilog block: rounding half-up, zero point added after the shift
        q = (prod + (1 << (hw.mult_shift - 1))) >> hw.mult_shift if hw.mult_shift > 0 else prod
        _, _, dtype = self._get_int_range_and_dtype()
        return np.clip(q + hw.zero_point, hw.qmin, hw.qmax).astype(dtype)

    def _get_int_range_and_dtype(self) -> tuple[int, int, np.dtype]:
        total_bits = self._settings.total_bits
        qmin = int(self._arith.minimum_as_integer)
        qmax = int(self._arith.maximum_as_integer)
        for bits in (8, 16, 32, 64):
            if total_bits <= bits:
                prefix = "int" if self._settings.is_signed else "uint"
                return qmin, qmax, np.dtype(f"{prefix}{bits}")
        raise AttributeError(f"Unknown datatype for total_bits = {total_bits}")

    @staticmethod
    def _get_min_max(x: np.ndarray) -> tuple[float, float]:
        return float(np.min(x)), float(np.max(x))

    def _safe_scale(self, value_range: float, code_range: float) -> float:
        if value_range <= 1e-12:
            return 1.0
        scale = value_range / code_range * self._settings.scale_safe
        if self._settings.scale_pow2:
            scale = 2.0 ** math.ceil(math.log2(scale))
        return scale

    def _calibrate_affine(self, xmin: float, xmax: float) -> tuple[float, float]:
        qmin, qmax, _ = self._get_int_range_and_dtype()
        scale = self._safe_scale(xmax - xmin, qmax - qmin)
        zero_point = round((qmin + qmax) / 2 - (xmin + xmax) / 2 / scale)
        return scale, float(zero_point)

    def _calibrate_sym(self, xmin: float, xmax: float) -> tuple[float, float]:
        _, qmax, _ = self._get_int_range_and_dtype()
        max_abs = max(abs(xmin), abs(xmax))

        if self._settings.is_signed:
            zero_point = 0
            half_range = qmax
        else:
            zero_point = (qmax + 1) // 2
            half_range = qmax - zero_point
        return self._safe_scale(max_abs, half_range), float(zero_point)

    def _set_range(self, xmin: float, xmax: float) -> None:
        self._range = (xmin, xmax)
        if self._settings.method == RescalerTargets.IntSym:
            self._scaling_factor, self._zero_point = self._calibrate_sym(xmin, xmax)
        else:
            self._scaling_factor, self._zero_point = self._calibrate_affine(xmin, xmax)
        self._calibrated = True

    def _calibrate(self, x: np.ndarray) -> None:
        """Calibration in train mode: the value range is accumulated over all calls"""
        xmin, xmax = self._get_min_max(x)
        if self._range is not None:
            xmin, xmax = min(xmin, self._range[0]), max(xmax, self._range[1])
        self._set_range(xmin, xmax)

    def _check_input(self, x: np.ndarray, allow_empty: bool = False) -> None:
        if x.dtype.kind not in "iu":
            raise AttributeError("Input data must be an integer type (simulating an ADC output directly)")
        if x.size == 0 and not allow_empty:
            raise ValueError("Input data must not be empty")

    def _scale_and_round(self, x: np.ndarray) -> np.ndarray:
        scaled = x.astype(np.float64) / self._scaling_factor
        rounded = np.floor(scaled + 0.5) if self._settings.scale_pow2 else np.round(scaled)
        return rounded + self._zero_point

    def _check_calibrated(self) -> None:
        if not self._training and not self._calibrated:
            raise RuntimeError(
                "Rescaler is in eval mode but not calibrated, "
                "run data in train mode or call `apply_params` first"
            )

    def _forward_fxp(self, x: np.ndarray) -> np.ndarray:
        if self._training:
            self._calibrate(x)
        qmin, qmax, _ = self._get_int_range_and_dtype()
        q = np.clip(self._scale_and_round(x), qmin, qmax)
        return (q * self._settings.lsb).astype(np.float32)

    def _forward_int_sym(self, x: np.ndarray) -> np.ndarray:
        if self._training:
            self._calibrate(x)
        qmin, qmax, dtype = self._get_int_range_and_dtype()
        if self._settings.symmetric_range:
            qmin = -qmax
        return np.clip(self._scale_and_round(x), qmin, qmax).astype(dtype)

    def _forward_int_asym(self, x: np.ndarray) -> np.ndarray:
        if self._training:
            self._calibrate(x)
        qmin, qmax, dtype = self._get_int_range_and_dtype()
        return np.clip(self._scale_and_round(x), qmin, qmax).astype(dtype)

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        if x.dtype.kind not in "iu":
            raise AttributeError("Input data must be an integer type (simulating an ADC output directly)")
        self._check_calibrated()

        match self._settings.method:
            case RescalerTargets.FxP:
                return self._forward_fxp(x)
            case RescalerTargets.IntSym:
                return self._forward_int_sym(x)
            case RescalerTargets.IntAsym:
                return self._forward_int_asym(x)
            case _:
                raise AttributeError(f"Unknown rescaling method: {self._settings.method}")

    def _output_format(self, total_bits: int, is_signed: bool) -> tuple[int | None, bool]:
        """The output format is defined by the settings, not by the input"""
        return self._settings.total_bits, self._settings.is_signed

    def forward_quant(self, x: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
        """Bit-exact to the hardware (`forward_hw`), in train mode the data is used for calibration before.
        All methods return integer codes, also `fxp`.
        """
        codes = x.astype(np.int32 if is_signed else np.uint32)
        if self.training:
            self.forward_float(codes)
        return self.forward_hw(codes).astype(np.int64)

    def __call__(self, x: DataTransient) -> DataTransient:
        data, total_bits, is_signed = self._process(x)
        if x.total_bits is None and data.dtype.kind in "iu":
            total_bits, is_signed = self._settings.total_bits, self._settings.is_signed
        return DataTransient(
            data=data, sampling_rate=x.sampling_rate, total_bits=total_bits, is_signed=is_signed
        )

    def create_design(
        self,
        id: str,
        target: str,
        path2save: Path,
        total_bitwidth: int | None = None,
        frac_bitwidth: int = 0,
        is_signed: bool | None = None,
    ) -> None:
        """Exporting the calibrated (fixed) affine mapping as hardware block.
        `total_bitwidth` and `is_signed` describe the INPUT data of the block (`settings.is_signed_in` overrides
        `is_signed`), the output format comes from the settings. The module must be calibrated before.
        """
        total_bitwidth, is_signed = self._design_input_format(total_bitwidth, is_signed)
        if isinstance(target, str):
            target0 = BuildPlatformTargets(target.lower())
        else:
            target0 = target
        hw = self.get_hw_params()
        signed_in = self._settings.is_signed_in if self._settings.is_signed_in is not None else is_signed
        if target0 in [BuildPlatformTargets.Workstation, BuildPlatformTargets.MCU]:
            self._create_design_c(
                id=id,
                path2save=path2save,
                define_path="src",
                bitwidth_input=total_bitwidth,
                is_signed_in=signed_in,
                hw=hw,
            )
        else:
            self._create_design_verilog(
                id=id, path2save=path2save, bitwidth_input=total_bitwidth, is_signed_in=signed_in, hw=hw
            )

    def _create_design_c(
        self,
        id: str,
        path2save: Path,
        bitwidth_input: int,
        is_signed_in: bool,
        hw: RescalerHwParams,
        define_path: str = "src",
    ) -> None:
        from elasticai.preprocessor_plugins.adc.src import c_compile

        c_compile.build_rescaler(
            id=id,
            define_path=define_path,
            settings=self._settings,
            path2save=path2save,
            bitwidth_input=bitwidth_input,
            scaling_factor=self._scaling_factor,
            zero_point=float(hw.zero_point),
            is_signed_in=is_signed_in,
            shift=hw.shift,
        )

    def _create_design_verilog(
        self, id: str, path2save: Path, bitwidth_input: int, is_signed_in: bool, hw: RescalerHwParams
    ) -> None:
        from elasticai.preprocessor_plugins.adc.utils import load_and_plugin

        vtype = "rescaler"
        params = {
            "BITWIDTH_IN": bitwidth_input,
            "IS_SIGNED_IN": int(is_signed_in),
            "BITWIDTH_OUT": self._settings.total_bits,
            "IS_SIGNED_OUT": int(self._settings.is_signed),
            "NUM_SAMPLES": 1,
            "ZERO_POINT": hw.zero_point,
            "SYMMETRIC_RANGE": int(self._settings.symmetric_range),
        }

        if self._settings.scale_pow2:
            vtype += "_pow2"
            params["SHIFT"] = hw.shift
        else:
            if not 0 < hw.mult < 2**31:
                raise ValueError(
                    "The scale cannot be realized in the Verilog block (multiplier out of range)"
                )
            vtype += "_mult"
            params["SCALE_MULT"] = hw.mult
            params["SCALE_SHIFT"] = hw.mult_shift
        load_and_plugin(type=vtype, id=id, params=params, path2save=path2save)
