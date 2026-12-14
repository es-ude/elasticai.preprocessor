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
        total_bits:         Total bitwidth at output
        frac_bits:          Fraction bitwidth at output (only relevant for FxP, defines the value of one LSB)
        is_signed:          Signed data type at output
        use_uprounding:     The scaling factor is a power of two (hardware: bit shift, rounding half-up).
                            True: the next larger one is used, calibration data never clips (costs up to 50% of
                            the output range). False: the next smaller or larger one with the lower squared error
                            on the calibration data (clipping included).
        is_signed_in:       Signed data type at input (hardware design only). None: taken from the argument
                            `is_signed` of `create_design` (the data format of the pipeline at this stage).
    """

    method: RescalerTargets | str
    total_bits: int
    frac_bits: int
    is_signed: bool
    use_uprounding: bool = False
    is_signed_in: bool | None = None

    def __post_init__(self) -> None:
        if isinstance(self.method, str):
            self.method = RescalerTargets(self.method.lower())

    @property
    def lsb(self) -> float:
        return 2**-self.frac_bits if self.method == RescalerTargets.FxP else 1

    @property
    def symmetric_range(self) -> bool:
        """Signed symmetric output uses the codes [-qmax, qmax] (the most negative code is not used)"""
        return self.method == RescalerTargets.IntSym and self.is_signed


RescalerSettingsDefault = RescalerSettings(
    method=RescalerTargets.FxP, total_bits=8, frac_bits=2, is_signed=False
)


@dataclass(frozen=True)
class RescalerHwParams:
    """Integer parameters of the affine mapping, as they are used in hardware (C / Verilog)
    shift > 0:  q = clip(((x + 2**(shift-1)) >> shift) + zero_point, qmin, qmax)
    shift <= 0: q = clip((x << -shift) + zero_point, qmin, qmax)
    Attributes:
        zero_point: Offset added after scaling
        shift:      Exponent of the scale (scale = 2**shift, > 0: right shift, < 0: left shift)
        qmin:       Lowest output code (includes the symmetric range)
        qmax:       Highest output code
    """

    zero_point: int
    shift: int
    qmin: int
    qmax: int


class Rescaler(PreprocessingModule[DataTransient, DataTransient]):
    _settings: RescalerSettings
    _arith: FxpArithmetic
    _allowed_input_types = ["int"]
    # exact scaling factor of the calibration, only the power of two `2**_shift` is used for the data
    _scaling_factor: float = 1.0
    _shift: int = 0
    _zero_point: float = 0.0
    # calibration data (values, counts), only collected without up-rounding
    _histogram: tuple[np.ndarray, np.ndarray] | None = None

    def __init__(self, settings: RescalerSettings, update_params: bool = True) -> None:
        """Class for rescaling integer input data (e.g. ADC output) onto the value range of the model quantization.
        The scaling factor and the zero point are calibrated in train mode and fixed in eval mode.
        The exact scaling factor `scale` is kept, the data is scaled with its power of two `2**shift`.
            fxp:            q = clip(floor(x / 2**shift + 0.5) + zero_point, q_lo, q_hi) * 2**-frac_bits
            only-integer:   q = clip(floor(x / 2**shift + 0.5) + zero_point, q_lo, q_hi)
            hardware:       q = clip(((x + 2**(shift-1)) >> shift) + zero_point, q_lo, q_hi)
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
        """Applying custom params for rescaling (disables further calibration)
        :param scaling:     Exact scaling factor (> 0). The data is scaled with a power of two: the next larger one
                            with `use_uprounding`, otherwise the nearest one (no data to compare the errors)
        :param bias:        Zero point, used as given
        :return:            None
        """
        if not scaling > 0:
            raise ValueError(f"scaling must be positive, got {scaling}")
        exponent = math.log2(scaling)
        self._scaling_factor = scaling
        self._shift = math.ceil(exponent) if self._settings.use_uprounding else round(exponent)
        self._zero_point = bias
        self._range = None
        self._histogram = None
        self._calibrated = True
        self.eval()

    def get_hw_params(self) -> RescalerHwParams:
        """Integer parameters of the mapping for the hardware design (C / Verilog)"""
        if not self._calibrated:
            raise RuntimeError(
                "Rescaler is not calibrated, run data in train mode or call `apply_params` first"
            )
        qmin, qmax, _ = self._get_int_range_and_dtype()
        if self._settings.symmetric_range:
            qmin = -qmax
        return RescalerHwParams(
            zero_point=int(round(self._zero_point)),
            shift=self._shift,
            qmin=qmin,
            qmax=qmax,
        )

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

    def _value_and_code_range(self, xmin: float, xmax: float) -> tuple[float, float]:
        """Input range which has to be mapped onto the given output code range"""
        qmin, qmax, _ = self._get_int_range_and_dtype()
        if self._settings.method != RescalerTargets.IntSym:
            return xmax - xmin, qmax - qmin
        half_range = qmax if self._settings.is_signed else qmax - (qmax + 1) // 2
        return max(abs(xmin), abs(xmax)), half_range

    def _zero_point_for(self, scale: float, xmin: float, xmax: float) -> float:
        qmin, qmax, _ = self._get_int_range_and_dtype()
        if self._settings.method != RescalerTargets.IntSym:
            return float(round((qmin + qmax) / 2 - (xmin + xmax) / 2 / scale))
        return 0.0 if self._settings.is_signed else float((qmax + 1) // 2)

    def _squared_error(self, scale: float, xmin: float, xmax: float) -> float:
        """Error of the reconstructed calibration data (rounding and clipping)"""
        assert self._histogram is not None
        values, counts = self._histogram
        qmin, qmax, _ = self._get_int_range_and_dtype()
        if self._settings.symmetric_range:
            qmin = -qmax
        zero_point = self._zero_point_for(scale, xmin, xmax)
        codes = np.clip(np.floor(values / scale + 0.5) + zero_point, qmin, qmax)
        return float(np.sum(counts * np.square(values - (codes - zero_point) * scale)))

    def _exact_scale(self, xmin: float, xmax: float) -> float:
        value_range, code_range = self._value_and_code_range(xmin, xmax)
        return value_range / code_range if value_range > 1e-12 else 1.0

    def _select_shift(self, scale: float, xmin: float, xmax: float) -> int:
        """Exponent of the power of two which replaces the exact scale"""
        upper = math.ceil(math.log2(scale))
        if self._settings.use_uprounding or 2.0**upper == scale:
            return upper
        # `min` keeps the larger scale if both errors are equal
        return min((upper, upper - 1), key=lambda shift: self._squared_error(2.0**shift, xmin, xmax))

    def _collect(self, x: np.ndarray) -> None:
        values, counts = np.unique(x.astype(np.float64), return_counts=True)
        if self._histogram is not None:
            values = np.concatenate([self._histogram[0], values])
            counts = np.concatenate([self._histogram[1], counts])
            values, index = np.unique(values, return_inverse=True)
            counts = np.bincount(index, weights=counts)
        self._histogram = values, counts

    def _calibrate(self, x: np.ndarray) -> None:
        """Calibration in train mode: the value range (and the data without up-rounding) is accumulated over
        all calls"""
        xmin, xmax = self._get_min_max(x)
        if self._range is not None:
            xmin, xmax = min(xmin, self._range[0]), max(xmax, self._range[1])
        if not self._settings.use_uprounding:
            self._collect(x)
        self._range = (xmin, xmax)
        self._scaling_factor = self._exact_scale(xmin, xmax)
        self._shift = self._select_shift(self._scaling_factor, xmin, xmax)
        self._zero_point = self._zero_point_for(2.0**self._shift, xmin, xmax)
        self._calibrated = True

    def _check_input(self, x: np.ndarray, allow_empty: bool = False) -> None:
        if x.dtype.kind not in "iu":
            raise AttributeError("Input data must be an integer type (simulating an ADC output directly)")
        if x.size == 0 and not allow_empty:
            raise ValueError("Input data must not be empty")

    def _scale_and_round(self, x: np.ndarray) -> np.ndarray:
        scaled = x.astype(np.float64) / 2.0**self._shift
        return np.floor(scaled + 0.5) + self._zero_point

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
        """Rescaling integer input data, in train mode the data is used for calibration before
        :param x:   Numpy array with integer input data
        :return:    Numpy array with values (`fxp`) or integer codes (`int_sym`, `int_asym`)
        """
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
        """Integer model of the hardware design with the parameters of `get_hw_params`, bit-exact to C and
        Verilog. In train mode the data is used for calibration before. All methods return integer codes,
        also `fxp`.
        :param x:           Numpy array with integer codes
        :param total_bits:  Integer with total bitwidth of the input codes (up to 32 bit)
        :param is_signed:   Boolean if the input codes are signed
        :return:            Numpy array (int64) with the output codes
        """
        self._check_input(x, allow_empty=True)
        if total_bits > 32:
            raise AttributeError("The hardware model supports input data up to 32 bit")
        codes = x.astype(np.int32 if is_signed else np.uint32)
        if self._training:
            self.forward_float(codes)
        hw = self.get_hw_params()
        wide = codes.astype(np.int64)
        # same arithmetic as the Verilog block: rounding half-up, zero point added after the shift
        q = (wide + (1 << (hw.shift - 1))) >> hw.shift if hw.shift > 0 else wide << -hw.shift
        return np.clip(q + hw.zero_point, hw.qmin, hw.qmax).astype(np.int64)

    def __call__(self, x: DataTransient) -> DataTransient:
        """Rescaling the input data, quantized if it has a format (`total_bits`)
        :param x:   Input data
        :return:    Rescaled data with the output format of the settings
        """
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
    ) -> None:
        """Exporting the calibrated (fixed) affine mapping as hardware block. The module must be calibrated before.
        The input format comes from the last quantized run or `set_input_format` (`settings.is_signed_in`
        overrides the signedness), the output format comes from the settings.
        :param id:          String with ID of this hardware design
        :param target:      Target for hardware design (PC, MCU, FPGA, ASIC)
        :param path2save:   Path to the saved hardware design
        :return:            None
        """
        total_bitwidth, is_signed = self._design_input_format()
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
            zero_point=float(hw.zero_point),
            is_signed_in=is_signed_in,
            shift=hw.shift,
        )

    def _create_design_verilog(
        self, id: str, path2save: Path, bitwidth_input: int, is_signed_in: bool, hw: RescalerHwParams
    ) -> None:
        from elasticai.preprocessor_plugins.adc.utils import load_and_plugin

        params = {
            "BITWIDTH_IN": bitwidth_input,
            "IS_SIGNED_IN": int(is_signed_in),
            "BITWIDTH_OUT": self._settings.total_bits,
            "IS_SIGNED_OUT": int(self._settings.is_signed),
            "NUM_SAMPLES": 1,
            "SHIFT": hw.shift,
            "ZERO_POINT": hw.zero_point,
            "SYMMETRIC_RANGE": int(self._settings.symmetric_range),
        }
        load_and_plugin(type="rescaler", id=id, params=params, path2save=path2save)
