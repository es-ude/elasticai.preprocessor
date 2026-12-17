from dataclasses import dataclass
from enum import Enum
from logging import Logger, getLogger
from pathlib import Path

import numpy as np

import elasticai.preprocessor_plugins.thresholding.utils as hw_utils
from elasticai.preprocessor._basics import (
    DataTransient,
    PreprocessingModule,
    reinterpret_as_signed,
    wrap_codes,
)
from elasticai.preprocessor_plugins.thresholding.src import c_compile


class ThresholdTargets(Enum):
    Constant = "constant"
    AbsoluteMean = "median_abs"
    MedianAbsoluteDeviation = "mad"
    MovingAverage = "mavg"
    MovingAverageAbsolute = "mavg_abs"
    RmsNorm = "rms_norm"
    RmsBlackrock = "rms_black"
    Welford = "welford"


@dataclass
class ThresholdSettings:
    """Dataclass for defining the funcs for determining properties to calculate thresholding
    Attributes:
        method:         Applied method for thresholding from TargetsThreshold
        sampling_rate:  Sampling rate of the transient signal [Hz]
        window_sec:     Window length in sec [Only applied in moving methods]
        thr_val:        Value for the constant threshold value (only for TargetsThreshold.Constant)
        do_quant:       Boolean for performing quantized operations
    """

    method: ThresholdTargets
    sampling_rate: float
    window_sec: float
    thr_val: float | int
    do_quant: bool

    @property
    def window_length(self) -> int:
        """Returning an integer with total number of samples for building the window sequence"""
        assert self.window_sec > 0, "Window length must be greater than zero"
        return int(abs(self.window_sec * self.sampling_rate))


DefaultThresholdSettings = ThresholdSettings(
    method=ThresholdTargets.Constant,
    sampling_rate=1000.0,
    window_sec=10e-3,
    thr_val=0.1,
    do_quant=False,
)


class Thresholding(PreprocessingModule[DataTransient, DataTransient]):
    # constant threshold of the hardware design, None: not calculated yet
    _val_thr: float | None = None

    def __init__(self, settings: ThresholdSettings) -> None:
        """Class for calculating the thresholding values based on the transient input signal
        :param settings:    Class SettingsThreshold for configuring the properties
        :return:            None
        """
        super().__init__()
        self._logger: Logger = getLogger(__name__)
        self._settings: ThresholdSettings = settings
        if isinstance(settings.method, str):
            self._settings.method = ThresholdTargets(settings.method.lower())

        self._map_hardware = {
            ThresholdTargets.Constant: "const",
            ThresholdTargets.AbsoluteMean: "const",
            ThresholdTargets.MedianAbsoluteDeviation: "const",
            ThresholdTargets.MovingAverage: "mov_avg_norm",
            ThresholdTargets.MovingAverageAbsolute: "mov_avg_abs_norm",
            ThresholdTargets.RmsNorm: "const",
            ThresholdTargets.RmsBlackrock: "const",
            ThresholdTargets.Welford: "welford",
        }

    def _map_method_to_hardware(self) -> str:
        if self._settings.method not in list(self._map_hardware.keys()):
            raise ValueError(f"Method '{self._settings.method}' in hardware generation is not supported.")
        return self._map_hardware[self._settings.method]

    @staticmethod
    def _is_power_of_two(M: int) -> bool:
        return M > 0 and (M & (M - 1)) == 0

    def create_design(
        self,
        id: str,
        target: str,
        path2save: Path,
    ) -> None:
        total_bitwidth, is_signed = self._design_input_format()
        supported_targets = ["mcu", "pc", "fpga"]
        if target.lower() not in supported_targets:
            raise ValueError(f"Target {target} is not supported: only {supported_targets}")

        if target.lower() in ["mcu", "pc"]:
            self._create_design_c(
                id=id,
                bitwidth=total_bitwidth,
                signed=is_signed,
                path2save=path2save,
            )
        else:
            self._create_design_verilog(
                id=id,
                bitwidth=total_bitwidth,
                path2save=path2save,
            )

    def _design_threshold(self) -> int:
        """Constant threshold of the design: rounded half away from zero like in `forward_quant`, 0 if unknown"""
        if self._val_thr is None:
            return 0
        return int(np.sign(self._val_thr) * np.floor(np.abs(self._val_thr) + 0.5))

    def _create_design_c(
        self,
        id: str,
        bitwidth: int,
        signed: bool,
        path2save: Path,
    ) -> None:
        method_type = self._map_method_to_hardware()
        match method_type:
            case "welford":
                c_compile.build_thresholding_welford(
                    bitwidth=bitwidth,
                    signed=signed,
                    path2save=path2save,
                    thresholding_id=id,
                    define_path=".",
                )
            case "mov_avg_norm":
                if self._is_power_of_two(self._settings.window_length):
                    c_compile.build_thresholding_mavg_pow2(
                        log_size=int(np.log2(self._settings.window_length)),
                        window_size=self._settings.window_length,
                        bitwidth=bitwidth,
                        signed=signed,
                        path2save=path2save,
                        thresholding_id=id,
                        define_path=".",
                    )
                else:
                    c_compile.build_thresholding_mavg(
                        window_size=self._settings.window_length,
                        bitwidth=bitwidth,
                        signed=signed,
                        path2save=path2save,
                        thresholding_id=id,
                        define_path=".",
                    )
            case "mov_avg_abs_norm":
                if self._is_power_of_two(self._settings.window_length):
                    c_compile.build_thresholding_mavg_pow2_abs(
                        log_size=int(np.log2(self._settings.window_length)),
                        window_size=self._settings.window_length,
                        bitwidth=bitwidth,
                        signed=signed,
                        path2save=path2save,
                        thresholding_id=id,
                        define_path=".",
                    )
                else:
                    c_compile.build_thresholding_mavg_abs(
                        window_size=self._settings.window_length,
                        bitwidth=bitwidth,
                        signed=signed,
                        path2save=path2save,
                        thresholding_id=id,
                        define_path=".",
                    )
            case _:
                c_compile.build_thresholding_const(
                    threshold=self._design_threshold(),
                    bitwidth=bitwidth,
                    signed=signed,
                    path2save=path2save,
                    thresholding_id=id,
                    define_path=".",
                )

    def _create_design_verilog(
        self,
        id: str,
        bitwidth: int,
        path2save: Path,
    ) -> None:

        module_type = self._map_method_to_hardware()
        params = {
            "type": module_type,
            "id": id,
            "params": {
                "BITWIDTH": bitwidth,
            },
        }
        match self._settings.method:
            case (
                ThresholdTargets.Constant
                | ThresholdTargets.AbsoluteMean
                | ThresholdTargets.MedianAbsoluteDeviation
                | ThresholdTargets.RmsNorm
                | ThresholdTargets.RmsBlackrock
            ):
                # these methods become the constant of the last quantized run
                params["params"].update({"CONST_THR": self._design_threshold()})
            case ThresholdTargets.MovingAverage:
                if self._is_power_of_two(self._settings.window_length):
                    params["type"] = "mov_avg_pow2"
                else:
                    params["type"] = "mov_avg_norm"
                params["params"].update({"LENGTH": self._settings.window_length})
            case ThresholdTargets.MovingAverageAbsolute:
                if self._is_power_of_two(self._settings.window_length):
                    params["type"] = "mov_avg_abs_pow2"
                else:
                    params["type"] = "mov_avg_abs_norm"
                params["params"].update({"LENGTH": self._settings.window_length})
            case _:
                raise NotImplementedError(
                    f"Threshold method '{self._settings.method}' does not have a Verilog implementation."
                )

        hw_utils.load_and_plugin(
            packages=["thresholding"],
            path2save=path2save,
            **params,
        )

    def _get_methods(self) -> list:
        split_key = "_thr_"
        return [method.split(split_key)[-1] for method in dir(self) if split_key in method]

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        used_method = self._settings.method.value
        if used_method not in self._get_methods():
            raise AttributeError(
                f"Thresholding method {used_method} not available - Please change to {self._get_methods()}"
            )
        val = getattr(self, f"_thr_{used_method}")(x)
        data = np.floor(val).astype(int) if self._settings.do_quant else val
        if self._settings.method in (
            ThresholdTargets.MovingAverage,
            ThresholdTargets.MovingAverageAbsolute,
        ):
            return data
        # the other methods become a constant in hardware: it is fixed in eval mode
        if self._training or self._val_thr is None:
            self._val_thr = data[0]
            return data
        return np.full(data.shape, self._val_thr)

    def _do_mavg_hw(self, signed: np.ndarray, absolute: bool) -> np.ndarray:
        """Bit-exact model of the moving average designs (mov_avg_*.v)
        - mean of the last window including the current sample
        - power of two: rounded down
        - other lengths: rounded towards zero
        - absolute: negative values are inverted (~x = -x - 1), not negated
        :param signed:      Numpy array with signed input values
        :param absolute:    Boolean for averaging the (approximated) absolute values
        :return:            Numpy array with threshold values
        """
        length = self._settings.window_length
        if length < 1:
            raise ValueError("The window must have at least one sample")
        values = np.where(signed < 0, ~signed, signed) if absolute else signed
        cumsum = np.cumsum(np.concatenate([np.zeros(length, dtype=np.int64), values]))
        sums = cumsum[length:] - cumsum[:-length]
        if self._is_power_of_two(length):
            return sums >> (length.bit_length() - 1)
        return np.sign(sums) * (np.abs(sums) // length)

    def forward_quant(self, x: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
        """Forward function for integer codes, behaves like the Verilog designs. Constant, median_abs, mad and
        rms become a constant, the moving averages compute signed. Welford has no Verilog design and computes in float.
        :param x:           Numpy array with integer codes (one channel)
        :param total_bits:  Integer with total bitwidth
        :param is_signed:   Boolean if the codes are signed
        :return:            Numpy array with the threshold codes
        """
        match self._settings.method:
            case (
                ThresholdTargets.Constant
                | ThresholdTargets.AbsoluteMean
                | ThresholdTargets.MedianAbsoluteDeviation
                | ThresholdTargets.RmsNorm
                | ThresholdTargets.RmsBlackrock
            ):
                # all of them become a constant in hardware
                if self._settings.method == ThresholdTargets.Constant:
                    value = self._settings.thr_val
                else:
                    value = self.forward_float(x.astype(np.float64)).flat[0]
                if self._settings.do_quant:
                    value = np.floor(value)
                # Verilog rounds a real parameter half away from zero and keeps the lower bits
                self._val_thr = int(np.sign(value) * np.floor(np.abs(value) + 0.5))
                return wrap_codes(np.full(x.shape, self._val_thr), total_bits, is_signed)
            case ThresholdTargets.MovingAverage | ThresholdTargets.MovingAverageAbsolute:
                signed = reinterpret_as_signed(x, total_bits, is_signed)
                absolute = self._settings.method == ThresholdTargets.MovingAverageAbsolute
                return wrap_codes(self._do_mavg_hw(signed, absolute), total_bits, is_signed)
            case _:
                return super().forward_quant(x, total_bits, is_signed)

    def __call__(self, x: DataTransient) -> DataTransient:
        data, total_bits, is_signed = self._process(x)
        return DataTransient(
            data=data, sampling_rate=x.sampling_rate, total_bits=total_bits, is_signed=is_signed
        )

    def get_threshold_position(self, xin: np.ndarray, pre_time: float = 0.0) -> np.ndarray:
        """Function for getting the crosspoints of thresholding value and transient input
        :param xin:         Numpy array with transient raw signal
        :param pre_time:    Floating value with pre-time in the window before event is detected [s]
        :return:            Numpy array with thresholding value from applied method
        """
        xthr = self.forward_float(x=xin)
        pos = np.argwhere(xin >= xthr).flatten()
        pos_pre = int(self._settings.sampling_rate * pre_time)
        return np.array(self._get_values_non_incremented_change(pos)) - pos_pre

    @staticmethod
    def _get_values_non_incremented_change(data: np.ndarray) -> list:
        """Returns values that are not incremented by one from the previous value.
        Always includes the first element.
        """
        data0 = data.tolist()
        if not data0:
            return []
        else:
            return [data0[0]] + [data0[i] for i in range(1, len(data0)) if data0[i] != data0[i - 1] + 1]

    def _thr_constant(self, xin: np.ndarray) -> np.ndarray:
        return np.zeros_like(xin) + self._settings.thr_val

    def _thr_median_abs(self, xin: np.ndarray) -> np.ndarray:
        return np.zeros_like(xin) + np.median(np.abs(xin), axis=-1, keepdims=True)

    def _thr_mad(self, xin: np.ndarray) -> np.ndarray:
        median = np.median(xin, axis=-1, keepdims=True)
        mad = np.median(np.abs(xin - median), axis=-1, keepdims=True)
        std_estimate = mad / 0.6745
        threshold = std_estimate
        return np.zeros_like(xin) + threshold

    def _thr_mavg(self, xin: np.ndarray) -> np.ndarray:
        if xin.ndim > 1:
            return np.stack([self._thr_mavg(row) for row in xin])
        M = self._settings.window_length
        xin_padded = np.pad(xin, (M - 1, 0), mode="constant")
        if np.issubdtype(xin.dtype, np.integer):
            window_sums = np.convolve(
                xin_padded.astype(np.int64), np.ones(M, dtype=np.int64), mode="valid"
            )
            return window_sums / M
        else:
            return np.convolve(xin_padded, np.ones(M) / M, mode="valid")

    def _thr_mavg_abs(self, xin: np.ndarray) -> np.ndarray:
        return self._thr_mavg(np.abs(xin))

    def _thr_rms_norm(self, xin: np.ndarray) -> np.ndarray:
        return np.zeros_like(xin) + np.sqrt(np.mean(np.square(xin), axis=-1, keepdims=True))

    def _thr_rms_black(self, xin: np.ndarray) -> np.ndarray:
        return 4.5 * self._thr_rms_norm(xin)

    def _thr_welford(self, xin: np.ndarray) -> np.ndarray:
        if xin.ndim > 1:
            return np.stack([self._thr_welford(row) for row in xin])
        n = 0
        mean = 0.0
        sigma = 0.0
        std_out = np.zeros_like(xin, dtype=float)

        for idx, x in enumerate(xin):
            n += 1
            mean_old = mean
            mean += (x - mean) / n
            sigma += ((x - mean) * (x - mean_old) - sigma) / n
            std_out[idx] = sigma

        if std_out.size > 2:
            std_out[0:1] = std_out[2]
        return np.sqrt(std_out)
