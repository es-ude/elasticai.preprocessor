from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any

import numpy as np

from elasticai.preprocessor._basics import DataTransient, PreprocessingModule

from ._mathops import MathOperations, NumpyOperations


class DataNormalizationTargets(Enum):
    Norm = "norm"
    MedinanMAD = "medianmad"
    MeanMAD = "meanmad"
    Minmax = "minmax"
    Zscore = "zscore"
    Zeroone = "zeroone"


class DataNormalizationPeakMode(IntEnum):
    Max = 0
    Min = 1
    AbsMax = 2


@dataclass
class DataNormalizationSettings:
    """Settings for performing normalization on input data
    Attributes:
        method: TargetsNormalization [
                    Norm = "norm"
                    MedinanMAD = "medianmad"
                    MeanMAD = "meanmad"
                    Minmax = "minmax"
                    Zscore = "zscore"]
        peak_mode:  Mode for taking peak value (0: max, 1: min, 2: abs-max)
    """

    method: DataNormalizationTargets
    peak_mode: int | DataNormalizationPeakMode


DataNormalizationSettingsDefault = DataNormalizationSettings(
    method=DataNormalizationTargets.Minmax,
    peak_mode=DataNormalizationPeakMode.AbsMax,
)


class DataNormalization(PreprocessingModule[DataTransient, DataTransient]):
    _settings: DataNormalizationSettings
    __params: dict = {}

    def __init__(
        self, settings: DataNormalizationSettings, ops: MathOperations = NumpyOperations()
    ) -> None:
        """Normalizing the input data to enhance classification performance.
        :param settings:    Settings for performing normalization on input data
        :param ops:         Array operations for the input data: NumpyOperations (default) or TorchOperations
        """
        super().__init__()
        self._settings = settings
        self._ops = ops
        if isinstance(settings.method, str):
            self._settings.method = DataNormalizationTargets(settings.method.lower())
        self.__list_norm_methods = {
            DataNormalizationTargets.Zeroone: self._normalize_zeroone,
            DataNormalizationTargets.Minmax: self._normalize_minmax,
            DataNormalizationTargets.Norm: self._normalize_norm,
            DataNormalizationTargets.Zscore: self._normalize_zscore,
            DataNormalizationTargets.MedinanMAD: self._normalize_medianmad,
            DataNormalizationTargets.MeanMAD: self._normalize_meanmad,
        }

    def _list_normalization_methods(self) -> list:
        return [key for key in self.__list_norm_methods.keys()]

    def forward_float(self, x: Any) -> Any:
        if not self._ops.is_array(x):
            raise TypeError(
                f"{type(self._ops).__name__} can not process {type(x).__name__}: choose the matching ops"
            )
        if self._settings.method in self.__list_norm_methods.keys():
            return self.__list_norm_methods[self._settings.method](x)
        else:
            raise NotImplementedError("Selected mode is not available.")

    def forward_quant(self, x: Any, total_bits: int, is_signed: bool) -> Any:
        """Normalizing integer codes, the output is not quantized and has the array type of the operations
        :param x:           Numpy array with integer codes
        :param total_bits:  Integer with total bitwidth of the input codes
        :param is_signed:   Boolean if the input codes are signed
        :return:            Normalized values (numpy array or torch tensor, float64)
        """
        return self.forward_float(self._ops.from_numpy(np.asarray(x, dtype=np.float64)))

    def __call__(self, x: DataTransient) -> DataTransient:
        data, total_bits, is_signed = self._process(x)
        return DataTransient(
            data=data, sampling_rate=x.sampling_rate, total_bits=total_bits, is_signed=is_signed
        )

    def _output_format(self, total_bits: int, is_signed: bool) -> tuple[int | None, bool]:
        """The normalized values are not quantized anymore"""
        return None, is_signed

    def create_design(
        self,
        id: str,
        target: str,
        path2save: Path,
    ) -> None:
        total_bitwidth, is_signed = self._design_input_format()
        supported_targets = ["mcu", "pc", "fpga"]
        target = target.lower()
        if target not in supported_targets:
            raise ValueError(f"Target {target} is not supported: only {supported_targets}")
        if self._settings.method not in self._list_normalization_methods():
            raise ValueError(f"Method {self._settings.method} is not available!")

        if target.lower() in ["mcu", "pc"]:
            self._create_design_c(
                id=id,
                bitwidth=total_bitwidth,
                signed=is_signed,
                path2save=path2save,
            )
        else:
            self._create_design_fpga(
                id=id,
                bitwidth=total_bitwidth,
                signed=is_signed,
                path2save=path2save,
            )

    def _create_design_c(self, id: str, bitwidth: int, signed: bool, path2save: Path) -> None:
        from elasticai.preprocessor_plugins.normalization.src import c_compile

        method = self._settings.method
        if method not in (DataNormalizationTargets.Minmax, DataNormalizationTargets.Zscore):
            raise NotImplementedError(
                "C generation currently supports only minmax and zscore normalization"
            )

        builders = {
            DataNormalizationTargets.Minmax: c_compile.build_normalization_minmax,
            DataNormalizationTargets.Zscore: c_compile.build_normalization_zscore,
        }
        builders[method](
            bitwidth=bitwidth,
            signed=signed,
            path2save=path2save,
            normalization_id=id,
            define_path=".",
        )

    def _create_design_fpga(self, id: str, bitwidth: int, signed: bool, path2save: Path) -> None:
        raise NotImplementedError

    def _get_data_peak_value(self, raw_dataset: Any, peak_mode: int | None = None) -> Any:
        """Peak value along the last axis
        :param raw_dataset: Input data
        :param peak_mode:   Mode for the peak value, None: the one of the settings
        :return:            Peak value with the last axis kept
        """
        ops = self._ops
        match self._settings.peak_mode if peak_mode is None else peak_mode:
            case 0:
                return ops.max(raw_dataset)
            case 1:
                return ops.abs(ops.min(raw_dataset))
            case _:
                return ops.max(ops.abs(raw_dataset))

    ################################ IMPLEMENTED METHODS ################################
    def _normalize_zeroone(self, dataset: Any) -> Any:
        scale = self._ops.nonzero(self._get_data_peak_value(dataset, DataNormalizationPeakMode.AbsMax))
        self.__params = {"scale_used": scale}
        return 0.5 + dataset / (2 * scale)

    def _normalize_minmax(self, dataset: Any) -> Any:
        scale = self._ops.nonzero(self._get_data_peak_value(dataset, DataNormalizationPeakMode.AbsMax))
        self.__params = {"scale_used": scale}
        return dataset / scale

    def _normalize_norm(self, dataset: Any) -> Any:
        scale = self._ops.nonzero(self._ops.norm(dataset))
        self.__params = {"scale_used": scale}
        return dataset / scale

    def _normalize_zscore(self, dataset: Any) -> Any:
        scale_mean = self._ops.mean(dataset)
        scale_std = self._ops.nonzero(self._ops.std(dataset))
        self.__params = {
            "scale_std": scale_std,
            "scale_mean": scale_mean,
            "scale_used": scale_mean / scale_std,
        }
        return (dataset - scale_mean) / scale_std

    def _normalize_medianmad(self, dataset: Any) -> Any:
        scale_median = self._ops.median(dataset)
        scale_mad = self._ops.nonzero(self._ops.median(self._ops.abs(dataset - scale_median)))
        self.__params = {
            "scale_mad": scale_mad,
            "scale_median": scale_median,
            "scale_used": scale_median / scale_mad,
        }
        return (dataset - scale_median) / scale_mad

    def _normalize_meanmad(self, dataset: Any) -> Any:
        scale_mean = self._ops.mean(dataset)
        scale_mad = self._ops.nonzero(self._ops.mean(self._ops.abs(dataset - scale_mean)))
        self.__params = {
            "scale_mad": scale_mad,
            "scale_mean": scale_mean,
            "scale_used": scale_mean / scale_mad,
        }
        return (dataset - scale_mean) / scale_mad
