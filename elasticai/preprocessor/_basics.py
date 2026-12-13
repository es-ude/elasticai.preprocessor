from abc import ABC, abstractmethod
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import Any, Generic, Self

import numpy as np
from typing_extensions import TypeVar

from elasticai.preprocessor.arithmetic import FxpParams


def get_path_to_project(new_folder: str = "") -> Path:
    """Function for getting the path to find the project folder structure in application.
    :param new_folder:  New folder path
    :return:            String of absolute path to start the project structure
    """
    max_levels = 5
    current = Path("..").absolute()

    def is_project_root(p: Path) -> bool:
        return (p / "pyproject.toml").exists()

    for _ in range(max_levels):
        if is_project_root(current):
            continue
        current = current.parent
    if new_folder:
        return current.absolute() / new_folder
    else:
        return current.absolute()


@dataclass
class DataTransient:
    """Dataclass for handling the transient data inside the pipeline
    Attributes:
        data:           Numpy array of the data
        sampling_rate:  Float with sampling rate [Hz]
        total_bits:     Bitwidth of the integer codes in data (None: data is not quantized)
        is_signed:      Boolean if the integer codes are signed
    """

    data: np.ndarray | Any
    sampling_rate: float
    total_bits: int | None = None
    is_signed: bool = True


@dataclass
class DataSpectral:
    """Dataclass for handling the spectral data inside the pipeline
    Attributes:
        data:           Numpy array of the data
        sampling_rate:  Float with sampling rate [Hz]
        total_bits:     Bitwidth of the integer codes in data (None: data is not quantized)
        is_signed:      Boolean if the integer codes are signed
    """

    data: np.ndarray
    freq: np.ndarray
    sampling_rate: float
    total_bits: int | None = None
    is_signed: bool = True


@dataclass
class DataWaveform:
    """Dataclass for handling the waveform data inside the pipeline
    Attributes:
        data:       Numpy array of the data
        xpos:           Numpy array with positions which an event is detected
        label:          Numpy array with labels for each event
        sampling_rate:  Float with sampling rate [Hz]
        total_bits:     Bitwidth of the integer codes in data (None: data is not quantized)
        is_signed:      Boolean if the integer codes are signed
    """

    data: np.ndarray
    xpos: np.ndarray
    label: np.ndarray
    sampling_rate: float
    total_bits: int | None = None
    is_signed: bool = True

    @property
    def length(self) -> int:
        return self.data.shape[1]

    @property
    def num_samples(self) -> int:
        return self.xpos.size

    @property
    def is_data_labeled(self) -> bool:
        return np.unique(self.label).size > 0 and 255 not in self.label.tolist()


def check_codes(data: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
    """Checking that data are integer codes which fit into the given format
    :param data:        Numpy array with integer codes
    :param total_bits:  Integer with total bitwidth
    :param is_signed:   Boolean if the codes are signed
    :return:            Numpy array (int64) with the codes
    """
    codes = np.asarray(data)
    if codes.dtype.kind not in "iu":
        raise TypeError(f"Quantized data must have an integer type, got {codes.dtype}")
    params = FxpParams(total_bits=total_bits, frac_bits=0, signed=is_signed)
    qmin, qmax = params.minimum_as_integer, params.maximum_as_integer
    if codes.size and (codes.min() < qmin or codes.max() > qmax):
        raise ValueError(
            f"Data [{codes.min()}, {codes.max()}] exceeds the range [{qmin}, {qmax}] of {total_bits} bit"
        )
    return codes.astype(np.int64)


def quantize_codes(data: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
    """Rounding (half up) and saturating values to integer codes
    :param data:        Numpy array with values (in units of one LSB)
    :param total_bits:  Integer with total bitwidth
    :param is_signed:   Boolean if the codes are signed
    :return:            Numpy array (int64) with the codes
    """
    params = FxpParams(total_bits=total_bits, frac_bits=0, signed=is_signed)
    rounded = np.floor(np.asarray(data, dtype=np.float64) + 0.5)
    return np.clip(rounded, params.minimum_as_integer, params.maximum_as_integer).astype(np.int64)


def wrap_codes(data: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
    """Keeping the lower total_bits bits of integer values, like an assignment to a Verilog vector
    :param data:        Numpy array with integer values
    :param total_bits:  Integer with total bitwidth (up to 63)
    :param is_signed:   Boolean if the bits are read as two's complement
    :return:            Numpy array (int64) with the codes
    """
    if total_bits not in range(1, 64):
        raise ValueError(f"total_bits must be between 1 and 63, got {total_bits}")
    codes = np.asarray(data).astype(np.int64) & ((1 << total_bits) - 1)
    if is_signed:
        codes = codes - ((codes >> (total_bits - 1)) << total_bits)
    return codes


def reinterpret_as_signed(codes: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
    """Reading codes like a Verilog design with signed ports, warns if this changes values
    :param codes:       Numpy array with integer codes
    :param total_bits:  Integer with total bitwidth
    :param is_signed:   Boolean if the codes are signed
    :return:            Numpy array (int64) with the signed values
    """
    signed = wrap_codes(codes, total_bits, True)
    if not is_signed and np.any(signed < 0):
        getLogger(__name__).warning(
            "The design computes with signed values: unsigned codes >= 2^%d are read as negative numbers",
            total_bits - 1,
        )
    return signed


TIn = TypeVar("TIn")
TOut = TypeVar("TOut")


class PreprocessingModule(ABC, Generic[TIn, TOut]):
    _training: bool = True
    # input format (total_bits, is_signed) of the last quantized run
    _stored_format: tuple[int, bool] | None = None

    @property
    def training(self) -> bool:
        """True in train mode (calibration), False in eval mode (fixed parameters)"""
        return self._training

    def train(self, mode: bool = True) -> Self:
        """Switching the module between calibration (train, default) and fixed parameters (eval) like in PyTorch.
        :param mode:    Boolean with train (true) or eval (false) mode
        :return:        The module itself
        """
        self._training = mode
        return self

    def eval(self) -> Self:
        """Switching the module to fixed parameters (same as `train(False)`)"""
        return self.train(False)

    @abstractmethod
    def __call__(self, x: TIn) -> TOut:
        """"""
        ...

    @abstractmethod
    def forward_float(self, x: np.ndarray) -> np.ndarray:
        """Forward function for processing the input data stream to new output format
        :param x:   Numpy array with input data stream
        :return:    Numpy array with output data stream
        """
        ...

    def _output_format(self, total_bits: int, is_signed: bool) -> tuple[int | None, bool]:
        """Format of the output codes for quantized input data
        :param total_bits:  Integer with total bitwidth of the input codes
        :param is_signed:   Boolean if the input codes are signed
        :return:            Tuple with total bitwidth (None: the output is not quantized) and signedness
        """
        return total_bits, is_signed

    def _input_format(self) -> tuple[int, bool] | None:
        """Format of the input data if the settings of this module define it, otherwise None"""
        return None

    def _design_format(self, target: str, total_bits: int, is_signed: bool) -> tuple[int | None, bool]:
        """Format of the output of the hardware design for the given target (see `_output_format`)"""
        return self._output_format(total_bits, is_signed)

    def _store_format(self, total_bits: int, is_signed: bool) -> None:
        """Remembering the input format of a quantized run for create_design. Fixed in eval mode."""
        stored = self._stored_format
        if not self.training and stored is not None and stored != (total_bits, is_signed):
            raise ValueError(
                f"{self!r} is in eval mode and was run with {stored[0]} bit (signed={stored[1]}), "
                f"got {total_bits} bit (signed={is_signed})"
            )
        self._stored_format = (total_bits, is_signed)

    def _design_input_format(
        self, total_bitwidth: int | None, is_signed: bool | None
    ) -> tuple[int, bool]:
        """Input format of the hardware design: the arguments of create_design, otherwise the format
        defined by the settings or of the last quantized run
        """
        known = self._input_format() or self._stored_format
        if total_bitwidth is None:
            if known is None:
                raise ValueError(
                    f"The input format of {self!r} is unknown: run it with total_bits or pass total_bitwidth"
                )
            total_bitwidth = known[0]
        if is_signed is None:
            is_signed = True if known is None else known[1]
        if known is not None and known != (total_bitwidth, is_signed):
            getLogger(__name__).warning(
                "%r: design for %d bit (signed=%s), but the data format is %d bit (signed=%s)",
                self,
                total_bitwidth,
                is_signed,
                *known,
            )
        return total_bitwidth, is_signed

    def forward_quant(self, x: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
        """Forward function for integer codes. This default computes `forward_float` in float and rounds / saturates
        the output, so it is not bit-exact to the hardware. Modules with a hardware model override it.
        :param x:           Numpy array with integer codes
        :param total_bits:  Integer with total bitwidth of the input codes
        :param is_signed:   Boolean if the input codes are signed
        :return:            Numpy array with the output codes (values if `_output_format` returns None)
        """
        bits, signed = self._output_format(total_bits, is_signed)
        out = self.forward_float(x.astype(np.float64))
        return out if bits is None else quantize_codes(out, bits, signed)

    def _process(self, x: DataTransient) -> tuple[np.ndarray, int | None, bool]:
        """Selecting between float and quantized processing
        :param x:   Input data of the module
        :return:    Tuple with output data, its total bitwidth and signedness
        """
        if x.total_bits is None:
            return self.forward_float(x.data), None, x.is_signed
        else:
            codes = check_codes(x.data, x.total_bits, x.is_signed)
            self._store_format(x.total_bits, x.is_signed)
            data = self.forward_quant(codes, x.total_bits, x.is_signed)
            total_bits, is_signed = self._output_format(x.total_bits, x.is_signed)
        return data, total_bits, is_signed

    def __repr__(self) -> str:
        """"""
        return f"{self.__class__.__name__}"

    @abstractmethod
    def create_design(
        self,
        id: str,
        target: str,
        path2save: Path,
        total_bitwidth: int | None = None,
        frac_bitwidth: int = 0,
        is_signed: bool | None = None,
    ) -> None:
        """Function for creating the hardware design of this processing module
        :param id:              String with ID of this hardware design
        :param target:          Target for hardware design (PC, MCU, FPGA, ASIC)
        :param path2save:       Path to the saved hardware designs
        :param total_bitwidth:  Integer with total bitwidth of the input (None: format of the last quantized run)
        :param frac_bitwidth:   Integer with fraction bitwidth if FxP is applied
        :param is_signed:       Boolean if signed integers is used (None: like the last quantized run)
        :return:                None
        """
        ...
