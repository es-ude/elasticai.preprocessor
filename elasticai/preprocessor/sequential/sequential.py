from dataclasses import dataclass
from enum import Enum
from logging import Logger, getLogger
from pathlib import Path
from typing import Any, Self

import numpy as np

from elasticai.preprocessor._basics import DataTransient, DataWaveform, PreprocessingModule


class BuildPlatformTargets(Enum):
    Workstation = "pc"
    MCU = "mcu"
    FPGA = "fpga"
    ASIC = "asic"


@dataclass
class CreateSequentialSettings:
    """Settings for building the pipeline segments for hardware platform

    Attributes:
        target:         Definition of the hardware target to build (supported TargetsBuildPlatform)
        path2build:     Path to build output directory

    The data format is not set here: it is defined by the first module (`ConversionResampler`) or taken from
    the last quantized run of the pipeline.
    """

    target: str | BuildPlatformTargets
    path2build: Path


class PreprocessingSequential:
    _logger: Logger
    modules: list[PreprocessingModule]

    def __init__(self, *modules: PreprocessingModule):
        self._logger = getLogger(__name__)
        self.modules = list(modules)

    def __call__(
        self, x: np.ndarray, fs: float, total_bits: int | None = None, is_signed: bool = True
    ) -> Any:
        """Running all modules
        :param x:           Numpy array with data (num_samples,) or (num_channels, num_samples)
        :param fs:          Sampling rate [Hz]
        :param total_bits:  If set, x holds integer codes of this bitwidth and the modules compute quantized
        :param is_signed:   Boolean if the integer codes are signed
        :return:            Output of the last module
        """

        def process_data(x: np.ndarray, fs: float) -> DataTransient | DataWaveform:
            data = DataTransient(
                data=x,
                sampling_rate=fs,
                total_bits=total_bits,
                is_signed=is_signed,
            )
            for module in self.modules:
                data = module(data)
            return data

        if not len(self):
            raise AttributeError("No pipelines are loaded")

        if len(x.shape) == 1:
            self._logger.debug("Data is only single channel")
            return process_data(x=x, fs=fs)
        elif len(x.shape) == 2:
            if x.shape[1] <= x.shape[0]:
                raise ValueError("Please adapt the input data structure to (num_channels, num_samples)")
            self._logger.debug("Data is multi-channel")

            data0 = list()
            fs0 = list()
            for xraw in x:
                out = process_data(
                    x=xraw,
                    fs=fs,
                )
                data0.append(out.data)
                fs0.append(out.sampling_rate)
            return DataTransient(
                data=np.asarray(data0),
                sampling_rate=fs0[-1],
                total_bits=out.total_bits,
                is_signed=out.is_signed,
            )

    @property
    def training(self) -> bool:
        """True if at least one module is in train mode"""
        return any(module.training for module in self.modules)

    def train(self, mode: bool = True) -> Self:
        """Switching all modules between calibration (train) and fixed parameters (eval), see `PreprocessingModule.train`"""
        for module in self.modules:
            module.train(mode)
        return self

    def eval(self) -> Self:
        """Switching all modules to fixed parameters (same as `train(False)`)"""
        return self.train(False)

    def __getitem__(self, idx):
        return self.modules[idx]

    def __len__(self):
        return len(self.modules)

    def append(self, module: PreprocessingModule):
        self.modules.append(module)
        self._logger.debug(f"Add {module} to processing pipeline")
        return self

    def __repr__(self):
        class_name = self.__class__.__name__
        inner = ",\n\t".join(repr(m) for m in self.modules)
        match len(self):
            case 0:
                return f"{class_name}()"
            case _:
                return f"{class_name}(\n\t{inner}\n)"

    def create_design(self, settings: CreateSequentialSettings) -> None:
        """Create the pipeline design for deploying on hardware
        :param settings:    Dataclass SettingsCreateSequential for building the hardware designs
        :return:            None
        """
        if not len(self):
            raise AttributeError("No pipelines are loaded")
        if isinstance(settings.target, str):
            settings.target = BuildPlatformTargets(settings.target.lower())

        input_format = self._resolve_input_format()

        self._logger.debug("\nCreate hardware designs")
        path2src = settings.path2build / "src"
        path2src.mkdir(exist_ok=True, parents=True)
        total_bits, is_signed = input_format
        for idx, module in enumerate(self.modules):
            if not hasattr(module, "create_design"):
                raise AttributeError(f"module {module} has no `create_design` method")
            self._logger.debug(f"\nCreate hardware design for {module}")
            module.create_design(
                id=f"{idx}",
                target=settings.target.value,
                path2save=path2src,
                total_bitwidth=total_bits,
                is_signed=is_signed,
            )
            # the next module gets the output format of this one (None: the format is kept)
            bits, signed = module._design_format(settings.target.value, total_bits, is_signed)
            if bits is not None:
                total_bits, is_signed = bits, signed

        # the frame around the modules needs the formats of both ends of the chain
        self._create_sequential(
            settings=settings,
            input_format=input_format,
            output_format=(total_bits, is_signed),
            num_inputs=1,
            num_outputs=1,
        )

    def _resolve_input_format(self) -> tuple[int, bool]:
        """Bitwidth and signedness of the pipeline input, from the first module or its last quantized run"""
        first = self.modules[0]
        known = first._input_format() or first._stored_format
        if known is None:
            raise ValueError(
                "The input format is unknown: run the pipeline with total_bits before create_design"
            )
        return known

    def _create_sequential(
        self,
        settings: CreateSequentialSettings,
        input_format: tuple[int, bool],
        output_format: tuple[int, bool],
        num_inputs: int,
        num_outputs: int,
    ) -> None:
        self._logger.debug("\nCreate sequential for doing the pre-processing")
        match settings.target:
            case BuildPlatformTargets.Workstation | BuildPlatformTargets.MCU:
                create = self._create_sequential_c
            case BuildPlatformTargets.FPGA | BuildPlatformTargets.ASIC:
                create = self._create_sequential_verilog
            case _:
                raise AttributeError
        create(
            settings=settings,
            input_format=input_format,
            output_format=output_format,
            num_inputs=num_inputs,
            num_outputs=num_outputs,
        )

    @staticmethod
    def _create_sequential_verilog(
        settings: CreateSequentialSettings,
        input_format: tuple[int, bool],
        output_format: tuple[int, bool],
        num_inputs: int,
        num_outputs: int,
    ) -> None:
        from elasticai.preprocessor_plugins.sequential.utils import load_and_plugin

        load_and_plugin(
            type="sequential",
            id="0",
            params={
                "BITWIDTH_INPUT": input_format[0],
                "BITWIDTH_OUTPUT": output_format[0],
                "SIZE_INPUT": num_inputs,
                "SIZE_OUTPUT": num_outputs,
            },
            path2save=settings.path2build,
        )

    @staticmethod
    def _create_sequential_c(
        settings: CreateSequentialSettings,
        input_format: tuple[int, bool],
        output_format: tuple[int, bool],
        num_inputs: int,
        num_outputs: int,
    ) -> None:
        from elasticai.preprocessor_plugins.sequential.src.sequential_c import build_sequential

        build_sequential(
            seq_id="PREPROCESSING_0",
            path2save=settings.path2build,
            bitwidth_input=input_format[0],
            bitwidth_output=output_format[0],
            num_inputs=num_inputs,
            num_outputs=num_outputs,
            is_signed=input_format[1],
            is_signed_output=output_format[1],
        )
