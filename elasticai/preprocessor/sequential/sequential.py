from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from logging import Logger, getLogger
from pathlib import Path
from tempfile import TemporaryDirectory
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
        path2build:     Path to build output directory, the files of the modules are written to `src`
        add_skeleton:   FPGA only: additionally writing `SKELETON_PREPROCESSOR` for operating the chain
                        (with the hash of the Verilog files). A pipeline with only a filter gets the type of a filter

    The data format is not set here: it is defined by the first module (`ConversionResampler`) or taken from
    the last quantized run of the pipeline.
    """

    target: str | BuildPlatformTargets
    path2build: Path
    add_skeleton: bool = False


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

    def check_hardware(self, target: BuildPlatformTargets) -> list[str]:
        """Checking if every module has a hardware design for the target. Each design is built into a
        temporary folder, the modules of the pipeline are not changed. The input format has to be known.
        :param target:  Target for hardware design
        :return:        One entry for each module which fails to build, empty: all modules can be built
        """
        if not len(self):
            raise AttributeError("No pipelines are loaded")
        total_bits, is_signed = self._resolve_input_format()
        issues = []
        with TemporaryDirectory() as folder:
            for idx, module in enumerate(self.modules):
                if not hasattr(module, "create_design"):
                    issues.append(f"module {idx} ({module!r}): has no `create_design` method")
                    continue
                trial = deepcopy(module).set_input_format(total_bits, is_signed)
                try:
                    trial.create_design(id=f"{idx}", target=target.value, path2save=Path(folder))
                except Exception as error:
                    issues.append(f"module {idx} ({module!r}): {type(error).__name__}: {error}")
                bits, signed = module._output_format(total_bits, is_signed)
                if bits is not None:
                    total_bits, is_signed = bits, signed
        return issues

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
        # nothing is written if one of the modules has no design
        issues = self.check_hardware(settings.target)
        if issues:
            raise NotImplementedError(
                f"No hardware design for target '{settings.target.value}':\n" + "\n".join(issues)
            )

        self._logger.debug("\nCreate hardware designs")
        path2src = settings.path2build / "src"
        path2src.mkdir(exist_ok=True, parents=True)
        total_bits, is_signed = input_format
        is_verilog = settings.target in (BuildPlatformTargets.FPGA, BuildPlatformTargets.ASIC)
        stages = []
        for idx, module in enumerate(self.modules):
            self._logger.debug(f"\nCreate hardware design for {module}")
            module.set_input_format(total_bits, is_signed)
            if is_verilog:
                for old in path2src.glob(f"*_{idx}.v"):
                    old.unlink()
            module.create_design(
                id=f"{idx}",
                target=settings.target.value,
                path2save=path2src,
            )
            # the next module gets the output format of this one (None: the format is kept)
            bits_in, signed_in = total_bits, is_signed
            bits, signed = module._output_format(total_bits, is_signed)
            if bits is not None:
                total_bits, is_signed = bits, signed
            if is_verilog:
                stages.append((self._find_design(path2src, idx), bits_in, signed_in, total_bits))

        # the frame around the modules needs the formats of both ends of the chain
        if is_verilog:
            self._create_sequential_verilog(settings, stages, input_format, (total_bits, is_signed))
        else:
            self._create_sequential_c(
                settings=settings,
                input_format=input_format,
                output_format=(total_bits, is_signed),
                num_inputs=1,
                num_outputs=1,
            )

    @staticmethod
    def _find_design(path2src: Path, idx: int) -> Path:
        """Verilog file of the module with the index, helper modules have no index in their name"""
        files = list(path2src.glob(f"*_{idx}.v"))
        if len(files) != 1:
            raise ValueError(
                f"Module {idx} has to create one Verilog design, found: {[f.name for f in files]}"
            )
        return files[0]

    def _resolve_input_format(self) -> tuple[int, bool]:
        """Bitwidth and signedness of the pipeline input, from the first module"""
        try:
            return self.modules[0]._design_input_format()
        except ValueError as error:
            raise ValueError(
                "The input format is unknown: run the pipeline with total_bits before create_design"
            ) from error

    def _create_sequential_verilog(
        self,
        settings: CreateSequentialSettings,
        stages: list[tuple[Path, int, bool, int]],
        input_format: tuple[int, bool],
        output_format: tuple[int, bool],
    ) -> None:
        from elasticai.preprocessor_plugins.sequential.src.chain import Stage, build_chain
        from elasticai.preprocessor_plugins.sequential.utils import load_and_plugin

        self._logger.debug("\nCreate sequential for doing the pre-processing")
        chain, num_outputs = build_chain([Stage(*stage) for stage in stages])
        load_and_plugin(
            type="sequential",
            id="0",
            params={
                "BITWIDTH_INPUT": input_format[0],
                "BITWIDTH_OUTPUT": output_format[0],
                "SIZE_INPUT": 1,
                "SIZE_OUTPUT": num_outputs,
                "CHAIN": chain,
            },
            path2save=settings.path2build,
        )
        if settings.add_skeleton:
            from elasticai.preprocessor.filter import Filtering
            from elasticai.preprocessor_plugins.skeleton import build_skeleton

            build_skeleton(
                path2save=settings.path2build,
                bitwidth_in=input_format[0],
                bitwidth_out=output_format[0],
                signed_out=output_format[1],
                size_output=num_outputs,
                is_filter=len(self) == 1 and isinstance(self.modules[0], Filtering),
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
