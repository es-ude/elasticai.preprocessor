from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor._basics import DataTransient, PreprocessingModule
from elasticai.preprocessor.downsampling import (
    DownSampling,
    DownSamplingSettings,
    DownSamplingTargets,
)
from elasticai.preprocessor.referencing import Referencing, ReferencingSettingsDefault
from elasticai.preprocessor.sequential import (
    BuildPlatformTargets,
    CreateSequentialSettings,
    PreprocessingSequential,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory


def write_design(path2save: Path, name: str, id: str) -> None:
    """Text file and a Verilog module with the sample interface, as the frame of the chain needs it"""
    (path2save / f"{name}_{id}.txt").write_text("Hallo Welt!\n")
    (path2save / f"{name}_{id}.v").write_text(
        f"module {name.upper()}_{id}(\n    input wire DO_CALC,\n    input wire DATA_IN,\n"
        "    output wire DATA_VALID,\n    output wire DATA_OUT\n);\nendmodule\n"
    )


@dataclass
class SettingsAmplifier:
    gain: float


class Amplifier(PreprocessingModule[DataTransient, DataTransient]):
    _settings: SettingsAmplifier

    def __init__(self, settings: SettingsAmplifier) -> None:
        super().__init__()
        self._settings = settings

    def __call__(self, x: DataTransient) -> DataTransient:
        return DataTransient(
            data=self.forward_float(x=x.data),
            sampling_rate=x.sampling_rate,
        )

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        return self._settings.gain * x

    def create_design(self, id: str, **settings: CreateSequentialSettings):
        write_design(settings["path2save"], "amplifier", id)


@dataclass
class SettingsAdderOffset:
    offset: float


class Offset(PreprocessingModule[DataTransient, DataTransient]):
    _settings: SettingsAdderOffset

    def __init__(self, settings: SettingsAdderOffset) -> None:
        super().__init__()
        self._settings = settings

    def __call__(self, x: DataTransient) -> DataTransient:
        return DataTransient(
            data=self.forward_float(x=x.data),
            sampling_rate=x.sampling_rate,
        )

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        return self._settings.offset + x

    def create_design(self, id: str, **settings: CreateSequentialSettings):
        write_design(settings["path2save"], "adder_off", id)


@pytest.fixture
def data_in() -> np.ndarray:
    return np.random.randn(100)


@pytest.fixture
def fs() -> float:
    return 100.0


def test_sequential_call_empty():
    pipeline = PreprocessingSequential()

    assert len(pipeline) == 0
    assert pipeline.modules == []
    assert repr(pipeline) == "PreprocessingSequential()"


def test_sequential_run_empty(data_in: np.ndarray, fs: float):
    pipeline = PreprocessingSequential()

    with pytest.raises(AttributeError):
        pipeline(data_in, fs)


def test_sequential_create_design_empty():
    pipeline = PreprocessingSequential()

    backup = get_path_to_project() / "build_test" / "seq_empty"
    with temporary_directory(backup) as tmpdir:
        path2build = Path(tmpdir).absolute()
        sets = CreateSequentialSettings(
            target=BuildPlatformTargets.Workstation,
            path2build=path2build,
        )
        with pytest.raises(AttributeError):
            pipeline.create_design(settings=sets)


@pytest.mark.parametrize(
    "num_stages, check",
    [
        (1, "PreprocessingSequential(\n\tAmplifier\n)"),
        (2, "PreprocessingSequential(\n\tAmplifier,\n\tAmplifier\n)"),
    ],
)
def test_sequential_stages_build(num_stages: int, check: str) -> None:
    modules = [Amplifier(settings=SettingsAmplifier(gain=1.0)) for _ in range(num_stages)]
    pipeline = PreprocessingSequential(*modules)

    assert len(pipeline) == num_stages
    assert all(["Amplifier" in module.__repr__() for module in pipeline.modules])
    assert repr(pipeline) == check


@pytest.mark.parametrize(
    "take_stage, check",
    [
        (0, "Offset"),
        (1, "Amplifier"),
    ],
)
def test_sequential_getitem(take_stage: int, check: str) -> None:
    pipeline = PreprocessingSequential(
        Offset(settings=SettingsAdderOffset(offset=1.0)),
        Amplifier(settings=SettingsAmplifier(gain=1.0)),
    )

    assert len(pipeline) == 2
    assert type(pipeline[take_stage]).__name__ == check


@pytest.mark.parametrize(
    "num_stages, gain",
    [
        (1, [2.0]),
        (2, [-1.0, 2.0]),
    ],
)
def test_sequential_stages_run_and_create(
    data_in: np.ndarray, fs: float, num_stages: int, gain: list[float]
) -> None:
    modules = [Amplifier(settings=SettingsAmplifier(gain=val)) for val in gain]
    pipeline = PreprocessingSequential(*modules)

    assert len(pipeline) == num_stages
    assert all(["Amplifier" in module.__repr__() for module in pipeline.modules])
    data_out = pipeline(data_in, fs)

    total_gain = 1.0
    for g in [module._settings.gain for module in pipeline.modules]:
        total_gain *= g
    data_check = total_gain * data_in
    np.testing.assert_array_equal(data_out.data, data_check)
    np.testing.assert_array_equal(data_out.sampling_rate, fs)

    backup = get_path_to_project() / "build_test" / f"seq_stage_{num_stages}"
    with temporary_directory(backup) as tmpdir:
        path2build = Path(tmpdir).absolute()
        pipeline[0].set_input_format(16, False)
        sets1 = CreateSequentialSettings(
            target=BuildPlatformTargets.Workstation,
            path2build=path2build,
        )
        pipeline.create_design(settings=sets1)

        assert path2build / "sequential_preprocessing_0.c"
        assert path2build / "sequential_preprocessing_0.h"
        assert path2build / "sequential_template.h"
        for idx, _ in enumerate(modules):
            assert (path2build / "src" / f"amplifier_{idx}.txt").exists()


def test_sequential_stages_mixed_run_and_create(data_in: np.ndarray, fs: float) -> None:
    pipeline = PreprocessingSequential(
        Offset(settings=SettingsAdderOffset(offset=1.0)),
        Amplifier(settings=SettingsAmplifier(gain=1.0)),
    )
    assert len(pipeline) == 2
    assert all(["Amplifier" or "Offset" in module.__repr__() for module in pipeline.modules])
    data_check = data_in + 1
    np.testing.assert_array_equal(pipeline(data_in, fs).data, data_check)

    pipeline.append(Amplifier(settings=SettingsAmplifier(gain=-2.0)))
    assert len(pipeline) == 3
    data_check = -2 * (data_in + 1)
    np.testing.assert_array_equal(pipeline(data_in, fs).data, data_check)

    pipeline.append(Offset(settings=SettingsAdderOffset(offset=4.0)))
    assert len(pipeline) == 4
    data_check += 4
    np.testing.assert_array_equal(pipeline(data_in, fs).data, data_check)

    backup = get_path_to_project() / "build_test" / "seq_mixed"
    with temporary_directory(backup) as tmpdir:
        path2build = Path(tmpdir).absolute()
        pipeline[0].set_input_format(16, False)
        sets1 = CreateSequentialSettings(
            target=BuildPlatformTargets.FPGA,
            path2build=path2build,
        )
        pipeline.create_design(settings=sets1)

        path2src = path2build / "src"
        assert (path2build / "sequential_0.v").exists()
        assert (path2src / "adder_off_0.txt").exists()
        assert (path2src / "amplifier_1.txt").exists()
        assert (path2src / "amplifier_2.txt").exists()
        assert (path2src / "adder_off_3.txt").exists()


def test_sequential_train_eval_propagates_to_modules() -> None:
    modules = [Amplifier(settings=SettingsAmplifier(gain=1.0)) for _ in range(3)]
    pipeline = PreprocessingSequential(*modules)
    assert all(module._training for module in modules)

    assert pipeline.eval() is pipeline
    assert not any(module._training for module in modules)

    assert pipeline.train() is pipeline
    assert all(module._training for module in modules)

    pipeline.train(False)
    assert not any(module._training for module in modules)


def test_sequential_empty_train_eval() -> None:
    pipeline = PreprocessingSequential()
    assert pipeline.eval() is pipeline


class Recorder(Offset):
    """Module which halves the bitwidth and remembers the format it was built with"""

    def __init__(self) -> None:
        super().__init__(SettingsAdderOffset(offset=0.0))
        self.built: tuple[int, bool] | None = None

    def _output_format(self, total_bits: int, is_signed: bool) -> tuple[int | None, bool]:
        return total_bits // 2, True

    def create_design(self, id: str, **settings):
        self.built = self._design_input_format()
        write_design(settings["path2save"], "recorder", id)


def test_sequential_create_design_passes_output_format() -> None:
    modules = [Recorder(), Recorder()]
    backup = get_path_to_project() / "build_test" / "seq_format"
    modules[0].set_input_format(16, False)
    with temporary_directory(backup) as tmpdir:
        PreprocessingSequential(*modules).create_design(
            settings=CreateSequentialSettings(
                target=BuildPlatformTargets.Workstation,
                path2build=Path(tmpdir).absolute(),
            )
        )
    assert [module.built for module in modules] == [(16, False), (8, True)]


def test_sequential_call_with_total_bits() -> None:
    pipeline = PreprocessingSequential(
        DownSampling(
            DownSamplingSettings(
                method=DownSamplingTargets.Simple, sampling_rate=1e3, num_stages=1, dsr=2, poly_order=2
            )
        )
    )
    out = pipeline(np.array([[1, 2, 3, 5], [-1, -2, 7, 7]]), 1e3, total_bits=8)
    assert out.data.tolist() == [[1, 4], [-2, 7]]
    assert (out.total_bits, out.sampling_rate) == (8, 500.0)


class Converter(Recorder):
    """Module which sets the input format like the ADC"""

    def __init__(self) -> None:
        super().__init__()
        self.set_input_format(12, False)


def test_sequential_create_design_takes_input_format_of_first_module(tmp_path: Path) -> None:
    modules = [Converter(), Recorder()]
    PreprocessingSequential(*modules).create_design(
        settings=CreateSequentialSettings(target=BuildPlatformTargets.FPGA, path2build=tmp_path)
    )
    assert [module.built for module in modules] == [(12, False), (6, True)]
    frame = (tmp_path / "sequential_0.v").read_text()
    assert "BITWIDTH_INPUT = 12" in frame and "BITWIDTH_OUTPUT = 3" in frame


def test_sequential_check_hardware(tmp_path: Path) -> None:
    pipeline = PreprocessingSequential(Recorder(), Referencing(ReferencingSettingsDefault))
    pipeline.modules[0].set_input_format(8, True)
    issues = pipeline.check_hardware(BuildPlatformTargets.FPGA)
    assert len(issues) == 1 and issues[0].startswith("module 1 (Referencing)")
    with pytest.raises(NotImplementedError, match="Referencing"):
        pipeline.create_design(
            settings=CreateSequentialSettings(target=BuildPlatformTargets.FPGA, path2build=tmp_path)
        )
    assert not list(tmp_path.iterdir())


def test_sequential_create_design_needs_a_quantized_run(tmp_path: Path) -> None:
    pipeline = PreprocessingSequential(Recorder())
    with pytest.raises(ValueError, match="input format is unknown"):
        pipeline.create_design(
            settings=CreateSequentialSettings(target=BuildPlatformTargets.FPGA, path2build=tmp_path)
        )


@pytest.mark.parametrize("target", [BuildPlatformTargets.FPGA, BuildPlatformTargets.MCU])
def test_sequential_create_design_uses_format_of_last_run(
    tmp_path: Path, target: BuildPlatformTargets
) -> None:
    cic = DownSampling(
        DownSamplingSettings(
            method=DownSamplingTargets.CIC, sampling_rate=1e3, num_stages=2, dsr=4, poly_order=2
        )
    )
    recorder = Recorder()
    pipeline = PreprocessingSequential(cic, recorder)
    pipeline(np.arange(16), 1e3, total_bits=8, is_signed=False)
    pipeline.create_design(settings=CreateSequentialSettings(target=target, path2build=tmp_path))
    assert recorder.built == (13, True)
