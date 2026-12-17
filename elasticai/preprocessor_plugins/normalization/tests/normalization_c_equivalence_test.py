from pathlib import Path
from shutil import which
from uuid import uuid4

import numpy as np
import pytest
from elasticai.equichecker import CompileLoader, compare_values

from elasticai.preprocessor.normalization import (
    DataNormalization,
    DataNormalizationSettings,
    DataNormalizationTargets,
)

pytestmark = pytest.mark.skipif(which("cc") is None, reason="requires a C compiler")

INTEGER_CONFIGS = [
    pytest.param(8, np.int8, "signed char", id="int8"),
    pytest.param(32, np.int32, "signed int", id="int32"),
]


@pytest.mark.parametrize("target", ["mcu", "pc"])
def test_create_design_generates_minmax_c_files(tmp_path: Path, target: str) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("minmax"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)
    normalizer.set_input_format(8, True)
    normalizer.create_design(
        target=target,
        id="0",
        path2save=tmp_path,
    )

    assert (tmp_path / "normalization_minmax_0.c").exists()
    assert (tmp_path / "normalization_minmax_0.h").exists()
    assert (tmp_path / "normalization_minmax_template.h").exists()


@pytest.mark.parametrize("target", ["mcu", "pc"])
def test_create_design_generates_zscore_c_files(tmp_path: Path, target: str) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("zscore"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)
    normalizer.set_input_format(8, True)
    normalizer.create_design(
        target=target,
        id="0",
        path2save=tmp_path,
    )

    assert (tmp_path / "normalization_zscore_0.c").exists()
    assert (tmp_path / "normalization_zscore_0.h").exists()
    assert (tmp_path / "normalization_zscore_template.h").exists()


def test_create_design_rejects_unknown_target(tmp_path: Path) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("minmax"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)

    with pytest.raises(ValueError, match="Target unknown is not supported"):
        normalizer.set_input_format(8, True)
        normalizer.create_design(target="unknown", id="0", path2save=tmp_path)


def test_create_design_rejects_fpga_target(tmp_path: Path) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("minmax"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)

    try:
        normalizer.set_input_format(8, True)
        normalizer.create_design(target="fpga", id="0", path2save=tmp_path)
    except NotImplementedError:
        assert True
    else:
        assert False


def test_create_design_rejects_other_normalization_methods(tmp_path: Path) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("norm"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)

    try:
        normalizer.set_input_format(8, True)
        normalizer.create_design(target="mcu", id="0", path2save=tmp_path)
    except NotImplementedError:
        assert True
    else:
        assert False


@pytest.mark.parametrize("peak_mode", [0, 1, 2])
def test_create_design_minmax_ignores_peak_mode(tmp_path: Path, peak_mode: int) -> None:
    """Minmax always uses the absolute maximum (in Python and C), so peak_mode does not matter"""
    sets = DataNormalizationSettings(method=DataNormalizationTargets("minmax"), peak_mode=peak_mode)
    normalizer = DataNormalization(settings=sets)
    normalizer.set_input_format(8, True)
    normalizer.create_design(target="mcu", id="0", path2save=tmp_path)
    assert (tmp_path / "normalization_minmax_0.c").exists()
    assert sets.peak_mode == peak_mode


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth,numpy_dtype,c_type", INTEGER_CONFIGS)
def test_generated_minmax_c_matches_python_frames(
    tmp_path: Path,
    bitwidth: int,
    numpy_dtype: type[np.generic],
    c_type: str,
) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("minmax"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)
    output_dir = tmp_path / "src"
    normalizer.set_input_format(bitwidth, True)
    normalizer.create_design(
        target="mcu",
        id="0",
        path2save=output_dir,
    )

    adapter = tmp_path / "adapter.h"
    adapter.write_text(
        f"void normalize_minmax_0(const {c_type} *input, float *output, unsigned int length);\n"
    )
    loader = CompileLoader(
        headers=str(adapter),
        sources=[str(output_dir / "normalization_minmax_0.c")],
        build_dir=str(tmp_path / "cffi-build"),
        module_name=f"normalization_equivalence_{uuid4().hex}",
    )
    loader.load()

    info = np.iinfo(numpy_dtype)
    frames = [
        [info.min, -64, 0, 32, info.max],
        [1, 2, 3, 4],
        [-1, -2, -3, -4],
        [7],
        [0, 0, 0],
        [12, -3, 5, -9, 1, 8, -2],
    ]
    normalize_c = loader.get("normalize_minmax_0")

    for input_values in frames:
        input_frame = np.array(input_values, dtype=numpy_dtype)
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = normalizer.forward_float(input_frame.astype(np.float32))
        c_input = loader.ffi().new(f"{c_type}[]", input_frame.tolist())
        c_output = loader.ffi().new("float[]", len(input_frame))

        normalize_c(c_input, c_output, len(input_frame))

        for index, (expected_value, c_value) in enumerate(zip(expected, c_output, strict=True)):
            passed, reason = compare_values(float(expected_value), float(c_value))
            assert passed, f"frame={input_values}, index={index}: {reason}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth,numpy_dtype,c_type", INTEGER_CONFIGS)
def test_generated_zscore_c_matches_python_frames(
    tmp_path: Path,
    bitwidth: int,
    numpy_dtype: type[np.generic],
    c_type: str,
) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("zscore"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)
    output_dir = tmp_path / "src"
    normalizer.set_input_format(bitwidth, True)
    normalizer.create_design(
        target="mcu",
        id="0",
        path2save=output_dir,
    )

    adapter = tmp_path / "adapter.h"
    adapter.write_text(
        f"void normalize_zscore_0(const {c_type} *input, float *output, unsigned int length);\n"
    )
    loader = CompileLoader(
        headers=str(adapter),
        sources=[str(output_dir / "normalization_zscore_0.c")],
        build_dir=str(tmp_path / "cffi-build"),
        module_name=f"normalization_zscore_equivalence_{uuid4().hex}",
    )
    loader.load()

    info = np.iinfo(numpy_dtype)
    frames = [
        [info.min, -64, 0, 32, info.max],
        [1, 2, 3, 4],
        [-1, -2, -3, -4],
        [7],
        [0, 0, 0],
        [12, -3, 5, -9, 1, 8, -2],
    ]
    normalize_c = loader.get("normalize_zscore_0")

    for input_values in frames:
        input_frame = np.array(input_values, dtype=numpy_dtype)
        with np.errstate(divide="ignore", invalid="ignore"):
            expected = normalizer.forward_float(input_frame.astype(np.float32))
        c_input = loader.ffi().new(f"{c_type}[]", input_frame.tolist())
        c_output = loader.ffi().new("float[]", len(input_frame))

        normalize_c(c_input, c_output, len(input_frame))

        for index, (expected_value, c_value) in enumerate(zip(expected, c_output, strict=True)):
            passed, reason = compare_values(float(expected_value), float(c_value))
            assert passed, f"frame={input_values}, index={index}: {reason}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth,_,c_type", INTEGER_CONFIGS)
def test_generated_minmax_c_accepts_empty_frame(
    tmp_path: Path,
    bitwidth: int,
    _: type[np.generic],
    c_type: str,
) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("minmax"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)
    output_dir = tmp_path / "src"
    normalizer.set_input_format(bitwidth, True)
    normalizer.create_design(
        target="mcu",
        id="0",
        path2save=output_dir,
    )

    adapter = tmp_path / "adapter.h"
    adapter.write_text(
        f"void normalize_minmax_0(const {c_type} *input, float *output, unsigned int length);\n"
    )
    loader = CompileLoader(
        headers=str(adapter),
        sources=[str(output_dir / "normalization_minmax_0.c")],
        build_dir=str(tmp_path / "cffi-build"),
        module_name=f"normalization_empty_{uuid4().hex}",
    )
    loader.load()
    c_input = loader.ffi().new(f"{c_type}[]", [0])
    c_output = loader.ffi().new("float[]", [23.0])

    loader.get("normalize_minmax_0")(c_input, c_output, 0)

    assert float(c_output[0]) == 23.0


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth,_,c_type", INTEGER_CONFIGS)
def test_generated_zscore_c_accepts_empty_frame(
    tmp_path: Path,
    bitwidth: int,
    _: type[np.generic],
    c_type: str,
) -> None:
    sets = DataNormalizationSettings(method=DataNormalizationTargets("zscore"), peak_mode=2)
    normalizer = DataNormalization(settings=sets)
    output_dir = tmp_path / "src"
    normalizer.set_input_format(bitwidth, True)
    normalizer.create_design(
        target="mcu",
        id="0",
        path2save=output_dir,
    )

    adapter = tmp_path / "adapter.h"
    adapter.write_text(
        f"void normalize_zscore_0(const {c_type} *input, float *output, unsigned int length);\n"
    )
    loader = CompileLoader(
        headers=str(adapter),
        sources=[str(output_dir / "normalization_zscore_0.c")],
        build_dir=str(tmp_path / "cffi-build"),
        module_name=f"normalization_zscore_empty_{uuid4().hex}",
    )
    loader.load()
    c_input = loader.ffi().new(f"{c_type}[]", [0])
    c_output = loader.ffi().new("float[]", [23.0])

    loader.get("normalize_zscore_0")(c_input, c_output, 0)

    assert float(c_output[0]) == 23.0
