from pathlib import Path
from shutil import which
from uuid import uuid4

import numpy as np
import pytest
from elasticai.equichecker import CompileLoader, compare_values

from elasticai.preprocessor.downsampling import DownSampling, DownSamplingSettings, DownSamplingTargets

pytestmark = pytest.mark.skipif(which("cc") is None, reason="requires a C compiler")

INTEGER_CONFIGS = [
    pytest.param(8, np.int8, "signed char", "short", id="int8"),
    pytest.param(32, np.int32, "signed int", "long long", id="int32"),
]


def _poly_names(take_first_order: bool) -> tuple[str, str]:
    """Return (file_stem, c_function_name) depending on order."""
    if take_first_order:
        return "downsampling_poly_one_0", "calc_do_poly_one_0"
    return "downsampling_poly_two_0", "calc_do_poly_two_0"


@pytest.mark.parametrize("take_first_order", [True, False], ids=["order_one", "order_two"])
@pytest.mark.parametrize("target", ["mcu", "pc"])
def test_create_design_generates_poly_c_files(
    tmp_path: Path, target: str, take_first_order: bool
) -> None:
    downsampler = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=4,
            method=DownSamplingTargets.Polyphase,
            num_stages=1,
            poly_order=1 if take_first_order else 2,
        )
    )
    downsampler.set_input_format(8, True)
    downsampler.create_design(
        target=target,
        id="0",
        path2save=tmp_path,
    )
    stem, _ = _poly_names(take_first_order)
    assert (tmp_path / f"{stem}.c").exists()
    assert (tmp_path / f"{stem}.h").exists()
    assert (tmp_path / "downsampling_poly_template.h").exists()


@pytest.mark.parametrize("take_first_order", [True, False], ids=["order_one", "order_two"])
def test_create_design_rejects_invalid_downsampling_ratio(tmp_path: Path, take_first_order: bool) -> None:
    downsampler = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=0,
            method=DownSamplingTargets.Polyphase,
            num_stages=1,
            poly_order=1 if take_first_order else 2,
        )
    )
    with pytest.raises(ValueError, match="dsr must be >= 1"):
        downsampler.set_input_format(8, True)
        downsampler.create_design(
            target="mcu",
            id="0",
            path2save=tmp_path,
        )


@pytest.mark.parametrize("take_first_order", [True, False], ids=["order_one", "order_two"])
def test_create_design_rejects_downsampling_ratio_not_bin(tmp_path: Path, take_first_order: bool) -> None:
    downsampler = DownSampling(
        DownSamplingSettings(
            sampling_rate=1000.0,
            dsr=3,
            method=DownSamplingTargets.Polyphase,
            num_stages=1,
            poly_order=1 if take_first_order else 2,
        )
    )
    with pytest.raises(ValueError, match=r"dsr must be 2\^n"):
        downsampler.set_input_format(8, True)
        downsampler.create_design(
            target="mcu",
            id="0",
            path2save=tmp_path,
        )


@pytest.mark.simulation
@pytest.mark.parametrize("take_first_order", [True, False], ids=["order_one", "order_two"])
@pytest.mark.parametrize("bitwidth,numpy_dtype,c_type,c_type_out", INTEGER_CONFIGS)
def test_generated_poly_c_matches_python_frame(
    tmp_path: Path,
    bitwidth: int,
    numpy_dtype: type[np.generic],
    c_type: str,
    c_type_out: str,
    take_first_order: bool,
) -> None:
    settings = DownSamplingSettings(
        sampling_rate=1000.0,
        dsr=4,
        method=DownSamplingTargets.Polyphase,
        num_stages=1,
        poly_order=1 if take_first_order else 2,
    )
    downsampler = DownSampling(settings)
    output_dir = tmp_path / "src"
    downsampler.set_input_format(bitwidth, True)
    downsampler.create_design(
        target="mcu",
        id="0",
        path2save=output_dir,
    )

    stem, fn = _poly_names(take_first_order)
    adapter = tmp_path / "adapter.h"
    adapter.write_text(f"_Bool {fn}({c_type} data, {c_type_out} *out);\n")
    loader = CompileLoader(
        headers=str(adapter),
        sources=[str(output_dir / f"{stem}.c")],
        build_dir=str(tmp_path / "cffi-build"),
        module_name=f"downsampling_poly_equivalence_{uuid4().hex}",
    )
    loader.load()

    input_frame = np.arange(8, dtype=numpy_dtype)
    expected_float = downsampler._do_decimation_polyphase(input_frame.astype(float))
    expected = np.array([int(v) for v in expected_float], dtype=np.int64)

    out = loader.ffi().new(f"{c_type_out} *")
    c_results = []
    for sample in input_frame.tolist():
        if loader.get(fn)(sample, out):
            c_results.append(int(out[0]))

    for index, (expected_value, c_value) in enumerate(zip(expected.tolist(), c_results, strict=True)):
        passed, reason = compare_values(int(expected_value), c_value)
        assert passed, f"index={index}: {reason}"


@pytest.mark.simulation
@pytest.mark.parametrize("take_first_order", [True, False], ids=["order_one", "order_two"])
@pytest.mark.parametrize("bitwidth,numpy_dtype,c_type,c_type_out", INTEGER_CONFIGS)
def test_generated_poly_c_matches_python_sinewave(
    tmp_path: Path,
    bitwidth: int,
    numpy_dtype: type[np.generic],
    c_type: str,
    c_type_out: str,
    take_first_order: bool,
) -> None:
    settings = DownSamplingSettings(
        sampling_rate=1000.0,
        dsr=4,
        method=DownSamplingTargets.Polyphase,
        num_stages=1,
        poly_order=1 if take_first_order else 2,
    )
    downsampler = DownSampling(settings)
    output_dir = tmp_path / "src"
    downsampler.set_input_format(bitwidth, True)
    downsampler.create_design(
        target="mcu",
        id="0",
        path2save=output_dir,
    )

    stem, fn = _poly_names(take_first_order)
    adapter = tmp_path / "adapter.h"
    adapter.write_text(f"_Bool {fn}({c_type} data, {c_type_out} *out);\n")
    loader = CompileLoader(
        headers=str(adapter),
        sources=[str(output_dir / f"{stem}.c")],
        build_dir=str(tmp_path / "cffi-build"),
        module_name=f"downsampling_poly_sinewave_{uuid4().hex}",
    )
    loader.load()

    amplitude = 100 if bitwidth == 8 else 10000
    t = np.arange(64) / settings.sampling_rate
    input_frame = (np.sin(2 * np.pi * 10 * t) * amplitude).astype(numpy_dtype)

    expected_float = downsampler._do_decimation_polyphase(input_frame.astype(float))
    expected = np.array([int(v) for v in expected_float], dtype=np.int64)

    out = loader.ffi().new(f"{c_type_out} *")
    c_results = []
    for sample in input_frame.tolist():
        if loader.get(fn)(sample, out):
            c_results.append(int(out[0]))

    for index, (expected_value, c_value) in enumerate(zip(expected.tolist(), c_results, strict=True)):
        passed, reason = compare_values(int(expected_value), c_value)
        assert passed, f"index={index}: {reason}"
