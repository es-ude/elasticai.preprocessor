from pathlib import Path
from shutil import which

import numpy as np
import pytest

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor.filter import Filtering, FilterSettings, FilterTargets
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.filter_data.tests._filter_c_check import check_filter_c_equivalence

pytestmark = pytest.mark.skipif(which("cc") is None, reason="requires a C compiler")

INPUT_DATA = np.array(
    [
        0,
        64,
        -32,
        48,
        -64,
        16,
        32,
        -48,
        64,
        0,
        -16,
        48,
        -32,
        64,
        -64,
        32,
        16,
        -8,
        24,
        -40,
        8,
        0,
        12,
        -20,
        0,
        64,
        -32,
        48,
        -64,
        16,
        32,
        -48,
        64,
        0,
        -16,
        48,
        -32,
        64,
        -64,
        32,
        16,
        -8,
        24,
        -40,
        8,
        0,
        12,
        -20,
    ],
    dtype=np.int8,
)

INTEGER_CONFIGS = [
    pytest.param(8, np.int8, "signed char", id="int8"),
    pytest.param(32, np.int32, "signed int", id="int32"),
]


@pytest.fixture()
def tmp_path() -> Path:
    path2folder = get_path_to_project("build_test") / "fir_delay"
    path2folder.mkdir(parents=True, exist_ok=True)
    yield path2folder


@pytest.mark.parametrize("target", ["mcu", "pc"])
def test_build(tmp_path: Path, target: str) -> None:
    settings = FilterSettings(
        method=FilterTargets("fir"),
        sampling_rate=1000.0,
        n_order=4,
        f_filt=[50.0],
        f_type="butter",
        b_type="allpass",
    )

    backup = tmp_path / f"build_{target}"
    backup.mkdir(parents=True, exist_ok=True)
    with temporary_directory(backup) as tmpdir:
        Filtering(settings).set_input_format(8, True).create_design(
            target=target, id="0", path2save=tmpdir
        )
        assert (tmpdir / "filter_fir_delay_0.c").exists()
        assert (tmpdir / "filter_fir_delay_0.h").exists()
        assert (tmpdir / "filter_fir_delay_template.h").exists()


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, numpy_dtype, c_type", INTEGER_CONFIGS)
def test_build_equal(
    tmp_path: Path,
    bitwidth: int,
    numpy_dtype: type[np.generic],
    c_type: str,
) -> None:
    settings = FilterSettings(
        method=FilterTargets("fir"),
        sampling_rate=1000.0,
        n_order=1,
        f_filt=[1000.0 / 21],
        f_type="butter",
        b_type="allpass",
    )
    check_filter_c_equivalence(
        settings,
        tmp_path,
        "filter_fir_delay_0.c",
        "filt_fir_delay_0",
        bitwidth,
        numpy_dtype,
        c_type,
        INPUT_DATA,
    )
