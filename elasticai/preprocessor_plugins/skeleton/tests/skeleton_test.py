from pathlib import Path

import numpy as np
import pytest

from elasticai.preprocessor.downsampling import DownSampling, DownSamplingSettings, DownSamplingTargets
from elasticai.preprocessor.filter import Filtering, FilterSettings, FilterTargets
from elasticai.preprocessor.filter.filtering import FilterBTypes, FilterFTypes
from elasticai.preprocessor.sequential import CreateSequentialSettings, PreprocessingSequential
from elasticai.preprocessor.waveform import WaveformGenerator
from elasticai.preprocessor_plugins.skeleton import calculate_verilog_hash


def make_filter() -> Filtering:
    return Filtering(
        FilterSettings(FilterTargets.IIR, 1000.0, 2, [100.0], FilterFTypes.Butter, FilterBTypes.Lowpass)
    )


def make_decimator() -> DownSampling:
    return DownSampling(DownSamplingSettings(DownSamplingTargets.Simple, 1000.0, 1, 4, 1))


@pytest.mark.parametrize(
    "modules, dut_type, lock_cycles",
    [
        ([make_filter], 5, 65535),
        ([make_decimator], 8, 256),
        ([make_filter, make_decimator], 8, 256),
    ],
)
def test_type_in_the_header(tmp_path: Path, modules: list, dut_type: int, lock_cycles: int) -> None:
    pipeline = PreprocessingSequential(*(module() for module in modules))
    pipeline(np.arange(32), 1000.0, total_bits=12)
    pipeline.eval()
    pipeline.create_design(CreateSequentialSettings("fpga", tmp_path, add_skeleton=True))

    skeleton = tmp_path / "skeleton_preprocessor.v"
    text = skeleton.read_text()
    assert f"DATA_HEAD = {{4'd{dut_type}, 12'd1," in text
    assert f"localparam integer LOCK_CYCLES = {lock_cycles};" in text
    skeleton.unlink()
    assert f"SKELETON_ID = 64'h{calculate_verilog_hash(tmp_path):016X};" in text


@pytest.mark.parametrize(
    "use_bram, do_opt, player, num_samples",
    [
        (False, False, "WAVEFORM_LUT_FULL_1", 9),
        (False, True, "WAVEFORM_LUT_OPT_1", 33),
        (True, False, "WAVEFORM_RAM_FULL_1", 9),
        (True, True, "WAVEFORM_RAM_OPT_1", 33),
    ],
)
def test_waveform_skeleton(
    tmp_path: Path, use_bram: bool, do_opt: bool, player: str, num_samples: int
) -> None:
    WaveformGenerator(100.0).create_design(
        "SINE_FULL", 9, True, "fpga", 8, "1", tmp_path, use_bram, do_opt, add_skeleton=True
    )
    skeleton = tmp_path / "skeleton_waveform.v"
    text = skeleton.read_text()
    assert f"{player} DUT (" in text and "WAVEFORM_PLAYER DUT" not in text
    assert f"localparam integer NUM_SAMPLES = {num_samples};" in text
    assert f"localparam integer BITWIDTH_RAM = {7 if do_opt else 8};" in text
    assert f"localparam integer USE_RAM = {int(use_bram)};" in text
    skeleton.unlink()
    assert f"SKELETON_ID = 64'h{calculate_verilog_hash(tmp_path):016X};" in text


def test_waveform_skeleton_only_for_fpga(tmp_path: Path) -> None:
    with pytest.raises(AttributeError, match="not supported"):
        WaveformGenerator(100.0).create_design(
            "SINE_FULL", 9, True, "mcu", 8, "1", tmp_path, add_skeleton=True
        )
