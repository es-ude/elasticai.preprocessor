from pathlib import Path

import numpy as np

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor._data_plot import Data, load_smatable_data, plot_frames
from elasticai.preprocessor.eventdetection import EventPreprocessorsTargets
from elasticai.preprocessor.thresholding import ThresholdTargets
from elasticai.preprocessor.windower import WindowerTargets, WindowSequencer, WindowSettings


def process_data(data: Data) -> list:
    # the windows are cut out of 8 bit codes, so the threshold is given in codes too
    bitwidth = 8
    limit = 2 ** (bitwidth - 1) - 1
    scale = np.max(np.abs(data.data)) / limit
    codes = np.round(data.data / scale).astype(int)

    sets = WindowSettings(
        sampling_rate=data.sampling_rate,
        window_sec=0.25,
        overlap_sec=0.0,
        method_window=WindowerTargets.Event,
        method_thr=ThresholdTargets.Constant,
        method_input=EventPreprocessorsTargets.Absolute,
        pre_time=0.05,
        threshold=60,
    )
    dut = WindowSequencer(settings=sets)

    # the number of windows differs between the channels: each channel is processed on its own
    frames = list()
    for channel in codes:
        out = dut(DataTransient(data=channel, sampling_rate=data.sampling_rate, total_bits=bitwidth))
        frames.append(out.data * scale)
    dut.create_design(id="0", target="mcu", path2save=get_path_to_project("build"))
    return frames


if __name__ == "__main__":
    data_orig = load_smatable_data(
        path2data=get_path_to_project()
        / "smatable-data"
        / "raw-data"
        / "sub-P001"
        / "ses-S001/knock/sub-P001_ses-S001_task-Default_run-001_knock.xdf"
    )
    frames = process_data(data_orig)
    plot_frames(
        data_orig=data_orig,
        frames=frames,
        path2save=Path(__file__).parent.absolute() / "example.svg",
        yscale=1e3,
        ylabel_out="Windows [mV]",
    )
