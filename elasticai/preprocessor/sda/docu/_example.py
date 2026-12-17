from pathlib import Path

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor._data_plot import Data, load_smatable_data, plot_frames
from elasticai.preprocessor.eventdetection import EventPreprocessorsTargets, FrameAlignmentTargets
from elasticai.preprocessor.sda import SDASettings, SpikeDetection
from elasticai.preprocessor.thresholding import ThresholdTargets


def process_data(data: Data) -> list:
    sets = SDASettings(
        method=EventPreprocessorsTargets.Absolute,
        mode_thr=ThresholdTargets.Constant,
        mode_align=FrameAlignmentTargets.AbsMax,
        dx_sda=[1],
        sampling_rate=data.sampling_rate,
        t_frame_length=0.2,
        t_frame_start=0.05,
        dt_offset=0.1,
        f_filt=[],
    )
    dut = SpikeDetection(settings=sets)
    dut.apply_threshold(20e-3)

    # the number of frames differs between the channels: each channel is processed on its own.
    # There is no hardware design yet.
    frames = list()
    for channel in data.data:
        out = dut(DataTransient(data=channel, sampling_rate=data.sampling_rate))
        frames.append(out.data)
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
        ylabel_out="Frames [mV]",
    )
