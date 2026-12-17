from pathlib import Path

import numpy as np

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor._data_plot import Data, load_smatable_data, plot_data
from elasticai.preprocessor.eventdetection import (
    EventDetection,
    EventDetectionSettings,
    EventDetectionTargets,
    EventPreprocessor,
    EventPreprocessorSettings,
    EventPreprocessorsTargets,
)


def process_data(data: Data) -> Data:
    # the event detection compares integer codes: 8 bit, signed
    bitwidth = 8
    limit = 2 ** (bitwidth - 1) - 1
    codes = np.round(data.data / np.max(np.abs(data.data)) * limit).astype(int)

    preprocessor = EventPreprocessor(
        EventPreprocessorSettings(
            method=EventPreprocessorsTargets.Absolute,
            sampling_rate=data.sampling_rate,
            window_size=[1],
            f_filt=[],
        )
    )
    detector = EventDetection(
        EventDetectionSettings(method=EventDetectionTargets.PosHyst, window_size=10, out_invert=False)
    )
    threshold = 25  # in codes, an event starts at 25 + 10 and ends below 25

    events = list()
    for channel in codes:
        comparator_in = preprocessor.forward_float(channel)
        events.append(detector.get_events(xin=comparator_in, threshold=np.full(channel.shape, threshold)))

    detector.create_design(
        target="fpga", bitwidth=bitwidth, id="0", path2save=get_path_to_project("build"), signed=True
    )
    return Data(
        sampling_rate=data.sampling_rate,
        time=data.time,
        data=np.asarray(events, dtype=float),
        channel_id=data.channel_id,
    )


if __name__ == "__main__":
    data_orig = load_smatable_data(
        path2data=get_path_to_project()
        / "smatable-data"
        / "raw-data"
        / "sub-P001"
        / "ses-S001/knock/sub-P001_ses-S001_task-Default_run-001_knock.xdf"
    )
    data_proc = process_data(data_orig)
    plot_data(
        data_orig=data_orig,
        data_filt=data_proc,
        path2save=Path(__file__).parent.absolute() / "example.svg",
        yscale=1.0,
        ylabel_out="Event",
    )
