from pathlib import Path

import numpy as np

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor._data_plot import Data, load_smatable_data, plot_data
from elasticai.preprocessor.transformation import (
    Transformation,
    TransformationSettings,
    TransformationTargets,
)


def process_data(data: Data) -> Data:
    sets = TransformationSettings(
        method=TransformationTargets.FFT,
        method_window="hamming",
        sampling_rate=data.sampling_rate,
    )

    # the output is a spectrum (DataSpectral): each channel is transformed on its own.
    # There is no hardware design yet.
    dut = Transformation(settings=sets)
    spectra = [
        dut(DataTransient(data=channel, sampling_rate=data.sampling_rate)) for channel in data.data
    ]
    return Data(
        sampling_rate=data.sampling_rate,
        time=spectra[0].freq,
        data=np.asarray([spectrum.data for spectrum in spectra]),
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
        yscale=1e3,
        ylabel_out="Amplitude [mV]",
        xlabel_out="Frequency / Hz",
    )
