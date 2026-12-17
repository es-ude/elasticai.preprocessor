from pathlib import Path

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor._data_plot import Data, load_smatable_data, plot_data
from elasticai.preprocessor.referencing import Referencing, ReferencingSettings, ReferencingTargets


def process_data(data: Data) -> Data:
    sets = ReferencingSettings(method=ReferencingTargets.CAR, kernel_size=1)

    # CAR needs all channels at once: the module is called directly and not in a PreprocessingSequential,
    # which processes each channel on its own. There is no hardware design yet.
    dut = Referencing(settings=sets)
    out = dut(DataTransient(data=data.data, sampling_rate=data.sampling_rate))
    return Data(
        sampling_rate=out.sampling_rate,
        time=data.time,
        data=out.data,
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
        ylabel_out="CAR out [mV]",
    )
