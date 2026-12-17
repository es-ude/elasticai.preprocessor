from pathlib import Path

from matplotlib import pyplot as plt

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor.waveform import WaveformGenerator

WAVEFORMS = ["RECT_FULL", "SINE_FULL", "TRI_FULL", "SAW_POS", "SINE_HALF", "LIN_RISE", "GAUSS", "EAP"]


def generate_data(sampling_rate: float) -> dict:
    dut = WaveformGenerator(sampling_rate=sampling_rate)
    signals = dict()
    for waveform in WAVEFORMS:
        signals[waveform] = dut.generate_waveform(
            time_points=[1e-3],
            time_duration=[2e-3],
            waveform_select=[waveform],
            polarity_cathodic=[False],
        )
    # the full sine as look-up table for the FPGA (8 bit, signed, 32 values)
    dut.create_design(
        waveform="SINE_FULL",
        num_params=32,
        is_signed=True,
        target="fpga",
        bitwidth=8,
        id="0",
        path2save=get_path_to_project("build"),
    )
    return signals


def plot_waveforms(signals: dict, path2save: Path | None = None) -> None:
    _, axs = plt.subplots(2, 4, sharex=True, sharey=True)
    for ax, waveform in zip(axs.flat, WAVEFORMS):
        signal = signals[waveform]
        ax.plot(1e3 * signal.time, signal.signal, color="k")
        ax.set_title(waveform, fontsize="small")
        ax.grid(True)
    axs[0, 0].set_ylabel("Amplitude")
    axs[1, 0].set_ylabel("Amplitude")
    axs[1, 2].set_xlabel("Time / ms")
    plt.tight_layout()
    if path2save is None:
        plt.show()
    else:
        plt.savefig(path2save.absolute().as_posix())


if __name__ == "__main__":
    data = generate_data(sampling_rate=20e3)
    plot_waveforms(data, path2save=Path(__file__).parent.absolute() / "example.svg")
