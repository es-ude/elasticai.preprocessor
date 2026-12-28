"""Test cases for the skeleton of this plugin on a real device (or in a simulation of it).

They are handed over to `run_embedded_test` of elasticAI.hw_measurements (needed only for this module):

```python
run_embedded_test(
    device=DeviceEnv6Mini,
    cases={
        ConfigurationID.Preprocessor: partial(PreprocessorCase, samples=x, reference=y),
        ConfigurationID.Filters: partial(FilterCase, design=Filtering(settings)),
    },
)
```
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from elasticai.fpga_testing import ExperimentCase
from elasticai.hw_measurements.plots import get_plot_color, save_figure
from matplotlib import pyplot as plt
from scipy.signal import freqz

from elasticai.preprocessor.filter import Filtering


class _ChainCase[Settings](ExperimentCase[Settings]):
    """Common part of the cases: streaming samples through the chain"""

    def __init__(
        self, device, slot: int, in_signed: bool, out_signed: bool, settings: Settings | None = None
    ) -> None:
        super().__init__(device, slot, settings)
        self._in_signed = in_signed
        self._out_signed = out_signed

    def _stream(self, samples: Sequence[int] | np.ndarray, timeout: float) -> np.ndarray:
        """Sending the samples one after the other, some modules do not have a result for each one
        :param samples:     Integer codes of the input
        :param timeout:     Longest time for one sample in seconds
        :return:            Output codes (num_results, num_outputs)
        """
        results = []
        for sample in samples:
            self.device.write_data(
                [int(sample)], bitwidth=self.header.bitwidth_input, is_signed=self._in_signed
            )
            self.device.start()
            if self.device.wait_until_ready(timeout).is_done:
                results.append(
                    self.device.read_data(
                        self.header.num_outputs,
                        bitwidth=self.header.bitwidth_output,
                        is_signed=self._out_signed,
                    )
                )
        return np.array(results, dtype=np.int64).reshape(-1, self.header.num_outputs)


@dataclass
class SettingsPreprocessor:
    timeout: float  # Longest time for one sample in seconds


class PreprocessorCase(_ChainCase[SettingsPreprocessor]):
    """Comparing a preprocessing chain with the results of the quantized pipeline in Python"""

    name = "preprocessor"

    def __init__(
        self,
        device,
        slot: int,
        samples: Sequence[int] | np.ndarray,
        reference: Sequence[int] | np.ndarray | None = None,
        in_signed: bool = True,
        out_signed: bool = True,
        settings: SettingsPreprocessor | None = None,
    ) -> None:
        """
        :param device:      Device with InterfaceRunner interface
        :param slot:        Slot of the chain in the test environment
        :param samples:     Integer codes of the input
        :param reference:   Output codes of the pipeline for these samples (`PreprocessingSequential` with total_bits)
        :param in_signed:   True if the input codes are signed
        :param out_signed:  True if the output codes are signed
        :param settings:    Settings of the case (default: default_settings())
        """
        super().__init__(device, slot, in_signed, out_signed, settings)
        self._samples = np.asarray(samples)
        self._reference = None if reference is None else np.asarray(reference).flatten()

    def default_settings(self) -> SettingsPreprocessor:
        return SettingsPreprocessor(timeout=1.0)

    def measure(self) -> dict:
        result = {
            "data_in": self._samples,
            "data_out": self._stream(self._samples, self.settings.timeout),
        }
        if self._reference is not None:
            result["data_ref"] = self._reference
        return result

    def check(self, result: dict) -> bool | None:
        if self._reference is None:
            return None
        return np.array_equal(result["data_out"].flatten(), result["data_ref"])

    def plot(self, result: dict, path: Path, block_plot: bool) -> None:
        plt.figure()
        if "data_ref" in result:
            plt.plot(result["data_ref"], marker="o", color=get_plot_color(0), label="Reference")
        plt.plot(result["data_out"].flatten(), marker=".", color=get_plot_color(1), label="Device")
        plt.xlabel("Number of the value")
        plt.ylabel("Value")
        plt.grid()
        plt.legend()
        plt.tight_layout(pad=0.5)
        save_figure(plt, path.as_posix(), "preprocessor", formats=["svg"])
        if block_plot:
            plt.show(block=True)


@dataclass
class SettingsFilter:
    freq_start: float  # Frequencies relative to the sampling rate of the filter
    freq_stop: float
    num_freq: int
    num_periods: (
        int  # Evaluated periods (at least 64 samples), one third more is sent before for the settling
    )
    amplitude: float  # Relative to the full scale of the input
    timeout: float  # Longest time for one sample in seconds


class FilterCase(_ChainCase[SettingsFilter]):
    """Bode diagram of a filter with a frequency sweep, compared with the class `Filtering` of the design"""

    name = "filter"

    def __init__(
        self, device, slot: int, design: Filtering, settings: SettingsFilter | None = None
    ) -> None:
        """
        :param device:      Device with InterfaceRunner interface
        :param slot:        Slot of the filter in the test environment
        :param design:      Filter which has created the design (signed data)
        :param settings:    Settings of the case (default: default_settings())
        """
        super().__init__(device, slot, in_signed=True, out_signed=True, settings=settings)
        self._design = design
        self._sampling_rate = design._settings.sampling_rate

    def default_settings(self) -> SettingsFilter:
        return SettingsFilter(
            freq_start=0.005, freq_stop=0.4, num_freq=11, num_periods=6, amplitude=0.5, timeout=1.0
        )

    def measure(self) -> dict:
        freqs = np.geomspace(self.settings.freq_start, self.settings.freq_stop, self.settings.num_freq)
        data_in = [self._get_waveform(freq) for freq in freqs]
        data_out, data_ref = [], []
        for samples in data_in:
            self.device.stop()  # The filter starts with empty taps
            data_out.append(self._stream(samples, self.settings.timeout).flatten())
            data_ref.append(
                self._design.forward_quant(samples, self.header.bitwidth_input, is_signed=True).astype(
                    np.int64
                )
            )
        coeffs = self._design.get_coeffs()
        return {
            "freq": freqs,
            "data_in": data_in,
            "data_out": data_out,
            "data_ref": data_ref,
            "response": np.array(
                [
                    self._get_response(freq, x, y)
                    for freq, x, y in zip(freqs, data_in, data_out, strict=True)
                ]
            ),
            "response_ref": freqz(coeffs.b, coeffs.a, worN=freqs, fs=1.0)[1],
        }

    def _get_waveform(self, freq: float) -> np.ndarray:
        num_samples = self._get_num_used(freq) * 4 // 3
        amplitude = self.settings.amplitude * (2 ** (self.header.bitwidth_input - 1) - 1)
        return np.round(amplitude * np.sin(2 * np.pi * freq * np.arange(num_samples))).astype(np.int64)

    def _get_num_used(self, freq: float) -> int:
        # High frequencies need more periods for a good resolution, near half of the sampling rate also for separating the
        # frequency from its mirrored one (1 - freq)
        return max(64, round(self.settings.num_periods / freq), round(6 / (1 - 2 * freq)))

    def _get_response(self, freq: float, data_in: np.ndarray, data_out: np.ndarray) -> complex:
        """Gain and phase as complex value, from the part of both signals with this frequency"""
        if len(data_out) != len(data_in):
            return complex(np.nan, np.nan)  # The filter has lost samples
        num_used = self._get_num_used(freq)
        time = np.arange(num_used)
        window = np.hanning(num_used) * np.exp(-2j * np.pi * freq * time)
        return complex(np.sum(data_out[-num_used:] * window) / np.sum(data_in[-num_used:] * window))

    def check(self, result: dict) -> bool:
        return all(
            np.array_equal(out, ref)
            for out, ref in zip(result["data_out"], result["data_ref"], strict=True)
        )

    def plot(self, result: dict, path: Path, block_plot: bool) -> None:
        self._plot_bode(result, path)
        self._plot_time(result, path)
        if block_plot:
            plt.show(block=True)

    def _plot_bode(self, result: dict, path: Path) -> None:
        freq = result["freq"] * self._sampling_rate
        _, (ax_gain, ax_phase) = plt.subplots(2, sharex=True)
        labels = (("response_ref", "Python (design)"), ("response", "Hardware"))
        for idx, (name, label) in enumerate(labels):
            style = {"marker": ".", "color": get_plot_color(idx), "label": label}
            ax_gain.semilogx(freq, 20 * np.log10(np.abs(result[name]) + 1e-12), **style)
            ax_phase.semilogx(freq, np.angle(result[name], deg=True), **style)
        ax_gain.set_ylabel("Gain (dB)")
        ax_phase.set_ylabel("Phase (°)")
        ax_phase.set_xlabel("Frequency (Hz)")
        ax_gain.legend()
        for axis in (ax_gain, ax_phase):
            axis.grid(True)
        plt.tight_layout(pad=0.5)
        save_figure(plt, path.as_posix(), "bode_plot", formats=["svg"])

    def _plot_time(self, result: dict, path: Path) -> None:
        """First samples of up to four frequencies of the sweep, from the lowest to the highest one"""
        num_freq = len(result["freq"])
        signals = {}
        for idx in np.linspace(0, num_freq - 1, min(4, num_freq)).round().astype(int):
            freq = result["freq"][idx]
            num_samples = max(40, round(3 / freq))
            signals[f"{freq * self._sampling_rate:.0f} Hz"] = [
                result[key][idx][:num_samples] for key in ("data_in", "data_out", "data_ref")
            ]
        plot_time_signals(signals, self._sampling_rate, path, "time_plot")


def plot_time_signals(
    signals: Mapping[str, Sequence[Sequence[int] | np.ndarray]],
    sampling_rate: float,
    path: Path,
    name: str,
) -> None:
    """Plotting the samples of a filter over the time, one plot below the other
    :param signals:     Title of each plot with its samples: input, output of the hardware and the one of Python
    :param sampling_rate: Sampling rate in Hz
    :param path:        Folder for saving the figure
    :param name:        Name of the figure
    """
    _, axes = plt.subplots(len(signals), squeeze=False, figsize=(8, 1.2 + 2 * len(signals)))
    for axis, (title, (data_in, data_out, data_ref)) in zip(axes[:, 0], signals.items(), strict=True):
        time = 1e3 * np.arange(len(data_in)) / sampling_rate
        axis.step(time, data_in, where="mid", color="gray", linewidth=0.8, label="Input")
        axis.step(time[: len(data_out)], data_out, where="mid", color=get_plot_color(1), label="Hardware")
        axis.plot(
            time[: len(data_ref)], data_ref, ".", color=get_plot_color(0), markersize=4, label="Python"
        )
        axis.set_title(title, fontsize="medium")
        axis.set_ylabel("Value")
        axis.margins(x=0.01)
        axis.grid(True)
    axes[-1, 0].set_xlabel("Time (ms)")
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, fontsize="small")
    plt.tight_layout(pad=0.5)
    save_figure(plt, path.as_posix(), name, formats=["svg"])
