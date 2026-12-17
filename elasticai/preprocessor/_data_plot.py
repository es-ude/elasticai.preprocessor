from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from pyxdf import load_xdf


@dataclass
class Data:
    sampling_rate: float
    channel_id: list[int]
    time: np.ndarray
    data: np.ndarray


def load_smatable_data(path2data: Path, scale=1.65 / 2**17 / 40, offset: float = 0.0) -> Data:
    # Download the data here to local folder: https://zenodo.org/records/20408458
    used_channels = [1, 4, 6, 8]
    streams, _ = load_xdf(
        filename=path2data.as_posix(),
        dejitter_timestamps=True,
        synchronize_clocks=False,
    )
    stream = next(
        stream
        for stream in streams
        if np.asarray(stream["time_series"]).ndim == 2 and np.asarray(stream["time_series"]).shape[1] >= 9
    )
    return Data(
        sampling_rate=float(stream["info"]["nominal_srate"][0]),
        channel_id=used_channels,
        time=np.asarray(stream["time_stamps"] - stream["time_stamps"][0], dtype=np.float32),
        data=offset + scale * np.asarray(stream["time_series"][:, used_channels], dtype=np.float32).T,
    )


def ticks_with_zero(vmin, vmax, n: int = 7):
    vmin = min(vmin, 0)
    vmax = max(vmax, 0)
    span = vmax - vmin
    if span == 0:
        return np.array([0])

    n_pos = int(round((n - 1) * vmax / span))
    n_neg = (n - 1) - n_pos
    neg = np.linspace(vmin, 0, n_neg + 1) if n_neg > 0 else np.array([0.0])
    pos = np.linspace(0, vmax, n_pos + 1) if n_pos > 0 else np.array([0.0])
    ticks = np.unique(np.concatenate([neg, pos]))
    ticks = 2 * np.round(ticks / 2)
    ticks = np.unique(ticks.astype(int))
    if 0 not in ticks:
        ticks = np.sort(np.append(ticks, 0))

    return ticks


def plot_data(
    data_orig: Data,
    data_filt: Data,
    yscale: float = 1e3,
    ylabel_out: str = "Filtered [mV]",
    path2save: Path | None = None,
    xlabel_out: str = "Time / s",
) -> None:
    """Plotting the original data (top) and the processed data (bottom) of the four channels
    :param data_orig:   Original data
    :param data_filt:   Processed data, its time axis is used for the bottom row
    :param yscale:      Scaling factor of the processed data
    :param ylabel_out:  Label of the y-axis of the processed data
    :param path2save:   Path of the saved figure, None: showing the figure
    :param xlabel_out:  Label of the x-axis of the processed data. Another label than time: the rows do not share
                        the x-axis (e.g. for a spectrum)
    """
    num_rows = 2
    num_cols = 4
    scaley = 1e3
    sharex = True if xlabel_out == "Time / s" else "row"
    _, axs = plt.subplots(num_rows, num_cols, sharex=sharex, sharey="row")

    for idx, (raw_orig, raw_filt) in enumerate(zip(data_orig.data, data_filt.data)):
        ysel = idx % num_cols
        axs[0, 0].set_ylabel("Original [mV]")
        axs[0, 0].set_xlim([data_orig.time[0], data_orig.time[-1]])
        axs[0, ysel].plot(
            data_orig.time, scaley * raw_orig, color="k", label=f"CH-{data_orig.channel_id[idx]:02d}"
        )
        axs[0, ysel].grid(True)
        axs[0, ysel].legend(loc="upper right")

        axs[1, 0].set_ylabel(ylabel_out)
        axs[1, 2].set_xlabel(xlabel_out)
        axs[1, ysel].plot(
            data_filt.time, yscale * raw_filt, color="r", label=f"CH-{data_filt.channel_id[idx]:02d}"
        )
        axs[1, ysel].grid(True)
        axs[1, ysel].legend(loc="upper right")

    if sharex is not True:
        axs[1, 0].set_xlim([data_filt.time[0], data_filt.time[-1]])
    _finish_plot(axs, path2save)


def _finish_plot(axs, path2save: Path | None) -> None:
    xmin, xmax = axs[0, 0].get_xlim()
    ymin, ymax = axs[0, 0].get_ylim()
    xticks = ticks_with_zero(xmin, xmax, n=6)
    yticks = ticks_with_zero(ymin, ymax, n=7)
    axs[0, 0].set_xticks(xticks)
    axs[0, 0].set_yticks(yticks)
    plt.tight_layout()

    if path2save is None:
        plt.show()
    else:
        plt.savefig(path2save.absolute().as_posix())


def plot_frames(
    data_orig: Data,
    frames: list[np.ndarray],
    yscale: float = 1e3,
    ylabel_out: str = "Frames [mV]",
    path2save: Path | None = None,
) -> None:
    """Plotting the original data (top) and the overlaid frames / windows of each channel (bottom)
    :param data_orig:   Original data
    :param frames:      List with a numpy array (num_frames, frame_length) for each channel
    :param yscale:      Scaling factor of the frames
    :param ylabel_out:  Label of the y-axis of the frames
    :param path2save:   Path of the saved figure, None: showing the figure
    """
    num_cols = 4
    scaley = 1e3
    _, axs = plt.subplots(2, num_cols, sharex="row", sharey="row")

    for idx, (raw_orig, frame) in enumerate(zip(data_orig.data, frames)):
        ysel = idx % num_cols
        channel = data_orig.channel_id[idx]
        axs[0, 0].set_ylabel("Original [mV]")
        axs[0, 0].set_xlim([data_orig.time[0], data_orig.time[-1]])
        axs[0, ysel].plot(data_orig.time, scaley * raw_orig, color="k", label=f"CH-{channel:02d}")
        axs[0, ysel].grid(True)
        axs[0, ysel].legend(loc="upper right")

        time_frame = 1e3 * np.arange(frame.shape[-1]) / data_orig.sampling_rate
        for num, values in enumerate(np.atleast_2d(frame)):
            label = f"CH-{channel:02d} ({frame.shape[0]}x)" if num == 0 else None
            axs[1, ysel].plot(time_frame, yscale * values, color="r", alpha=0.4, label=label)
        axs[1, 0].set_ylabel(ylabel_out)
        axs[1, 2].set_xlabel("Frame time / ms")
        axs[1, ysel].grid(True)
        axs[1, ysel].legend(loc="lower right", fontsize="small")

    _finish_plot(axs, path2save)
