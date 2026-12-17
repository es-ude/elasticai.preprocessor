from dataclasses import dataclass, replace
from logging import Logger, getLogger
from pathlib import Path

import numpy as np

from elasticai.preprocessor._basics import (
    DataTransient,
    DataWaveform,
    PreprocessingModule,
    check_codes,
    quantize_codes,
)
from elasticai.preprocessor.eventdetection import (
    EventDetection,
    EventDetectionSettings,
    EventDetectionTargets,
    EventPreprocessor,
    EventPreprocessorSettings,
    EventPreprocessorsTargets,
    FrameAligner,
    FrameAlignmentSettings,
    FrameAlignmentTargets,
)
from elasticai.preprocessor.thresholding import (
    Thresholding,
    ThresholdSettings,
    ThresholdTargets,
)


@dataclass
class SDASettings:
    """Configuration class for defining the Spike Detection Algorithm (SDA)
    Attributes:
        method:         TargetsEventPreprocessors: Applied spike detection algorithm (SDA) on transient signal [
                            normal,
                            absolute,
                            Non-Linear Energy Operator (NEO) or Teager-Kaiser-Operator (dx_sda = 1 or kNEO with dx_sda > 1),
                            Multiresolution Teager Energy Operator (MTEO),
                            absolute difference operator (ADO),
                            enhanced energy-derivation operator (eED),
                            amplitude slope operator (ASO, k for window size, and f_hp as additional float arg),
                            spike band-power estimation [Nason et al., 2020] (SBP, using f_bp with two values as additional arg)]
        mode_thr:       TargetsThreshold [
                            Constant: constant given value,
                            AbsoluteMean: absolute mean value,
                            MedinanAbsoluteDeviation: mad,
                            MovingAverage: mavg,
                            MovingAverageAbsolute: mavg_abs: absolute mean absolute value,
                            RmsNorm: rms_norm: Root-Mean-Squared,
                            RmsBlackrock: 'rms_black': RMS method used in Blackrock Neurotechnology Systems,
                            Welford: 'welford': Welford Online Algorithm for STD Calculation]
        mode_align:     TargetsFrameAlignment Aligning mode of the detected spike frames [
                            Normal = "none"
                            Max = "max"
                            Min = "min"
                            PositiveTurning = "ptp"
                            NegativeTurning = "ntp"
                            AbsMax = "absmax"
                            AbsMin = "absmin"]
        sampling_rate:  Sampling rate [Hz]
        dx_sda:         Position difference for extracting SDA method. Configuration with length(x) == 1: with dX = 1 --> NEO, dX > 1 --> k-NEO
        t_frame_length: Floating value with total window length [s]
        t_frame_start:  Floating value with time point for aligned position [s]
        dt_offset:      Time offset for the first larger spike window [neg, pos]
        f_filt:         List with floating of the filter frequencies [Hz]
    """

    method: EventPreprocessorsTargets
    mode_thr: ThresholdTargets
    mode_align: FrameAlignmentTargets
    dx_sda: list
    sampling_rate: float
    t_frame_length: float
    t_frame_start: float
    dt_offset: float
    f_filt: list[float]

    @property
    def get_integer_offset(self) -> int:
        """Getting the integer offset for negative offset in building the spike window"""
        return round(self.dt_offset * self.sampling_rate)

    @property
    def get_integer_spike_frame(self) -> int:
        """Getting the integer for total length of a spike window"""
        return round(self.t_frame_length * self.sampling_rate)

    @property
    def get_integer_spike_start(self) -> int:
        """Getting the integer for starting the aligned method on each spike window"""
        return round(self.t_frame_start * self.sampling_rate)

    @property
    def get_integer_spike_total(self) -> int:
        """Getting the integer for total length of a spike window"""
        return self.get_integer_spike_frame + 2 * self.get_integer_offset


DefaultSDASettings = SDASettings(
    sampling_rate=20e3,
    dx_sda=[1],
    method=EventPreprocessorsTargets("eed"),
    mode_thr=ThresholdTargets("constant"),
    mode_align=FrameAlignmentTargets("min"),
    t_frame_length=1.6e-3,
    t_frame_start=0.4e-3,
    dt_offset=0.1e-3,
    f_filt=[100.0],
)


class SpikeDetection(PreprocessingModule[DataTransient, DataWaveform]):
    _settings: SDASettings
    _threshold: Thresholding
    _events: EventDetection
    _event_pre: EventPreprocessor
    _aligner: FrameAligner
    _logger: Logger

    def __init__(self, settings: SDASettings) -> None:
        """Class SpikeDetection for extracting Spike Waveforms from neural transient input
        :param settings:    Class SettingsSDA for configuring the accelerator
        :return:            None
        """
        super().__init__()
        self._logger: Logger = getLogger(__name__)
        self._settings = settings

        self._threshold = Thresholding(
            settings=ThresholdSettings(
                method=self._settings.mode_thr,
                sampling_rate=self._settings.sampling_rate,
                window_sec=self._settings.t_frame_length,
                thr_val=0,
                do_quant=False,
            )
        )
        self._event_pre = EventPreprocessor(
            settings=EventPreprocessorSettings(
                method=self._settings.method,
                sampling_rate=self._settings.sampling_rate,
                window_size=self._settings.dx_sda,
                f_filt=self._settings.f_filt,
            )
        )
        self._events = EventDetection(
            settings=EventDetectionSettings(
                method=EventDetectionTargets.Normal,
                window_size=1,
                out_invert=False,
            )
        )
        self._aligner = FrameAligner(
            settings=FrameAlignmentSettings(
                method=self._settings.mode_align,
                sampling_rate=self._settings.sampling_rate,
                align_sec=self._settings.t_frame_start,
                offset_sec=self._settings.dt_offset,
            )
        )

    def apply_threshold(self, thr: float | int) -> None:
        self._threshold._settings.thr_val = thr

    def __frame_extraction(
        self, xraw: np.ndarray, xpos: np.ndarray | list, xoffset: int = 0
    ) -> DataWaveform:
        def _in_bounds(start: int, end: int, size: int) -> bool:
            return start >= 0 and end <= size

        offset = self._settings.get_integer_offset
        spike_total = self._settings.get_integer_spike_total
        spike_frame = self._settings.get_integer_spike_frame

        alig_frames = list()
        alig_xpos = list()
        for pos in xpos:
            # Cutting larger frame from transient stream
            x_neg0: int = pos - offset + xoffset
            x_pos0: int = x_neg0 + spike_total
            if not _in_bounds(x_neg0, x_pos0, xraw.size):
                continue
            frame0 = xraw[x_neg0:x_pos0]

            # Cutting aligned frame from transient stream
            aligned_pos = self._aligner.get_aligned_position(frame0)[0]
            x_neg1: int = x_neg0 + aligned_pos
            x_pos1: int = x_neg1 + spike_frame
            if not _in_bounds(x_neg1, x_pos1, xraw.size):
                continue
            frame1 = xraw[x_neg1:x_pos1]

            alig_frames.append(frame1)
            alig_xpos.append(x_neg1)
        return DataWaveform(
            data=np.array(alig_frames),
            xpos=np.array(alig_xpos),
            label=np.full(len(alig_xpos), 255, dtype=np.uint8),
            sampling_rate=self._settings.sampling_rate,
        )

    def _forward_full(self, x: np.ndarray) -> DataWaveform:
        sda = self._event_pre.forward_float(x=x)
        thr = self._threshold.forward_float(x=sda)
        xpos = self._events.get_events_position(xin=sda, threshold=thr)
        return self.__frame_extraction(xraw=x, xpos=xpos, xoffset=0)

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        return self._forward_full(x=x).data

    def train(self, mode: bool = True) -> "SpikeDetection":
        """Switching the module and its thresholding between calibration (train) and fixed threshold (eval)"""
        super().train(mode)
        self._threshold.train(mode)
        return self

    def __call__(self, x: DataTransient) -> DataWaveform:
        self._settings.sampling_rate = x.sampling_rate
        # the building blocks take the sampling rate of the data too
        self._threshold._settings.sampling_rate = x.sampling_rate
        self._event_pre._settings.sampling_rate = x.sampling_rate
        self._aligner._settings.sampling_rate = x.sampling_rate
        if x.total_bits is None:
            return self._forward_full(x.data)
        codes = check_codes(x.data, x.total_bits, x.is_signed)
        out = self._forward_full(codes.astype(np.float64))
        # the frames are cut out of the input data, so they keep its format
        return replace(
            out,
            data=quantize_codes(out.data, x.total_bits, x.is_signed),
            total_bits=x.total_bits,
            is_signed=x.is_signed,
        )

    def get_frames_from_positions(self, xraw: np.ndarray, xpos: np.ndarray, xoffset: int) -> DataWaveform:
        """Function for extracting the spike waveforms from transient input and given position
        :param xraw:    Numpy array with transient input
        :param xpos:    Numpy array with positions where spike waveforms are available (ground truth)
        :param xoffset: Integer for shifting the xpos values
        :return:        Class DataWaveform with waveforms, labels and position
        """
        return self.__frame_extraction(xraw=xraw, xpos=xpos, xoffset=xoffset)

    def create_design(
        self,
        id: str,
        target: str,
        path2save: Path,
    ) -> None:
        raise NotImplementedError
