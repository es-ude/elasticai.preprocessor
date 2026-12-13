from dataclasses import dataclass
from enum import Enum
from logging import Logger, getLogger
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as scft

import elasticai.preprocessor_plugins.filter_data as hw_filters
from elasticai.preprocessor._basics import (
    DataTransient,
    PreprocessingModule,
    reinterpret_as_signed,
    wrap_codes,
)
from elasticai.preprocessor._common_func import CommonDigitalFunctions
from elasticai.preprocessor._plot_helper import (
    get_plot_color,
    get_textsize_paper,
    save_figure,
)
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpConverter, FxpParams


class FilterTargets(Enum):
    IIR = "iir"
    FIR = "fir"


class FilterFTypes(Enum):
    Butter = "butter"
    Cheby1 = "cheby1"
    Cheby2 = "cheby2"
    Ellip = "ellip"
    Bessel = "bessel"


class FilterBTypes(Enum):
    Lowpass = "lowpass"
    SimpleLowpass = "simple_lowpass"
    Highpass = "highpass"
    Bandpass = "bandpass"
    Bandstop = "bandstop"
    Notch = "notch"
    Allpass = "allpass"


@dataclass
class FilterCoeffs:
    """Dataclass with filter coefficients
    Attributes:
        a: List with filter coefficients a
        b: List with filter coefficients b
    """

    a: list
    b: list


@dataclass
class FilterSettings:
    """Configuration class for defining the filter processor
    Attributes:
        method:         TargetsFiler selected filter algorithm [IIR, FIR]
        sampling_rate:  Sampling rate [Hz]
        n_order:        Integer with number of filter order
        f_filt:         List with filter frequencies [Hz] (low/high-pass, all-pass: only one value - rest: two values)
        f_type:         Enum with selected filter structure [
                            'butter',
                            'cheby1',
                            'cheby2',
                            'ellip',
                            'bessel']
        b_type:         Enum with selected filter type [
                            'lowpass',
                            'highpass',
                            'bandpass',
                            'bandstop',
                            'notch',
                            'allpass']
    """

    method: FilterTargets
    sampling_rate: float
    n_order: int
    f_filt: list
    f_type: FilterFTypes
    b_type: FilterBTypes

    @property
    def _num_delay_taps(self) -> int:
        return int(self.sampling_rate / self.f_filt[0])


FilterSettingsDefault = FilterSettings(
    sampling_rate=0.3e3,
    n_order=2,
    f_filt=[0.1, 100],
    method=FilterTargets.IIR,
    f_type=FilterFTypes("butter"),
    b_type=FilterBTypes("bandpass"),
)


class Filtering(CommonDigitalFunctions, PreprocessingModule[DataTransient, DataTransient]):
    __logger: Logger
    _coeff_a: np.ndarray
    _coeff_b: np.ndarray
    _settings: FilterSettings

    def __init__(self, settings: FilterSettings):
        """Class for Emulating Digital Signal Processing on FPGA
        :param settings:        Class for handling the filter stage (using SettingsFilter)
        :return:                None
        """
        super().__init__()
        self.__logger = getLogger(__name__)
        self._settings = settings
        if isinstance(self._settings.method, str):
            self._settings.method = FilterTargets(self._settings.method.lower())
        if isinstance(self._settings.b_type, str):
            self._settings.b_type = FilterBTypes(self._settings.b_type.lower())
        if isinstance(self._settings.f_type, str):
            self._settings.f_type = FilterFTypes(self._settings.f_type.lower())
        self.__process_filter()

    def get_coeffs(self) -> FilterCoeffs:
        """Getting the filter coefficients
        :return:            dataclass FilterCoeffs with filter coefficients
        """
        return FilterCoeffs(
            b=self._coeff_b.tolist(),
            a=self._coeff_a.tolist(),
        )

    def get_coeffs_quantized(self, bit_size: int) -> tuple[FilterCoeffs, FilterCoeffs]:
        """Quantize the coefficients with given bit fraction for adding into hardware designs
        :param bit_size:    Integer with total bitwidth
        :return:            dataclass FilterCoeffs with quantized filter coefficients
        """
        self.define_limits(
            total_bitwidth=bit_size,
            frac_bitwidth=bit_size - (1 if self._settings.method == FilterTargets.IIR else 2),
            bit_signed=True,
        )
        arith = FxpArithmetic(
            FxpParams(
                total_bits=bit_size,
                frac_bits=bit_size - (1 if self._settings.method == FilterTargets.FIR else 2),
                signed=True,
            )
        )
        if self._settings.method == FilterTargets.FIR:
            quant_a = [1.0]
        else:
            quant_a = list(map(arith.cut_as_rational, self._coeff_a.tolist()))
        error_a = self._coeff_a - np.asarray(quant_a)

        quant_b = list(map(arith.cut_as_rational, self._coeff_b.tolist()))
        error_b = self._coeff_b - np.asarray(quant_b)
        return FilterCoeffs(
            b=quant_b,
            a=quant_a,
        ), FilterCoeffs(b=error_b.tolist(), a=error_a.tolist())

    def get_coeffs_verilog_string(self, bitwidth: int, only_half_fir: bool = False) -> str:
        params: FilterCoeffs = self.get_coeffs_quantized(bit_size=bitwidth)[0]
        if self._settings.method == FilterTargets.FIR:
            conv = FxpConverter(FxpParams(total_bits=bitwidth, frac_bits=bitwidth - 1, signed=True))
            used_params = params.b[: int(len(params.b) / 2 + 1)] if only_half_fir else params.b.copy()
            return conv.rational_to_hex_string_array_verilog(used_params)
        else:
            conv = FxpConverter(FxpParams(total_bits=bitwidth, frac_bits=bitwidth - 2, signed=True))
            used_params = params.b.copy()
            used_params.extend([-val for val in params.a[1:]])
            return conv.rational_to_hex_string_array_verilog(used_params)

    def __extract_filter_coeffs_iir(self) -> None:
        frange = np.array(self._settings.f_filt)
        match self._settings.b_type:
            case FilterBTypes.Notch:
                filter = scft.iirnotch(
                    w0=float(self._settings.f_filt[0]),
                    Q=self._settings.n_order,
                    fs=self._settings.sampling_rate,
                )
                self._coeff_b = filter[0]
                self._coeff_a = filter[1]
            case FilterBTypes.Allpass:
                if self._settings.n_order == 1:
                    assert len(self._settings.f_filt) == 1, (
                        "f_filt should have length of 1 with [f_b] value"
                    )
                    val = np.tan(np.pi * frange[0] / self._settings.sampling_rate)
                    iir_c0 = (val - 1) / (val + 1)
                    self._coeff_b = np.array([iir_c0, 1.0])
                    self._coeff_a = np.array([1.0, iir_c0])
                elif self._settings.n_order == 2:
                    assert len(self._settings.f_filt) == 2, (
                        "f_filt should have length of 2 with [f_b, bandwidth] value"
                    )
                    val = np.tan(np.pi * frange[1] / self._settings.sampling_rate)
                    iir_c0 = (val - 1) / (val + 1)
                    iir_c1 = -np.cos(2 * np.pi * frange[0] / self._settings.sampling_rate)
                    self._coeff_b = np.array([-iir_c0, iir_c1 * (1 - iir_c0), 1.0])
                    self._coeff_a = np.array([1.0, iir_c1 * (1 - iir_c0), -iir_c0])
                else:
                    raise NotImplementedError
            case _:
                filter = scft.iirfilter(
                    N=self._settings.n_order,
                    Wn=frange[0] if len(frange) == 1 else frange,
                    fs=self._settings.sampling_rate,
                    ftype=self._settings.f_type.value,
                    btype=self._settings.b_type.value,
                    analog=False,
                    output="ba",
                )
                self._coeff_b = filter[0]
                self._coeff_a = filter[1]

    def __extract_filter_coeffs_fir(self) -> None:
        frange = np.array(self._settings.f_filt)
        self._coeff_a = np.array(1.0)
        match self._settings.b_type:
            case FilterBTypes.Notch:
                assert len(self._settings.f_filt) == 2, (
                    "Size of f_filt should be 2 with [f_notch, bandwidth]"
                )
                freq = [
                    0,
                    frange[0] - frange[1],
                    frange[0],
                    frange[0] + frange[1],
                    self._settings.sampling_rate / 2,
                ]
                gain = [1, 1, 0, 1, 1]

                self._coeff_b = scft.firwin2(
                    numtaps=self._settings.n_order,
                    freq=freq,
                    gain=gain,
                    fs=self._settings.sampling_rate,
                )
            case FilterBTypes.Allpass:
                self._coeff_b = np.array(
                    [
                        1.0 if idx == self._settings._num_delay_taps - 1 else 0.0
                        for idx in range(self._settings._num_delay_taps)
                    ]
                )
            case _:
                if (
                    self._settings.n_order == 1
                    and self._settings.f_filt[0] / self._settings.sampling_rate == 0.5
                ):
                    self._coeff_b = np.array([0.5, 0.5])
                else:
                    self._coeff_b = scft.firwin(
                        numtaps=self._settings.n_order,
                        cutoff=frange,
                        fs=self._settings.sampling_rate,
                        pass_zero=self._settings.b_type.value,
                    )

    def __process_filter(self) -> None:
        match self._settings.method.value:
            case FilterTargets.IIR.value:
                self.__extract_filter_coeffs_iir()
            case FilterTargets.FIR.value:
                self.__extract_filter_coeffs_fir()
            case _:
                raise AttributeError("Wrong method selection")

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        return scft.lfilter(b=self._coeff_b, a=self._coeff_a, x=x)

    def __call__(self, x: DataTransient) -> DataTransient:
        if self._settings.sampling_rate != x.sampling_rate:
            self._settings.sampling_rate = x.sampling_rate
            self.__process_filter()
        data, total_bits, is_signed = self._process(x)
        return DataTransient(
            data=data,
            sampling_rate=x.sampling_rate,
            total_bits=total_bits,
            is_signed=is_signed,
        )

    def forward_quant(self, x: np.ndarray, total_bits: int, is_signed: bool) -> np.ndarray:
        """Forward function for integer codes, behaves like the Verilog designs. These compute signed,
        so unsigned codes >= 2^(total_bits-1) are read as negative numbers.
        IIR filters other than a biquad have no hardware and compute in float.
        :param x:           Numpy array with integer codes (one channel)
        :param total_bits:  Integer with total bitwidth, also used for the coefficients
        :param is_signed:   Boolean if the input codes are signed
        :return:            Numpy array with the output codes
        """
        is_fir = self._settings.method == FilterTargets.FIR
        if is_fir and self._settings.b_type == FilterBTypes.Allpass:
            delay = self._settings._num_delay_taps - 1
            return np.concatenate([np.zeros(delay, dtype=x.dtype), x])[: x.size]

        uses_mac_core = self._uses_mac_core()
        if uses_mac_core:
            coeffs = self.get_coeffs_quantized(bit_size=total_bits)[0]
            if not is_fir and not (len(coeffs.b) == 3 and len(coeffs.a) == 3):
                return super().forward_quant(x, total_bits, is_signed)

        signed = reinterpret_as_signed(x, total_bits, is_signed)
        if uses_mac_core:
            # fraction_width=0: the values of the model are the codes
            out = self._filt_mac_core(signed, total_bits, 0, coeffs.b, coeffs.a)
        else:
            # FIR_SIMPLE_LOW: (x[n] + x[n-1]) / 2, rounded down
            out = (signed + np.concatenate([np.zeros(1, dtype=np.int64), signed])[: signed.size]) >> 1
        return wrap_codes(out, total_bits, is_signed)

    def filt_quantized(
        self,
        xin: np.ndarray,
        total_bitwidth: int,
        fraction_width: int,
        is_signed: bool = True,
    ) -> np.ndarray:
        """Apply filter structure on transient input data
        :param xin:                 Numpy array with transient data
        :param total_bitwidth:      Integer with total bitwidth
        :param fraction_width:      Integer with fraction width
        :param is_signed:           Boolean with whether to sign the coefficients
        :return:                    Numpy array with filtered and quantized data
        """
        self.define_limits(
            bit_signed=is_signed,
            total_bitwidth=total_bitwidth,
            frac_bitwidth=fraction_width,
        )

        if self._settings.method == FilterTargets.FIR and self._settings.b_type == FilterBTypes.Allpass:
            params = self.get_coeffs()
            self._coeff_b = np.asarray(params.b)
            self._coeff_a = np.asarray(params.a)
        else:
            params = self.get_coeffs_quantized(bit_size=total_bitwidth)[0]
            self._coeff_b = np.asarray(params.b)
            self._coeff_a = np.asarray(params.a)

        if self._uses_mac_core():
            return self._filt_mac_core(xin, total_bitwidth, fraction_width, self._coeff_b, self._coeff_a)
        x = self._quantize_fxp(xin)
        x = self.forward_float(x)
        x = self._quantize_fxp(x)
        offset = (x < 0 if not self._settings.b_type == FilterBTypes.Allpass else 0) * 2**-fraction_width
        return x - offset

    def _uses_mac_core(self) -> bool:
        """True if the Verilog design of this filter computes with MAC_CORE"""
        if self._settings.method == FilterTargets.IIR:
            return True
        return not (
            self._settings.b_type == FilterBTypes.Allpass
            or self._settings.f_filt[0] / self._settings.sampling_rate == 0.5
        )

    def _filt_mac_core(
        self,
        xin: np.ndarray,
        total_bitwidth: int,
        fraction_width: int,
        coeff_b: np.ndarray | list,
        coeff_a: np.ndarray | list,
    ) -> np.ndarray:
        """Bit-exact model of the Verilog designs using MAC_CORE (direct form 1, rounding half up)
        :param xin:             Numpy array with transient data
        :param total_bitwidth:  Integer with total bitwidth
        :param fraction_width:  Integer with fraction width of the data
        :param coeff_b:         Quantized numerator coefficients
        :param coeff_a:         Quantized denominator coefficients
        :return:                Numpy array with filtered data
        """
        is_iir = self._settings.method == FilterTargets.IIR
        frac_coeff = total_bitwidth - (2 if is_iir else 1)
        round_half = (1 << frac_coeff) >> 1
        # format of the data, the Verilog designs compute with signed values
        arith = FxpArithmetic(FxpParams(total_bits=total_bitwidth, frac_bits=fraction_width, signed=True))

        def clamp(value: int) -> int:
            return max(min(value, arith.maximum_as_integer), arith.minimum_as_integer)

        weights_b = [round(val * 2**frac_coeff) for val in np.atleast_1d(coeff_b).tolist()]
        weights_a = [round(val * 2**frac_coeff) for val in np.atleast_1d(coeff_a).tolist()[1:]]
        if not is_iir and len(weights_b) % 2 == 1:
            # the design FIR_HALF mirrors the first half of the coefficients
            half = len(weights_b) // 2
            weights_b = weights_b[: half + 1] + weights_b[:half][::-1]

        data_in = [clamp(arith.cut_as_integer(float(val))) for val in xin.tolist()]
        data_out: list[int] = []
        for idx in range(len(data_in)):
            acc = round_half
            acc += sum(weight * data_in[idx - k] for k, weight in enumerate(weights_b) if k <= idx)
            acc -= sum(weight * data_out[idx - k] for k, weight in enumerate(weights_a, 1) if k <= idx)
            data_out.append(clamp(acc >> frac_coeff))
        return np.asarray(data_out) * 2.0**-fraction_width

    def _get_frequency_behaviour(self, num_points: int = 1001) -> tuple[np.ndarray, np.ndarray]:
        if self._settings.method == FilterTargets.IIR:
            frange = np.array(self._settings.f_filt)
            filter = scft.iirfilter(
                N=self._settings.n_order,
                Wn=frange[0] if len(frange) == 1 else frange,
                ftype=self._settings.f_type.value,
                btype=self._settings.b_type.value,
                analog=True,
                output="ba",
            )
            return scft.freqs(b=filter[0], a=filter[1], worN=num_points)
        else:
            return scft.freqs(b=self._coeff_b, a=[1], worN=num_points)

    def plot_freq_response(
        self, num_points: int = 1001, show_plot: bool = True, path2save: str = ""
    ) -> None:
        """Function for plotting the frequency response of desired filter type
        :param num_points:  Number of points to plot
        :param show_plot:   Boolean for showing plot
        :param path2save:   Path to save figure
        """
        w, h = self._get_frequency_behaviour(num_points=num_points)
        f = w / (2 * np.pi) if self._settings.f_filt == "fir" else w

        fig1, ax11 = plt.subplots()
        plt.title("Frequency response")
        amplit_log = 20 * np.log10(np.abs(h))
        plt.semilogx(f, amplit_log, color=get_plot_color(0), label="Gain")
        plt.ylabel(
            r"Amplitude |$H(\omega)$| (dB)",
            size=get_textsize_paper(),
            color=get_plot_color(0),
        )
        plt.xlabel(r"Frequency $f_\mathrm{sig}$ (Hz)", size=get_textsize_paper())
        plt.xlim(left=f[0], right=f[-1])

        ax11.grid(True, which="both", ls="--")
        ax11.twinx()

        phase = np.angle(h, deg=True)
        plt.semilogx(f, phase, color=get_plot_color(1), label="Phase", alpha=0.6)
        plt.ylabel(r"Phase $\alpha$ (°)", size=get_textsize_paper(), color=get_plot_color(1))
        plt.tight_layout()
        if path2save:
            save_figure(plt, path2save, "freq_response")
        plt.show(block=show_plot)

    def plot_grp_delay(self, num_points: int = 1001, show_plot: bool = False) -> None:
        """Plotting the Group Delay of filter
        :param num_points:  Number of points to plot
        :param show_plot:   Boolean for showing plot
        :return:            None
        """
        w, h = self._get_frequency_behaviour(num_points=num_points)
        f = w / (2 * np.pi)
        phase = np.unwrap(np.angle(h)) / np.pi * 180
        grp_dly = -np.diff(phase) / np.diff(w)

        plt.figure()
        plt.semilogx(f[2:], grp_dly[1:], "k", linewidth=1)
        plt.ylabel(r"Group Delay $\tau_\mathrm{grp}$ (s)")
        plt.xlabel(r"Frequency $f_\mathrm{sig}$ (Hz)")
        plt.grid()
        plt.tight_layout()
        plt.show(block=show_plot)

    def create_design(
        self,
        id: str,
        target: str,
        path2save: Path,
        total_bitwidth: int | None = None,
        frac_bitwidth: int = 0,
        is_signed: bool | None = None,
    ) -> None:
        total_bitwidth, is_signed = self._design_input_format(total_bitwidth, is_signed)
        supported_targets = ["mcu", "pc", "fpga"]
        if target.lower() not in supported_targets:
            raise ValueError(f"Target {target} is not supported: only {supported_targets}")
        assert total_bitwidth in range(2, 33), "Bitwidth must be between 2 and 32"
        if target.lower() in ["mcu", "pc"]:
            self._create_design_c(
                id=id,
                bitwidth=total_bitwidth,
                signed=is_signed,
                path2save=path2save,
            )
        else:
            self._create_design_verilog(id=id, bitwidth=total_bitwidth, path2save=path2save, num_mult=1)

    def _create_iir_biquad_verilog(
        self, id: str, bitwidth: int, use_dsp_mult: bool, num_mult: int = 1
    ) -> dict:
        filt_params = self.get_coeffs_verilog_string(bitwidth=bitwidth, only_half_fir=True)
        return {
            "type": "biquad_df1",
            "id": id,
            "params": {
                "BITWIDTH": bitwidth,
                "LENGTH": self._settings.n_order,
                "NUM_MULT": num_mult,
                "FILT_COEFFS": filt_params,
            },
            "add_ringbuffer": False,
            "add_shiftregister": False,
            "add_mac": True,
            "use_dsp_mult": use_dsp_mult,
        }

    def _create_fir_delay_verilog(self, id: str, bitwidth: int) -> dict:
        return {
            "type": "fir_delay",
            "id": id,
            "params": {
                "BITWIDTH": bitwidth,
                "LENGTH": self._settings._num_delay_taps,
            },
            "add_ringbuffer": True,
            "add_shiftregister": False,
            "add_mac": False,
            "use_dsp_mult": False,
        }

    def _create_fir_full_verilog(
        self, id: str, bitwidth: int, use_dsp_mult: bool, num_mult: int = 1
    ) -> dict:
        filt_params = self.get_coeffs_verilog_string(bitwidth=bitwidth, only_half_fir=False)
        return {
            "type": "fir_full",
            "id": id,
            "params": {
                "BITWIDTH": bitwidth,
                "LENGTH": self._settings.n_order,
                "NUM_MULT": num_mult,
                "FILT_COEFFS": filt_params,
            },
            "add_ringbuffer": False,
            "add_shiftregister": True,
            "add_mac": True,
            "use_dsp_mult": use_dsp_mult,
        }

    def _create_fir_half_verilog(
        self, id: str, bitwidth: int, use_dsp_mult: bool, num_mult: int = 1
    ) -> dict:
        filt_params = self.get_coeffs_verilog_string(bitwidth=bitwidth, only_half_fir=True)
        return {
            "type": "fir_half",
            "id": id,
            "params": {
                "BITWIDTH": bitwidth,
                "LENGTH": int(self._settings.n_order / 2) + 1,
                "NUM_MULT": num_mult,
                "FILT_COEFFS": filt_params,
            },
            "add_ringbuffer": False,
            "add_shiftregister": True,
            "add_mac": True,
            "use_dsp_mult": use_dsp_mult,
        }

    def _create_fir_simple_lowpass_verilog(self, id: str, bitwidth: int) -> dict:
        return {
            "type": "fir_low",
            "id": id,
            "params": {"BITWIDTH": bitwidth},
            "add_ringbuffer": False,
            "add_shiftregister": False,
            "add_mac": False,
            "use_dsp_mult": False,
        }

    def _create_design_verilog(self, id: str, bitwidth: int, path2save: Path, num_mult: int = 1) -> None:
        if self._settings.method == FilterTargets.IIR:
            if self._settings.n_order not in [2]:
                raise ValueError(
                    f"IIR filter order {self._settings.n_order} is not supported for biquad filter"
                )
            if self._settings.b_type in [FilterBTypes.SimpleLowpass]:
                raise ValueError(
                    f"IIR filter type {self._settings.b_type} is not supported for biquad filter"
                )
            params = self._create_iir_biquad_verilog(
                id=id, bitwidth=bitwidth, use_dsp_mult=True, num_mult=num_mult
            )
        elif self._settings.method == FilterTargets.FIR:
            if self._settings.b_type not in [FilterBTypes.Allpass]:
                if self._settings.f_filt[0] / self._settings.sampling_rate == 0.5:
                    params = self._create_fir_simple_lowpass_verilog(id, bitwidth)
                elif self._settings.n_order % 2 == 1:
                    params = self._create_fir_half_verilog(id, bitwidth, True, num_mult)
                else:
                    params = self._create_fir_full_verilog(id, bitwidth, True, num_mult)
            else:
                if self._settings.b_type == FilterBTypes.Allpass:
                    params = self._create_fir_delay_verilog(id, bitwidth)
                else:
                    raise ValueError(f"FIR filter type {self._settings.b_type} is not supported")
        else:
            raise ValueError(f"Filter type {self._settings.method} is not supported")

        hw_filters.load_and_plugin(packages=["filter_data"], path2save=path2save, **params)

    def _create_design_c(self, id: str, bitwidth: int, signed: bool, path2save: Path) -> None:
        from elasticai.preprocessor_plugins.filter_data.src import c_compile

        filter_type = self._settings.method
        filter_structure = self._settings.b_type

        if filter_type == FilterTargets.IIR:
            c_compile.build_filter_iir(
                settings=self._settings,
                bitwidth=bitwidth,
                signed=signed,
                filter_id=id,
                path2save=path2save,
                define_path=".",
            )
        elif (
            filter_type == FilterTargets.FIR
            and filter_structure == FilterBTypes.Lowpass
            and self._settings.f_filt[0] / self._settings.sampling_rate == 0.5
        ):
            c_compile.build_filter_simple(
                order=2,
                bitwidth=bitwidth,
                signed=signed,
                filter_id=id,
                path2save=path2save,
                define_path=".",
            )
        elif filter_type == FilterTargets.FIR and filter_structure == FilterBTypes.Allpass:
            c_compile.build_filter_delay(
                settings=self._settings,
                bitwidth=bitwidth,
                signed=signed,
                filter_id=id,
                path2save=path2save,
                define_path=".",
            )
        elif filter_type == FilterTargets.FIR:
            c_compile.build_filter_fir(
                settings=self._settings,
                bitwidth=bitwidth,
                signed=signed,
                do_optimized=len(self._coeff_b) % 2 == 1,
                filter_id=id,
                path2save=path2save,
                define_path=".",
            )
        else:
            raise ValueError(f"Filter type {self._settings.method} is not supported")
