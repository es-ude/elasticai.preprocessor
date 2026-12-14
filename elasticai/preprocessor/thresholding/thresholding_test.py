from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pytest

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor._basics import DataTransient
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory

from .thresholding import (
    DefaultThresholdSettings,
    Thresholding,
    ThresholdSettings,
    ThresholdTargets,
)

INTEGER_CONFIGS = [
    pytest.param(8, np.int8, "signed char", id="int8"),
    pytest.param(32, np.int32, "signed int", id="int32"),
]

THRESHOLDING_CONFIGS = [
    pytest.param(1000.0, 10e-3, ThresholdTargets.Constant, "thresholding_constant", id="method_constant"),
    pytest.param(1000.0, 10e-3, ThresholdTargets.Welford, "thresholding_welford", id="method_welford"),
    pytest.param(1000.0, 10e-3, ThresholdTargets.MovingAverage, "thresholding_mavg", id="method_mavg"),
    pytest.param(
        512.0, 0.015625, ThresholdTargets.MovingAverage, "thresholding_mavg_pow2", id="method_mavg_pow2"
    ),  # window_length = int(0.015625 * 512) = 8 = 2^3
    pytest.param(
        1000.0,
        10e-3,
        ThresholdTargets.MovingAverageAbsolute,
        "thresholding_mavg_abs",
        id="method_mavg_abs",
    ),
    pytest.param(
        512.0,
        0.015625,
        ThresholdTargets.MovingAverageAbsolute,
        "thresholding_mavg_pow2_abs",
        id="method_mavg_pow2_abs",
    ),  # window_length = 8 = 2^3
]


class SettingsThresholdingTest(TestCase):
    set0: ThresholdSettings = deepcopy(DefaultThresholdSettings)

    def test_window_length(self):
        self.set0.sampling_rate = 1e3
        self.set0.window_sec = 0.1
        self.assertEqual(self.set0.window_length, 100)


class ThresholdingTest(TestCase):
    def setUp(self):
        self.set0: ThresholdSettings = deepcopy(DefaultThresholdSettings)
        t_end = 1.0
        time = np.linspace(start=0, stop=t_end, num=int(t_end * self.set0.sampling_rate), endpoint=True)
        self.signal_in = np.sin(2 * np.pi * time * 10.0)

    def test_indices_event_detection(self):
        stimuli = np.array([3, 4, 5, 18, 19, 20, 33, 34, 35, 37])
        chck = np.array([3, 18, 33, 37])
        rslt = Thresholding(settings=self.set0)._get_values_non_incremented_change(stimuli)
        self.assertEqual(set(rslt), set(chck))

    def test_getting_overview(self):
        dut = Thresholding(settings=self.set0)
        rslt = dut._get_methods()
        assert len(rslt) == 8
        self.assertTrue(ThresholdTargets.Constant.value in rslt)

    def test_constant(self):
        self.set0.method = ThresholdTargets.Constant
        self.set0.thr_val = 0.5

        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        self.assertEqual(np.mean(rslt), self.set0.thr_val)

    def test_abs_mean(self):
        self.set0.method = ThresholdTargets.AbsoluteMean
        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        chck = 1 / np.sqrt(2)
        self.assertLess(np.abs(np.mean(rslt) - chck), 6e-4)

    def test_median_absolute_derivation(self):
        self.set0.method = ThresholdTargets.MedianAbsoluteDeviation
        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        chck = np.zeros_like(rslt) + 1.048301
        np.testing.assert_almost_equal(rslt, chck, decimal=3)

    def test_moving_average(self):
        self.set0.method = ThresholdTargets.MovingAverage
        self.set0.window_sec = 0.2
        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        chck = np.zeros_like(rslt)
        np.testing.assert_almost_equal(rslt[300:], chck[300:], decimal=2)

    def test_moving_absolute_average(self):
        self.set0.method = ThresholdTargets.MovingAverageAbsolute
        self.set0.window_sec = 0.2
        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        chck = np.zeros_like(rslt) + 0.637
        np.testing.assert_almost_equal(rslt[300:], chck[300:], decimal=3)

    def test_root_mean_squared_normal(self):
        self.set0.method = ThresholdTargets.RmsNorm
        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        chck = np.zeros_like(rslt) + 0.70709
        np.testing.assert_almost_equal(rslt, chck, decimal=3)

    def test_root_mean_squared_blackrock(self):
        self.set0.method = ThresholdTargets.RmsBlackrock
        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        chck = np.zeros_like(rslt) + 3.181901
        np.testing.assert_almost_equal(rslt, chck, decimal=2)

    def test_welford(self):
        self.set0.method = ThresholdTargets.Welford
        dut = Thresholding(settings=self.set0)
        rslt = dut.forward_float(self.signal_in)

        assert rslt.size == self.signal_in.size
        chck = np.zeros_like(rslt) + 0.707
        np.testing.assert_almost_equal(rslt[500:], chck[500:], decimal=1)

    def test_create_design_fpga_const(self):
        self.set0.method = ThresholdTargets.Constant
        self.set0.thr_val = 2
        with TemporaryDirectory() as tmpdir:
            path2temp = Path(tmpdir)

            dut = Thresholding(settings=self.set0)
            dut.forward_float(x=self.signal_in)
            dut.set_input_format(12, True)
            dut.create_design(
                id="0",
                target="fpga",
                path2save=path2temp,
            )
            files_available = [
                "const_0.v",
            ]
            for file in path2temp.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_design_fpga_mavg_norm(self):
        self.set0.method = ThresholdTargets.MovingAverage
        self.set0.window_sec = 0.1
        self.set0.sampling_rate = 1e3

        with TemporaryDirectory() as tmpdir:
            path2temp = Path(tmpdir)

            dut = Thresholding(settings=self.set0)
            dut.forward_float(x=self.signal_in)
            dut.set_input_format(12, True)
            dut.create_design(
                id="0",
                target="fpga",
                path2save=path2temp,
            )
            files_available = [
                "mov_avg_norm_0.v",
            ]
            for file in path2temp.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_design_fpga_mavg_shift(self):
        self.set0.method = ThresholdTargets.MovingAverage
        self.set0.window_sec = 0.1
        self.set0.sampling_rate = 1.28e3

        with TemporaryDirectory() as tmpdir:
            path2temp = Path(tmpdir)

            dut = Thresholding(settings=self.set0)
            dut.forward_float(x=self.signal_in)
            dut.set_input_format(12, True)
            dut.create_design(
                id="0",
                target="fpga",
                path2save=path2temp,
            )
            files_available = [
                "mov_avg_pow2_0.v",
            ]
            for file in path2temp.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_design_fpga_mavg_abs_norm(self):
        self.set0.method = ThresholdTargets.MovingAverageAbsolute
        self.set0.window_sec = 0.1
        self.set0.sampling_rate = 1e3

        with TemporaryDirectory() as tmpdir:
            path2temp = Path(tmpdir)

            dut = Thresholding(settings=self.set0)
            dut.forward_float(x=self.signal_in)
            dut.set_input_format(12, True)
            dut.create_design(
                id="0",
                target="fpga",
                path2save=path2temp,
            )
            files_available = [
                "mov_avg_abs_norm_0.v",
            ]
            for file in path2temp.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_design_fpga_mavg_abs_shit(self):
        self.set0.method = ThresholdTargets.MovingAverageAbsolute
        self.set0.window_sec = 0.1
        self.set0.sampling_rate = 1.28e3

        with TemporaryDirectory() as tmpdir:
            path2temp = Path(tmpdir)

            dut = Thresholding(settings=self.set0)
            dut.forward_float(x=self.signal_in)
            dut.set_input_format(12, True)
            dut.create_design(
                id="0",
                target="fpga",
                path2save=path2temp,
            )
            files_available = [
                "mov_avg_abs_pow2_0.v",
            ]
            for file in path2temp.glob("*.v"):
                assert file.exists()
                assert file.name in files_available


@pytest.mark.parametrize("target", ["mcu", "pc"])
@pytest.mark.parametrize("bitwidth,numpy_dtype,c_type", INTEGER_CONFIGS)
@pytest.mark.parametrize("sampling_rate,window_sec,method,c_name", THRESHOLDING_CONFIGS)
def test_create_design_c(
    target: str,
    sampling_rate: float,
    window_sec: float,
    method: ThresholdTargets,
    c_name: str,
    bitwidth: int,
    numpy_dtype,
    c_type: str,
) -> None:
    thresholder = Thresholding(
        ThresholdSettings(
            method=method,
            sampling_rate=sampling_rate,
            window_sec=window_sec,
            thr_val=5,
            do_quant=True,
        )
    )
    backup = get_path_to_project("build_test") / f"{method}"
    with temporary_directory(backup) as tmpdir:
        thresholder.set_input_format(bitwidth, True)
        thresholder.create_design(
            id="0",
            target=target,
            path2save=tmpdir,
        )
        assert (tmpdir / f"{c_name}_0.c").exists()
        assert (tmpdir / f"{c_name}_0.h").exists()
        assert (tmpdir / f"{c_name}_template.h").exists()


def _quantized_thr(method: ThresholdTargets, data: list, window: int = 4, thr_val: float = 0.0):
    settings = ThresholdSettings(
        method=method, sampling_rate=1000.0, window_sec=window * 1e-3, thr_val=thr_val, do_quant=False
    )
    x = DataTransient(np.asarray(data), 1000.0, total_bits=8)
    return Thresholding(settings)(x)


@pytest.mark.parametrize("thr_val, expected", [(10.5, 11), (-5.0, -5), (200.0, -56)])
def test_quantized_constant(thr_val: float, expected: int) -> None:
    out = _quantized_thr(ThresholdTargets.Constant, [0, 1], thr_val=thr_val)
    assert out.data.tolist() == [expected, expected]
    assert (out.total_bits, out.is_signed) == (8, True)


@pytest.mark.parametrize(
    "method, window, data, expected",
    [
        (ThresholdTargets.MovingAverage, 4, [4, 8, -4, -8, -1], [1, 3, 2, 0, -2]),
        (ThresholdTargets.MovingAverage, 3, [4, 5, -20, 1], [1, 3, -3, -4]),
        (ThresholdTargets.MovingAverageAbsolute, 2, [-4, 2, -1], [1, 2, 1]),
    ],
)
def test_quantized_moving_average(
    method: ThresholdTargets, window: int, data: list, expected: list
) -> None:
    assert _quantized_thr(method, data, window=window).data.tolist() == expected
