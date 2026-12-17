from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

import numpy as np

from .downsampling import (
    DataTransient,
    DefaultDownSamplingSettings,
    DownSampling,
    DownSamplingSettings,
    DownSamplingTargets,
)

test_settings = DownSamplingSettings(
    method=DownSamplingTargets.Simple, sampling_rate=1000.0, num_stages=5, dsr=10, poly_order=2
)


def inp_samp(time: np.ndarray) -> np.ndarray:
    freq = [4, 20]
    z = 0 * time
    for f in freq:
        z += np.sin(2 * np.pi * f * time)
    return z / len(freq)


class TestDownSampling(TestCase):
    def setUp(self):
        self.sets: DownSamplingSettings = deepcopy(DefaultDownSamplingSettings)
        self.sets.sampling_rate = 2e3
        time = np.linspace(0, 1, int(self.sets.sampling_rate) + 1, endpoint=True, dtype=float)
        self.input = 0.75 * inp_samp(time)

    def test_output_sampling_rate(self):
        self.sets.sampling_rate = 10e3
        self.sets.dsr = 4
        results = DownSampling(self.sets).sampling_rate_out
        self.assertEqual(results, 2.5e3)

    def test_do_simple(self):
        self.sets.method = DownSamplingTargets.Simple
        results = DownSampling(self.sets).forward_float(self.input)
        self.assertEqual(results.size, self.sets.sampling_rate / self.sets.dsr)

    def test_do_simple_with_str(self):
        self.sets.method = "simple"
        self.sets.method = "simple"
        results = DownSampling(self.sets)._do_simple(self.input)
        self.assertEqual(results.size, self.sets.sampling_rate / self.sets.dsr)

    def test_cic_size(self):
        self.sets.method = DownSamplingTargets.CIC
        self.sets.num_stages = 5
        check = int(1 + (self.input.size - 1) / self.sets.dsr)
        results = DownSampling(self.sets).forward_float(self.input)
        self.assertEqual(results.size, check)

    def test_cic_type(self):
        self.sets.num_stages = 5
        results = DownSampling(self.sets)._do_cic(self.input)
        self.assertEqual(type(results), np.ndarray)

    def test_polyphase_one_size(self):
        self.sets.method = DownSamplingTargets.Polyphase
        self.sets.num_stages = 1
        self.sets.dsr = 2
        check = int((self.input.size - 1) / 2)
        results = DownSampling(self.sets).forward_float(self.input)
        self.assertEqual(results.size, check)

    def test_polyphase_one_type(self):
        results = DownSampling(self.sets)._do_decimation_polyphase_order_one(self.input)
        self.assertEqual(type(results), np.ndarray)

    def test_polyphase_two_size(self):
        check = int((self.input.size - 1) / 2)
        results = DownSampling(self.sets)._do_decimation_polyphase_order_two(self.input)
        self.assertEqual(results.size, check)

    def test_polyphase_two_type(self):
        results = DownSampling(self.sets)._do_decimation_polyphase_order_two(self.input)
        self.assertEqual(type(results), np.ndarray)

    def test_do_subsampling_without_augmentation_returns_offset_zero_only(self):
        self.sets.dsr = 3
        self.sets.method = DownSamplingTargets.Subsampling
        data = np.array(
            [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            ]
        )
        dut = DownSampling(self.sets)
        results = dut.do_subsampling(data, augment=False, take_sample=0)

        np.testing.assert_array_equal(
            results,
            np.array(
                [
                    [0, 3, 6, 9],
                    [10, 13, 16, 19],
                ]
            ),
        )

        np.testing.assert_array_equal(
            dut.forward_float(data),
            np.array(
                [
                    [0, 3, 6, 9],
                    [10, 13, 16, 19],
                ]
            ),
        )

        np.testing.assert_array_equal(
            dut(DataTransient(data=data, sampling_rate=self.sets.sampling_rate)).data,
            np.array(
                [
                    [0, 3, 6, 9],
                    [10, 13, 16, 19],
                ]
            ),
        )

    def test_do_subsampling_generates_offset_samples_without_labels(self):
        self.sets.dsr = 3
        data = np.array(
            [
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            ]
        )

        results = DownSampling(self.sets).do_subsampling(data, augment=True)

        np.testing.assert_array_equal(
            results,
            np.array(
                [
                    [0, 3, 6, 9],
                    [10, 13, 16, 19],
                    [1, 4, 7, 0],
                    [11, 14, 17, 0],
                    [2, 5, 8, 0],
                    [12, 15, 18, 0],
                ]
            ),
        )

    def test_do_subsampling_preserves_leading_dimensions(self):
        self.sets.dsr = 2
        data = np.array(
            [
                [[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]],
                [[20, 21, 22, 23, 24], [30, 31, 32, 33, 34]],
            ]
        )

        results = DownSampling(self.sets).do_subsampling(data, augment=True)

        np.testing.assert_array_equal(
            results,
            np.array(
                [
                    [[0, 2, 4], [10, 12, 14]],
                    [[20, 22, 24], [30, 32, 34]],
                    [[1, 3, 0], [11, 13, 0]],
                    [[21, 23, 0], [31, 33, 0]],
                ]
            ),
        )

    def test_do_subsampling_factor_one_returns_input_unchanged(self):
        self.sets.dsr = 1
        data = np.array([[1, 2, 3], [4, 5, 6]])

        results = DownSampling(self.sets).do_subsampling(data, augment=False)

        np.testing.assert_array_equal(results, data)

    def test_do_subsampling_rejects_invalid_downsampling_ratio(self):
        self.sets.dsr = 0
        data = np.array([[1, 2, 3]])

        with self.assertRaisesRegex(ValueError, "dsr must be >= 1"):
            DownSampling(self.sets).do_subsampling(data)

    def test_create_cic_verilog(self):
        sets: DownSamplingSettings = deepcopy(test_settings)
        sets.num_stages = 2
        sets.method = DownSamplingTargets.CIC
        with TemporaryDirectory() as directory:
            path2save = Path(directory)
            path2save.mkdir(parents=True, exist_ok=True)
            DownSampling(sets).set_input_format(16, True).create_design(
                id="0",
                target="fpga",
                path2save=path2save,
            )
            files_available = [
                "cic_0.v",
            ]
            for file in path2save.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_subsampling_verilog(self):
        sets: DownSamplingSettings = deepcopy(test_settings)
        sets.method = DownSamplingTargets.Subsampling
        sets.num_stages = 2
        with TemporaryDirectory() as directory:
            path2save = Path(directory)
            path2save.mkdir(parents=True, exist_ok=True)
            DownSampling(sets).set_input_format(16, True).create_design(
                id="0",
                target="fpga",
                path2save=path2save,
            )
            files_available = [
                "subsampler_0.v",
            ]
            for file in path2save.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_simple_verilog(self):
        sets: DownSamplingSettings = deepcopy(test_settings)
        sets.method = DownSamplingTargets.Simple
        sets.num_stages = 2
        with TemporaryDirectory() as directory:
            path2save = Path(directory)
            path2save.mkdir(parents=True, exist_ok=True)
            DownSampling(sets).set_input_format(16, True).create_design(
                id="0",
                target="fpga",
                path2save=path2save,
            )
            files_available = [
                "downsampler_mean_0.v",
            ]
            for file in path2save.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_polydec_fpga_verilog(self):
        sets: DownSamplingSettings = deepcopy(test_settings)
        sets.method = DownSamplingTargets.Polyphase
        sets.dsr = 4
        with TemporaryDirectory() as directory:
            path2save = Path(directory)
            path2save.mkdir(parents=True, exist_ok=True)

            DownSampling(sets).set_input_format(16, True).create_design(
                id="0",
                target="fpga",
                path2save=path2save,
            )
            files_available = [
                "polydec_fpga_0.v",
            ]
            for file in path2save.glob("*.v"):
                assert file.exists()
                assert file.name in files_available

    def test_create_polydec_asic_verilog(self):
        sets: DownSamplingSettings = deepcopy(test_settings)
        sets.method = DownSamplingTargets.Polyphase
        sets.dsr = 4
        with TemporaryDirectory() as directory:
            path2save = Path(directory)
            path2save.mkdir(parents=True, exist_ok=True)

            DownSampling(sets).set_input_format(16, True).create_design(
                id="0",
                target="asic",
                path2save=path2save,
            )
            files_available = [
                "polydec_asic_0.v",
            ]
            for file in path2save.glob("*.v"):
                assert file.exists()
                assert file.name in files_available


def _quantized(
    method: DownSamplingTargets, data: list, dsr: int, is_signed: bool = True
) -> DataTransient:
    sets = DownSamplingSettings(method=method, sampling_rate=1000.0, num_stages=2, dsr=dsr, poly_order=2)
    x = DataTransient(np.asarray(data), 1000.0, total_bits=8, is_signed=is_signed)
    return DownSampling(sets)(x)


class TestDownSamplingQuantized(TestCase):
    def test_subsampling(self):
        out = _quantized(DownSamplingTargets.Subsampling, [1, 2, 3, 4, 5, 6], 2)
        self.assertEqual(out.data.tolist(), [1, 3, 5])
        self.assertEqual((out.total_bits, out.sampling_rate), (8, 500.0))

    def test_mean_power_of_two_rounds_down(self):
        out = _quantized(DownSamplingTargets.Simple, [1, 2, -1, -2, 3, 4, 4, 4, 9], 4)
        self.assertEqual(out.data.tolist(), [0, 3])

    def test_mean_other_ratio_rounds_towards_zero(self):
        out = _quantized(DownSamplingTargets.Simple, [2, 2, 1, -2, -2, -1], 3)
        self.assertEqual(out.data.tolist(), [1, -1])

    def test_mean_unsigned_is_read_as_signed(self):
        out = _quantized(DownSamplingTargets.Simple, [200, 201], 2, is_signed=False)
        self.assertEqual(out.data.tolist(), [200])

    def test_cic_grows_and_keeps_gain(self):
        out = _quantized(DownSamplingTargets.CIC, [100] * 40, 4)
        self.assertEqual((out.total_bits, out.is_signed), (8 + 1 + 2 * 2, True))
        self.assertEqual(out.data[-1], 100 * 4**2)

    def test_cic_is_float_model_times_gain(self):
        for is_signed, low in [(False, 0), (True, -128)]:
            data = np.random.default_rng(1).integers(low, low + 256, size=60)
            out = _quantized(DownSamplingTargets.CIC, data, 4, is_signed=is_signed)
            sets = DownSamplingSettings(
                method=DownSamplingTargets.CIC, sampling_rate=1000.0, num_stages=2, dsr=4, poly_order=2
            )
            np.testing.assert_array_equal(
                out.data, DownSampling(sets).forward_float(data.astype(float)) * 4**2
            )

    def test_cic_signed_mixed_window(self):
        sets = DownSamplingSettings(
            method=DownSamplingTargets.CIC, sampling_rate=1000.0, num_stages=1, dsr=2, poly_order=2
        )
        out = DownSampling(sets)(DataTransient(np.array([0, 5, -1, 0, 0]), 1000.0, total_bits=8))
        self.assertEqual(out.data.tolist(), [0, 4, 0])

    def test_polyphase_grows(self):
        out = _quantized(DownSamplingTargets.Polyphase, [100] * 16, 2)
        self.assertEqual((out.total_bits, out.is_signed), (8 + 1 + 2, True))
        self.assertEqual(out.data[-1], 100 * 4)

    def test_unsigned_full_scale_needs_the_additional_bit(self):
        out = _quantized(DownSamplingTargets.Polyphase, [255] * 8, 2, is_signed=False)
        self.assertEqual((out.data[-1], out.total_bits, out.is_signed), (4 * 255, 11, True))

    def test_polyphase_signed_uses_binomial_kernel(self):
        out = _quantized(DownSamplingTargets.Polyphase, [1, -1, -128, 5, -3, 7], 2)
        # x[2k+1] + 2*x[2k] + x[2k-1]
        self.assertEqual(out.data.tolist(), [1, -252, 6])

    def test_polyphase_cascade_is_bit_exact(self):
        out = _quantized(DownSamplingTargets.Polyphase, [100] * 16, 4)
        self.assertEqual(out.total_bits, 8 + 1 + 2 * 2)
        self.assertEqual(out.data[-1], 100 * 4**2)
        sets = DownSamplingSettings(
            method=DownSamplingTargets.Polyphase, sampling_rate=1000.0, num_stages=1, dsr=4, poly_order=1
        )
        data = np.array([3, -1, -4, 2, 0, -3, 1, 3])
        out = DownSampling(sets)(DataTransient(data, 1000.0, total_bits=4))
        self.assertEqual((out.data.tolist(), out.total_bits), ([0, 1], 4 + 1 + 2))

    def test_polyphase_rejects_wrong_settings(self):
        for dsr, poly_order in [(3, 2), (1, 2), (4, 3)]:
            sets = DownSamplingSettings(
                method=DownSamplingTargets.Polyphase,
                sampling_rate=1000.0,
                num_stages=1,
                dsr=dsr,
                poly_order=poly_order,
            )
            with self.assertRaises(ValueError):
                DownSampling(sets).forward_float(np.zeros(8))


if __name__ == "__main__":
    main()
