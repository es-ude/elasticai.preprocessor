import numpy as np
import pytest

from ._basics import (
    DataTransient,
    DataWaveform,
    PreprocessingModule,
    check_codes,
    get_path_to_project,
    quantize_codes,
    wrap_codes,
)


class _Dummy(PreprocessingModule[DataTransient, DataTransient]):
    def __call__(self, x: DataTransient) -> DataTransient:
        return x

    def forward_float(self, x: np.ndarray) -> np.ndarray:
        return x

    def create_design(self, id: str, **settings) -> None:
        pass


def test_module_train_eval_mode() -> None:
    dut = _Dummy()
    assert dut._training is True
    assert dut.eval() is dut and dut._training is False
    assert dut.train() is dut and dut._training is True
    assert dut.train(False)._training is False
    assert _Dummy()._training is True


def test_path_to_project() -> None:
    checks = ["elasticai", "preprocessor"]
    rslt = get_path_to_project()

    assert rslt.is_dir()
    assert rslt.parts[-1] == f"{checks[0]}.{checks[1]}"


def test_path_to_project_ref() -> None:
    checks = ["elasticai", "preprocessor", "test"]
    rslt = get_path_to_project(new_folder=checks[2])

    assert not rslt.exists()
    assert rslt.parts[-1] == f"{checks[2]}"
    assert rslt.parts[-2] == f"{checks[0]}.{checks[1]}"


@pytest.mark.parametrize(
    "waveform, xpos, label, length, num_samples, is_labeled",
    [
        (np.zeros((3, 10)), np.arange(3), np.array([0, 1, 2]), 10, 3, True),
        (np.zeros((1, 5)), np.array([7]), np.array([0]), 5, 1, True),
        (np.zeros((2, 4)), np.arange(2), np.array([0, 255]), 4, 2, False),
        (np.zeros((2, 4)), np.arange(2), np.array([255, 255]), 4, 2, False),
        (np.zeros((0, 6)), np.array([]), np.array([]), 6, 0, False),
    ],
    ids=["labeled", "single", "partly_unlabeled", "all_unlabeled", "empty"],
)
def test_data_waveform_properties(waveform, xpos, label, length, num_samples, is_labeled):
    data = DataWaveform(data=waveform, xpos=xpos, label=label, sampling_rate=1000.0)

    assert data.length == length
    assert data.num_samples == num_samples
    assert data.is_data_labeled is is_labeled


def test_module_float_input_stays_float() -> None:
    data, total_bits, is_signed = _Dummy()._process(DataTransient(np.array([0.4, 1.6]), 1.0))
    np.testing.assert_array_equal(data, [0.4, 1.6])
    assert total_bits is None and is_signed


def test_module_quantized_input_keeps_format() -> None:
    x = DataTransient(np.array([-8, 0, 7], dtype=np.int8), 1.0, total_bits=4)
    data, total_bits, is_signed = _Dummy()._process(x)
    np.testing.assert_array_equal(data, [-8, 0, 7])
    assert data.dtype == np.int64 and total_bits == 4 and is_signed


def test_quantize_codes_rounds_half_up_and_saturates() -> None:
    data = np.array([-200.0, -1.5, -0.5, 0.5, 1.49, 200.0])
    np.testing.assert_array_equal(quantize_codes(data, 8, True), [-128, -1, 0, 1, 1, 127])
    np.testing.assert_array_equal(quantize_codes(data, 8, False), [0, 0, 0, 1, 1, 200])


@pytest.mark.parametrize(
    "data, error",
    [
        (np.array([0.0, 1.0]), TypeError),
        (np.array([8]), ValueError),
        (np.array([-9]), ValueError),
    ],
)
def test_check_codes_rejects_invalid_data(data: np.ndarray, error: type[Exception]) -> None:
    with pytest.raises(error):
        check_codes(data, 4, True)


def test_wrap_codes_keeps_lower_bits() -> None:
    data = np.array([0, 127, 128, 255, 256, -1, -129])
    assert wrap_codes(data, 8, is_signed=False).tolist() == [0, 127, 128, 255, 0, 255, 127]
    assert wrap_codes(data, 8, is_signed=True).tolist() == [0, 127, -128, -1, 0, -1, 127]


def test_format_of_quantized_runs_is_stored() -> None:
    dut = _Dummy()
    dut._process(DataTransient(np.array([1]), 1e3, total_bits=8))
    dut._process(DataTransient(np.array([1.0]), 1e3))
    assert dut._design_input_format(None, None) == (8, True)
    dut._process(DataTransient(np.array([1]), 1e3, total_bits=12, is_signed=False))
    assert dut._design_input_format(None, None) == (12, False)


def test_eval_mode_fixes_the_stored_format() -> None:
    dut = _Dummy()
    dut._process(DataTransient(np.array([1]), 1e3, total_bits=8))
    dut.eval()
    with pytest.raises(ValueError, match="eval mode"):
        dut._process(DataTransient(np.array([1]), 1e3, total_bits=12))
    assert dut._design_input_format(None, None) == (8, True)


def test_design_input_format_without_run() -> None:
    with pytest.raises(ValueError, match="unknown"):
        _Dummy()._design_input_format(None, None)
    assert _Dummy()._design_input_format(10, None) == (10, True)
