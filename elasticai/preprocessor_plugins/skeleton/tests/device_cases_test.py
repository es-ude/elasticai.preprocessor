from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("elasticai.fpga_testing")

from elasticai.preprocessor_plugins.skeleton.device_cases import (  # noqa: E402
    FilterCase,
    PreprocessorCase,
    SettingsFilter,
    SettingsPreprocessor,
)
from elasticai.preprocessor_plugins.skeleton.tests.skeleton_test import make_filter  # noqa: E402

BITWIDTH = 12


class FakeDevice:
    """Device with a function as DUT: it gets all samples since the last stop and returns the last result or None"""

    def __init__(self, function) -> None:
        self._function = function
        self.header = SimpleNamespace(num_outputs=1, bitwidth_input=BITWIDTH, bitwidth_output=BITWIDTH)
        self._samples: list[int] = []
        self._result: int | None = None

    def stop(self) -> None:
        self._samples = []

    def write_data(self, values: list[int], bitwidth: int, is_signed: bool) -> None:
        self._samples += values

    def start(self) -> None:
        self._result = self._function(self._samples)

    def wait_until_ready(self, timeout: float) -> SimpleNamespace:
        return SimpleNamespace(is_done=self._result is not None)

    def read_data(self, num_values: int, bitwidth: int, is_signed: bool) -> list[int]:
        return [self._result]


def make_case(monkeypatch, case_class, function, settings, **data):
    """Case without the header of a real device"""

    def init(self, device, slot, _settings) -> None:
        self.device, self.slot = device, slot
        self.header, self.settings = device.header, settings

    monkeypatch.setattr("elasticai.fpga_testing.ExperimentCase.__init__", init)
    return case_class(FakeDevice(function), 2, **data)


@pytest.mark.parametrize(
    "reference, passed", [([4, 8], True), ([4, 7], False), ([4], False), (None, None)]
)
def test_decimator_answers_only_some_samples(
    monkeypatch, tmp_path: Path, reference: list[int] | None, passed: bool | None
) -> None:
    case = make_case(
        monkeypatch,
        PreprocessorCase,
        lambda samples: samples[-1] if len(samples) % 4 == 0 else None,
        SettingsPreprocessor(timeout=1.0),
        samples=np.arange(1, 10),
        reference=reference,
    )
    result = case.measure()
    assert result["data_out"].tolist() == [[4], [8]]
    assert case.check(result) is passed
    case.plot(result, tmp_path, block_plot=False)
    assert list(tmp_path.glob("preprocessor*"))


@pytest.mark.parametrize("error, passed", [(0, True), (1, False)])
def test_filter(monkeypatch, tmp_path: Path, error: int, passed: bool) -> None:
    design = make_filter()

    def run_filter(samples: list[int]) -> int:
        return int(design.forward_quant(np.array(samples), BITWIDTH, is_signed=True)[-1]) + error

    settings = SettingsFilter(0.05, 0.3, num_freq=3, num_periods=6, amplitude=0.5, timeout=1.0)
    case = make_case(monkeypatch, FilterCase, run_filter, settings, design=design)
    result = case.measure()
    assert case.check(result) is passed
    np.testing.assert_allclose(result["response"], result["response_ref"], atol=0.02)
    case.plot(result, tmp_path, block_plot=False)
    assert list(tmp_path.glob("bode_plot*")) and list(tmp_path.glob("time_plot*"))


def test_filter_which_loses_samples(monkeypatch) -> None:
    settings = SettingsFilter(0.05, 0.3, num_freq=2, num_periods=6, amplitude=0.5, timeout=1.0)
    case = make_case(monkeypatch, FilterCase, lambda samples: None, settings, design=make_filter())
    result = case.measure()
    assert not case.check(result)
    assert np.isnan(result["response"]).all()
