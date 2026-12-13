import cocotb
import numpy as np
import pytest

from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.eventdetection import (
    EventDetection,
    EventDetectionSettings,
    EventDetectionTargets,
)
from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    calc_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.mac import load_and_plugin


def get_test_signal() -> tuple[list[int], list[int], list[int]]:
    data_in = [0, 1, 3, 4, 7, 5, 1]
    threshold = [4, 4, 4, 4, 4, 4, 4]
    check = [0, 0, 0, 1, 1, 1, 0]
    return data_in, threshold, check


@cocotb.test()
@eai_testbench
async def unsigned_threshold_test(
    dut,
    bitwidth: int,
    data_in: list[int],
    threshold: list[int],
    check: list[int],
):
    await start_sample_module(dut, inputs=("DATA_IN", "THR"))

    assert len(data_in) == len(check)
    for idx, (val, thr, expected) in enumerate(zip(data_in, threshold, check)):
        dut.THR.value = thr
        out = await calc_sample(dut, val, latency=1)
        assert int(out) == expected, f"sample {idx}: DATA_IN={val}, THR={thr}, expected {expected}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [4])
def test_eventdetection_unsigned_normal_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="eventdetector_normal_unsigned",
            id="0",
            params={"BITWIDTH": bitwidth, "OUT_INVERT": 0},
            packages=["eventdetection"],
            path2save=build_dir,
        )

        data_in, threshold, check = get_test_signal()
        cocotb_test_fixture.write(
            {
                "data_in": data_in,
                "threshold": threshold,
                "check": check,
            }
        )

        cocotb_test_fixture.set_top_module_name("EVENTDETECTOR_NORMAL_UNSIGNED_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [4])
def test_eventdetection_unsigned_sub_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
):
    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="eventdetector_sub_unsigned",
            id="0",
            params={"BITWIDTH": bitwidth, "OUT_INVERT": 0},
            packages=["eventdetection"],
            path2save=build_dir,
        )

        data_in, threshold, check = get_test_signal()
        cocotb_test_fixture.write(
            {
                "data_in": data_in,
                "threshold": threshold,
                "check": check,
            }
        )

        cocotb_test_fixture.set_top_module_name("EVENTDETECTOR_SUB_UNSIGNED_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [4])
def test_eventdetection_unsigned_sub_codesign(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
) -> None:
    sets = EventDetectionSettings(window_size=10, method=EventDetectionTargets.Normal, out_invert=True)
    dut = EventDetection(settings=sets)

    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=False))
    data_in = np.random.randint(
        low=arith.minimum_as_integer, high=arith.maximum_as_integer + 1, size=(100,)
    )
    threshold = np.zeros_like(data_in) + int((arith.maximum_as_integer - arith.minimum_as_integer) / 2)
    expected = dut.get_events(xin=data_in, threshold=threshold)

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.create_design(target="fpga", bitwidth=bitwidth, id="1", path2save=build_dir, signed=False)
        cocotb_test_fixture.write(
            {
                "data_in": data_in.tolist(),
                "threshold": threshold.tolist(),
                "check": expected.tolist(),
            }
        )

        cocotb_test_fixture.set_top_module_name("EVENTDETECTOR_SUB_UNSIGNED_1")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )
