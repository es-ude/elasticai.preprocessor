import cocotb
import numpy as np
import pytest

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


def build_testdata(
    threshold: int,
    window_size: int,
) -> tuple[list[int], list[int], list[int]]:
    data_in = [
        threshold,
        threshold + window_size - 1,
        threshold + window_size,
        threshold,
        threshold - window_size,
        threshold - window_size - 1,
        threshold,
        threshold + window_size - 1,
        threshold + window_size,
        threshold,
    ]

    check = [
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        1,
        1,
    ]

    thr = [threshold for _ in data_in]

    return data_in, thr, check


@cocotb.test()
@eai_testbench
async def hysteresis_tb(
    dut,
    bitwidth: int,
    data_in: list[int],
    threshold: list[int],
    check: list[int],
):
    await start_sample_module(dut, inputs=("DATA_IN", "THR"))
    assert int(dut.DATA_OUT.value) == int(dut.OUT_INVERT.value), "output after reset"

    for idx, (val, thr, expected) in enumerate(zip(data_in, threshold, check)):
        dut.THR.value = thr
        out = await calc_sample(dut, val, latency=1)
        assert int(out) == expected, f"sample {idx}: DATA_IN={val}, THR={thr}, expected {expected}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
):
    threshold = 100
    window_size = 10

    data_in, thr, check = build_testdata(
        threshold=threshold,
        window_size=window_size,
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write(
            {
                "data_in": data_in,
                "threshold": thr,
                "check": check,
            }
        )
        cocotb_test_fixture.set_top_module_name("EVENTDETECTOR_HYSTERESE_UNSIGNED")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package(
            "eventdetection",
            "verilog/eventdetector_hyst_unsigned.v",
        )
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "THR_ON": window_size,
                "THR_OFF": window_size,
                "OUT_INVERT": 0,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
):
    threshold = 100
    window_size = 10

    data_in, thr, check = build_testdata(
        threshold=threshold,
        window_size=window_size,
    )
    dut = EventDetection(
        EventDetectionSettings(
            window_size=window_size,
            method=EventDetectionTargets.DoubleHyst,
            out_invert=False,
        )
    )

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        dut.create_design(
            target="fpga",
            bitwidth=bitwidth,
            id="",
            path2save=build_dir,
            signed=False,
        )

        cocotb_test_fixture.write(
            {
                "data_in": data_in,
                "threshold": thr,
                "check": check,
            }
        )
        cocotb_test_fixture.set_top_module_name("EVENTDETECTOR_HYST_UNSIGNED")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [6, 8, 12])
def test_equal(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
) -> None:
    threshold = 2 ** (bitwidth - 1)
    window_size = 10

    for vmethod in [EventDetectionTargets.PosHyst]:
        dut = EventDetection(
            EventDetectionSettings(
                window_size=window_size,
                method=vmethod,
                out_invert=True,
            )
        )
        data_in, thr, _ = build_testdata(
            threshold=threshold,
            window_size=window_size,
        )
        data_checked = (
            dut.get_events(
                xin=np.asarray(data_in),
                threshold=np.asarray(thr),
            )
            .astype(int)
            .tolist()
        )

        backup = cocotb_test_fixture.get_artifact_dir()
        with temporary_directory(backup) as tmpdir:
            build_dir = tmpdir / "verilog"

            dut.create_design(
                target="fpga",
                bitwidth=bitwidth,
                id=f"{vmethod.value}",
                path2save=build_dir,
                signed=False,
            )

            cocotb_test_fixture.write(
                {
                    "data_in": data_in,
                    "threshold": thr,
                    "check": data_checked,
                }
            )
            cocotb_test_fixture.set_top_module_name(
                f"EVENTDETECTOR_HYST_UNSIGNED_{vmethod.value.upper()}"
            )
            cocotb_test_fixture.clear_srcs()
            cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
            cocotb_test_fixture.run(
                params={},
                defines={},
            )
