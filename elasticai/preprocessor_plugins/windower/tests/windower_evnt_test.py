from random import randint

import cocotb
import pytest

from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    apply_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.windower.utils import load_and_plugin


def build_testdata(bitwidth: int, samples: int) -> list[int]:
    max_value = 2**bitwidth - 1

    data = [randint(0, max_value) for _ in range(samples)]

    return data


def unpack_window(packed: int, bitwidth: int, samples: int) -> list[int]:
    """Values of a window, the oldest one (highest bits) first"""
    return [(packed >> (idx * bitwidth)) & ((1 << bitwidth) - 1) for idx in reversed(range(samples))]


@cocotb.test()
@eai_testbench
async def windower_evnt_tb(
    dut,
    bitwidth: int,
    samples: int,
    num_shift: int,
    data_in: list[int],
):
    dut.NEXT_RDY.value = 1
    await start_sample_module(dut, inputs=("DATA_IN", "IS_EVNT"))

    events: list[int] = []
    for idx in range(8 * samples):
        value = data_in[idx % samples]
        is_event = idx % 3 == 0
        dut.IS_EVNT.value = int(is_event)
        result = await apply_sample(dut, value)
        if is_event:
            events.append(value)

        is_full = is_event and len(events) % samples == 0
        assert (result is not None) == is_full, f"DATA_VALID of sample {idx}"
        if result is not None:
            assert result[0] == 2, f"latency of sample {idx} is {result[0]}"
            window = unpack_window(result[1].to_unsigned(), bitwidth, samples)
            assert window == events[-samples:], f"window of sample {idx}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("samples", [32])
@pytest.mark.parametrize("num_shift", [4])
def test_template(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
    num_shift: int,
):
    data_in = build_testdata(bitwidth=bitwidth, samples=samples)

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup):
        cocotb_test_fixture.write(
            {
                "data_in": data_in,
            }
        )

        cocotb_test_fixture.set_top_module_name("EVENT_WINDOWER")

        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package(
            "windower",
            "verilog/shift_register.v",
        )
        cocotb_test_fixture.add_srcs_from_package(
            "windower",
            "verilog/windower_evnt.v",
        )

        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "SAMPLES": samples,
                "NUM_SHIFT": num_shift,
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8])
@pytest.mark.parametrize("samples", [32])
@pytest.mark.parametrize("num_shift", [4])
def test_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    samples: int,
    num_shift: int,
):
    data_in = build_testdata(bitwidth=bitwidth, samples=samples)

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"

        load_and_plugin(
            type="windower_evnt",
            id="",
            params={
                "BITWIDTH": bitwidth,
                "SAMPLES": samples,
                "NUM_SHIFT": num_shift,
            },
            packages=["windower"],
            path2save=build_dir,
            add_ringbuffer=False,
        )

        cocotb_test_fixture.write(
            {
                "data_in": data_in,
            }
        )
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.set_top_module_name("EVENT_WINDOWER")
        cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.skip("No Python func available")
def test_build_equal(cocotb_test_fixture: CocotbTestFixture):
    pass
