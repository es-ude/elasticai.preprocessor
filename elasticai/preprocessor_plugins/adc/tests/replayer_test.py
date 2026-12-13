import cocotb
import pytest

from elasticai.preprocessor.testing import (
    CocotbTestFixture,
    calc_sample,
    eai_testbench,
    start_sample_module,
)
from elasticai.preprocessor.translation.cocotb_tmp import temporary_directory
from elasticai.preprocessor_plugins.adc.utils import load_and_plugin
from elasticai.preprocessor_plugins.bram.utils import translate_path_to_int, write_mem_file


@cocotb.test()
@eai_testbench
async def emulator(
    dut,
    bitwidth: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
    check: list[int],
    trgg: list[int],
):
    trgg_avai = "bram_trgg" in dir(dut)
    await start_sample_module(dut, inputs=())

    assert dut.NUM_VALUES.value.to_unsigned() == num_samples
    assert dut.DATA_OUT.value == 0
    assert dut.DATA_END.value == 0

    for idx, expected in enumerate(check):
        out = await calc_sample(dut, None, latency=1)
        assert out.to_unsigned() == expected, f"value {idx}"
        assert int(dut.DATA_END.value) == (idx % num_samples == num_samples - 1), (
            f"DATA_END of value {idx}"
        )
        if trgg_avai:
            assert int(dut.DATA_TRGG.value) == trgg[idx], f"DATA_TRGG of value {idx}"


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, is_signed, num_samples, num_repeat", [(8, True, 12, 2)])
def test_replay_only_data(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
) -> None:
    data = list()
    for _ in range(num_repeat):
        data.extend([val for val in range(num_samples)])

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        path2file = tmpdir / "data" / "replay_data.mem"
        write_mem_file(path=path2file, data=data, bitwidth=bitwidth)

        cocotb_test_fixture.write({"check": data, "trgg": data})
        cocotb_test_fixture.set_top_module_name("REPLAYER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("adc", "verilog/replayer.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "NUM_VALUES": num_samples,
                "PATH2DATA": translate_path_to_int(path2file),
            },
            defines={},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, is_signed, num_samples, num_repeat", [(8, True, 12, 2)])
def test_replay_data_trgg(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
) -> None:
    data = list()
    trgg = list()
    for _ in range(num_repeat):
        data.extend([val for val in range(num_samples)])
        trgg.extend([val % 3 == 0 for val in range(num_samples)])

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "data"
        path2data = build_dir / "replay_data.mem"
        write_mem_file(path=path2data, data=data, bitwidth=bitwidth)
        path2trgg = build_dir / "replay_trgg.mem"
        write_mem_file(path=path2trgg, data=trgg, bitwidth=1)

        cocotb_test_fixture.write({"check": data, "trgg": trgg})

        cocotb_test_fixture.set_top_module_name("REPLAYER")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_package("adc", "verilog/replayer.v")
        cocotb_test_fixture.run(
            params={
                "BITWIDTH": bitwidth,
                "NUM_VALUES": num_samples,
                "PATH2DATA": translate_path_to_int(path2data),
                "PATH2TRGG": translate_path_to_int(path2trgg),
            },
            defines={"ADD_TRIGGER": True},
        )


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth, is_signed, num_samples, num_repeat", [(8, True, 12, 2)])
def test_replay_data_trgg_build(
    cocotb_test_fixture: CocotbTestFixture,
    bitwidth: int,
    is_signed: bool,
    num_samples: int,
    num_repeat: int,
) -> None:
    data = list()
    trgg = list()
    for _ in range(num_repeat):
        data.extend([val for val in range(num_samples)])
        trgg.extend([val % 3 == 0 for val in range(num_samples)])

    backup = cocotb_test_fixture.get_artifact_dir()
    with temporary_directory(backup) as tmpdir:
        build_dir = tmpdir / "verilog"
        path2data = tmpdir / "data" / "replay_data.mem"
        write_mem_file(path=path2data, data=data, bitwidth=bitwidth)
        path2trgg = tmpdir / "data" / "replay_trgg.mem"
        write_mem_file(path=path2trgg, data=trgg, bitwidth=1)

        load_and_plugin(
            type="replayer",
            id="0",
            params={
                "BITWIDTH": bitwidth,
                "NUM_VALUES": num_samples,
                "PATH2DATA": translate_path_to_int(path2data),
                "PATH2TRGG": translate_path_to_int(path2trgg),
                "ADD_TRIGGER": True,
            },
            packages=["adc"],
            path2save=build_dir,
        )

        cocotb_test_fixture.write({"check": data, "trgg": trgg})
        cocotb_test_fixture.set_top_module_name("REPLAYER_0")
        cocotb_test_fixture.clear_srcs()
        cocotb_test_fixture.add_srcs_from_dir(path=tmpdir, glob_pattern="verilog/*.v")
        cocotb_test_fixture.run(
            params={},
            defines={},
        )
