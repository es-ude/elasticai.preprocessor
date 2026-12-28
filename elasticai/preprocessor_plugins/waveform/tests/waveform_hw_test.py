from pathlib import Path

import numpy as np
import pytest
from elasticai.fpga_testing import InterfaceRunner
from elasticai.fpga_testing.on_device import HardwareTestFixture
from matplotlib.figure import Figure

from elasticai.preprocessor.waveform import WaveformGenerator

SLOT = 1  # slot 0 is the echo of the template
# Write addresses of SKELETON_WAVEFORM
ADR_WAIT, ADR_FIRST_SAMPLE, ADR_RAM, ADR_RAM_VALUE = range(4)
NUM_READ = 64  # Address range of the board
CLOCK = 25e6


def reconstruct_waveform(quarter: list[int], bitwidth: int, is_signed: bool) -> list[int]:
    """Complete waveform of the optimized modules, which only save the first quarter"""
    half = quarter + quarter[-2::-1]
    offset = 0 if is_signed else 2 ** (bitwidth - 1)
    return [offset + value for value in half + [-value for value in half[1:]]]


def play_waveform(
    device: InterfaceRunner, num_samples: int, wait_cycles: int, is_signed: bool
) -> list[int]:
    device.write_data([wait_cycles], adr_start=ADR_WAIT)
    device.start()
    assert device.wait_until_ready().is_done
    samples = []
    for first in range(0, num_samples, NUM_READ):
        device.write_data([first], adr_start=ADR_FIRST_SAMPLE)
        samples += device.read_data(min(NUM_READ, num_samples - first), is_signed=is_signed)
    return samples


def save_waveform(
    path: Path, name: str, samples: list[int], reference: list[int], wait_cycles: int
) -> None:
    """Saving the played waveform as figure and as table"""
    time = np.arange(len(samples)) * wait_cycles / CLOCK
    np.savetxt(
        path / f"{name}.csv",
        np.transpose([time, samples, reference]),
        ["%.6g", "%d", "%d"],
        ",",
        header="time_s,device,reference",
    )
    figure = Figure(layout="constrained")
    axis = figure.subplots()
    axis.step(1e6 * time, samples, where="post", label="Device")
    axis.plot(1e6 * time, reference, "k.", markersize=3, label="Reference")
    axis.set(xlabel="Time (µs)", ylabel="Value", title=f"{name}, {CLOCK / wait_cycles / 1e3:g} kS/s")
    axis.legend()
    axis.grid()
    figure.savefig(path / f"{name}.svg")


def waveform_bench(
    device: InterfaceRunner,
    use_bram: bool,
    do_opt: bool,
    is_signed: bool,
    bitwidth: int,
    values: list[int],
    path: Path,
) -> None:
    def expected(content: list[int]) -> list[int]:
        return reconstruct_waveform(content, bitwidth, is_signed) if do_opt else content

    waveform = expected(values)
    device.select_device_for_testing(SLOT)
    # Each sample takes WAIT_CYC clock cycles as in the simulation of the module, the RAM delivers the first one directly
    num_periods, num_offset = (len(waveform) - 1, 4) if use_bram else (len(waveform), 3)
    for wait_cycles in (3, 100):
        samples = play_waveform(device, len(waveform), wait_cycles, is_signed)
        save_waveform(path, f"waveform_wait_{wait_cycles}", samples, waveform, wait_cycles)
        assert samples == waveform
        cycles = device.get_dut_config(SLOT).clock_cycles
        assert cycles == num_periods * wait_cycles + num_offset

    if use_bram:
        # New content of the RAM: the same waveform with half of the amplitude
        content = [value // 2 for value in values]
        mask = 2 ** (bitwidth - 1 if do_opt else bitwidth) - 1
        for address, value in enumerate(content):
            device.write_data([address, value & mask], adr_start=ADR_RAM)
        samples = play_waveform(device, len(waveform), 100, is_signed)
        save_waveform(path, "waveform_new_ram", samples, expected(content), 100)
        assert samples == expected(content)


@pytest.mark.hardware
@pytest.mark.parametrize(
    "use_bram, do_opt, is_signed",
    [
        pytest.param(False, False, True, id="lut_full"),
        pytest.param(False, True, True, id="lut_opt_signed"),
        pytest.param(False, True, False, id="lut_opt_unsigned"),
        pytest.param(True, False, True, id="ram_full"),
        pytest.param(True, True, True, id="ram_opt_signed"),
        pytest.param(True, True, False, id="ram_opt_unsigned"),
    ],
)
@pytest.mark.parametrize("bitwidth", [8])
def test_waveform(
    hardware_test_fixture: HardwareTestFixture,
    use_bram: bool,
    do_opt: bool,
    is_signed: bool,
    bitwidth: int,
) -> None:
    """Each sample of the played waveform is equal to the generated one, with two sampling rates.
    The recorded waveforms are saved in build_hw"""
    path2build = hardware_test_fixture.artifact_dir / "generated"
    values = WaveformGenerator(100.0).create_design(
        waveform="SINE_FULL",
        num_params=26 if do_opt else 100,
        is_signed=is_signed,
        target="fpga",
        bitwidth=bitwidth,
        id="1",
        path2save=path2build,
        use_bram=use_bram,
        do_opt=do_opt,
        add_skeleton=True,
    )
    if not use_bram:
        values = values[::-1]  # the LUT is written from the last to the first value
    hardware_test_fixture.add_skeleton(path2build).build()
    path = hardware_test_fixture.result_dir
    hardware_test_fixture.write({"values": values, "path": path}).run(waveform_bench)
