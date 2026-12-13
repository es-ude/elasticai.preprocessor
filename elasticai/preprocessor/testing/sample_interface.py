"""Helpers for cocotb testbenches of modules with the sample interface.

A rising edge of DO_CALC takes DATA_IN, DATA_VALID is high for one clock cycle when DATA_OUT is new.
The inputs are driven and the outputs are read on falling edges of CLK_SYS, so there is no race with
the rising edge on which the modules work. Latencies are counted in clock cycles: 1 means that
DATA_VALID is set by the same edge which takes the sample.
"""

from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge


async def start_sample_module(dut, inputs: tuple[str, ...] = ("DATA_IN",), period_ns: int = 5) -> None:
    """Starting CLK_SYS, resetting and enabling the module
    :param dut:         Module under test
    :param inputs:      Names of the inputs besides the control signals, they are set to zero
    :param period_ns:   Period of CLK_SYS in ns
    """
    for name in ("RSTN", "EN", "DO_CALC", *inputs):
        getattr(dut, name).value = 0
    cocotb.start_soon(Clock(dut.CLK_SYS, period_ns, unit="ns").start())
    await ClockCycles(dut.CLK_SYS, 4)
    for idx in range(4):
        dut.RSTN.value = idx % 2
        await ClockCycles(dut.CLK_SYS, 2)
    await FallingEdge(dut.CLK_SYS)
    dut.RSTN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    await FallingEdge(dut.CLK_SYS)
    dut.EN.value = 1
    await ClockCycles(dut.CLK_SYS, 2)
    await FallingEdge(dut.CLK_SYS)
    assert not dut.DATA_VALID.value, "DATA_VALID is set without DO_CALC"


async def apply_sample(
    dut, data: int | None = None, cycles: int = 4, signal: str = "DATA_OUT"
) -> tuple[int, Any] | None:
    """One DO_CALC pulse, then the module is watched for a number of clock cycles. Fails if DATA_VALID
    is high in more than one of them or if the output changes after DATA_VALID.
    :param dut:     Module under test
    :param data:    Value for DATA_IN, None keeps the input
    :param cycles:  Number of clock cycles to watch
    :param signal:  Name of the output to read
    :return:        Latency and value of the output at DATA_VALID, None without DATA_VALID
    """
    await FallingEdge(dut.CLK_SYS)
    if data is not None:
        dut.DATA_IN.value = data
    dut.DO_CALC.value = 1
    result = None
    for cycle in range(1, cycles + 1):
        await FallingEdge(dut.CLK_SYS)
        dut.DO_CALC.value = 0
        if dut.DATA_VALID.value:
            assert result is None, f"DATA_VALID is high in cycle {result[0]} and again in cycle {cycle}"
            result = (cycle, getattr(dut, signal).value)
    if result is not None:
        value = getattr(dut, signal).value
        assert value == result[1], f"{signal} changed after DATA_VALID: {result[1]} -> {value}"
    return result


async def calc_sample(dut, data: int | None, latency: int, signal: str = "DATA_OUT") -> Any:
    """Like apply_sample for a module which answers every sample after a fixed number of clock cycles
    :param dut:     Module under test
    :param data:    Value for DATA_IN, None keeps the input
    :param latency: Expected number of clock cycles until DATA_VALID
    :param signal:  Name of the output to read
    :return:        Value of the output at DATA_VALID
    """
    result = await apply_sample(dut, data, latency + 3, signal)
    assert result is not None, f"no DATA_VALID within {latency + 3} clock cycles"
    assert result[0] == latency, f"DATA_VALID after {result[0]} instead of {latency} clock cycles"
    return result[1]
