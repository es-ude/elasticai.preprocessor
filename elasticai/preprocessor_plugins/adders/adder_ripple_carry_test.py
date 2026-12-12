import random

import cocotb
import pytest
from cocotb.triggers import Timer

from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.testing import CocotbTestFixture, eai_testbench
from elasticai.preprocessor.translation import load_and_build_form_plugin


def adder_model(a: int, b: int, bitwidth: int, signed: bool) -> int:
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth + 1, frac_bits=0, signed=signed))
    return arith.clamp(a + b)


@cocotb.test()
@eai_testbench
async def adder_truthtable(dut, bitwidth: int, is_signed: bool):
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    limits = [arith.minimum_as_integer, arith.maximum_as_integer]
    for _ in range(256):
        A = random.randint(a=limits[0], b=limits[1])
        B = random.randint(a=limits[0], b=limits[1])
        dut.A.value = arith.to_twos(A)
        dut.B.value = arith.to_twos(B)
        await Timer(2, unit="step")
        test_val = adder_model(A, B, bitwidth, is_signed)
        if is_signed:
            assert dut.Q.value.to_signed() == test_val
        else:
            assert dut.Q.value.to_unsigned() == test_val


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [2, 5, 8, 12, 15, 18])
@pytest.mark.parametrize("is_signed", [True])
def test_adder_ripple_carry(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool):
    cocotb_test_fixture.set_top_module_name("ADDER_RIPPLE_CARRY_SIGNED")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package("adders", "verilog/adder_*.v")
    cocotb_test_fixture.run(params={"BITWIDTH": bitwidth}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [8, 10])
@pytest.mark.parametrize("is_signed", [True])
def test_adder_ripple_carry_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool):
    artifact_dir = cocotb_test_fixture.get_artifact_dir()
    build_dir = artifact_dir / "verilog"

    load_and_build_form_plugin(
        type="adder_ripple_carry_signed",
        id=f"{bitwidth}",
        params={"BITWIDTH": bitwidth},
        packages=["adders"],
        path2save=build_dir,
    )
    cocotb_test_fixture.set_top_module_name(f"ADDER_RIPPLE_CARRY_SIGNED_{bitwidth}")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
