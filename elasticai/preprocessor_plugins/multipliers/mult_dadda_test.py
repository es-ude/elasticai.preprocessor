import cocotb
import pytest
from cocotb.triggers import Timer

import elasticai.preprocessor_plugins.multipliers as multipliers
from elasticai.preprocessor.arithmetic import FxpArithmetic, FxpParams
from elasticai.preprocessor.testing import CocotbTestFixture, eai_testbench
from elasticai.preprocessor.translation import load_and_build_form_plugin
from elasticai.preprocessor_plugins.multipliers.utils import generate_mult_testdata


@cocotb.test()
@eai_testbench
async def mult_truthtable(dut, bitwidth: int, is_signed: bool):
    arith = FxpArithmetic(FxpParams(total_bits=bitwidth, frac_bits=0, signed=is_signed))
    input_a = generate_mult_testdata(arith)
    input_a.extend([arith.minimum_as_integer, arith.maximum_as_integer])
    input_b = generate_mult_testdata(arith)
    input_b.extend([arith.maximum_as_integer, arith.minimum_as_integer])

    arith_mult = FxpArithmetic(FxpParams(total_bits=2 * bitwidth, frac_bits=0, signed=is_signed))
    for a, b in zip(input_a, input_b):
        dut.A.value = a
        dut.B.value = b
        await Timer(2, unit="step")
        if is_signed:
            assert dut.Q.value.to_signed() == arith_mult.clamp(a * b)
        else:
            assert dut.Q.value.to_unsigned() == arith_mult.clamp(a * b)


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [2, 4, 6, 8, 10, 12])
@pytest.mark.parametrize("is_signed", [True])
def test_mult_dadda_signed(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool):
    cocotb_test_fixture.set_top_module_name("MULT_SIGNED")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_package("multipliers", f"verilog/mult_dadda_s{bitwidth}.v")
    cocotb_test_fixture.add_srcs_from_package(multipliers, "verilog/adder_*.v")
    cocotb_test_fixture.run(params={}, defines={})


@pytest.mark.simulation
@pytest.mark.parametrize("bitwidth", [6])
@pytest.mark.parametrize("is_signed", [True])
def test_mult_dadda_build(cocotb_test_fixture: CocotbTestFixture, bitwidth: int, is_signed: bool):
    build_dir = cocotb_test_fixture.get_artifact_dir() / "verilog"

    load_and_build_form_plugin(
        type="mult_lut_signed",
        id=f"{bitwidth}",
        params={"BITWIDTH": bitwidth},
        packages=["multipliers"],
        path2save=build_dir,
    )

    cocotb_test_fixture.set_top_module_name("MULT_SIGNED")
    cocotb_test_fixture.clear_srcs()
    cocotb_test_fixture.add_srcs_from_artifact_dir("verilog/*.v")
    cocotb_test_fixture.run(params={}, defines={})
