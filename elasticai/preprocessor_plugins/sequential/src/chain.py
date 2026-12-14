"""Wiring the generated Verilog modules of a pipeline, each module is described by its own module header"""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stage:
    """One module of the chain
    :param file:        Generated Verilog file of the module
    :param bits_in:     Bitwidth of the input samples
    :param signed_in:   Boolean if the input samples are signed
    :param bits_out:    Bitwidth of the output samples
    """

    file: Path
    bits_in: int
    signed_in: bool
    bits_out: int


@dataclass(frozen=True)
class ModuleHeader:
    """Properties of a module which are relevant for the wiring"""

    name: str
    ports: frozenset[str]
    parameters: dict[str, str]
    # CIC and polyphase take one additional sign bit
    extra_input_bit: bool


def read_header(file: Path) -> ModuleHeader:
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", file.read_text(), flags=re.DOTALL)
    match = re.search(r"\bmodule\s+(\w+)(.*?)\)\s*;", code, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"No module found in {file}")
    name, header = match.group(1), match.group(2)
    ports = re.findall(
        r"\b(?:input|output)\b(?:\s+(?:wire|reg|signed))*\s*(?:\[[^\]]*\])?\s*(\w+)", header
    )
    parameters = dict(re.findall(r"\bparameter\b[^=,]*?(\w+)\s*=\s*([^,\n)]+)", header))
    return ModuleHeader(
        name=name,
        ports=frozenset(ports),
        parameters={key: value.strip() for key, value in parameters.items()},
        extra_input_bit=re.search(r"\[\s*BITWIDTH\s*:\s*0\s*\]\s*DATA_IN\b", header) is not None,
    )


def build_chain(stages: list[Stage]) -> tuple[str, int]:
    """Verilog body of the chain: DO_CALC and DATA_IN go into the first module, the DATA_VALID of a module
    starts the next one
    :param stages:  Modules in the order of processing
    :return:        Tuple with the code and the number of values of the output vector
    """
    if not stages:
        raise ValueError("The chain needs at least one module")

    lines = ["    // --- Start of chain"]
    data, valid, size = "DATA_IN", "DO_CALC", 1
    for idx, stage in enumerate(stages):
        header = read_header(stage.file)
        size_in = size
        if "DATA_IN" not in header.ports and "DO_CALC" in header.ports and idx > 0:
            raise ValueError(f"{header.name} is a data source and has to be the first module")
        if size_in > 1 and "DATA_IN" in header.ports and "NUM_SAMPLES" not in header.parameters:
            raise ValueError(
                f"{header.name} takes single samples, but it gets a window of {size_in} values"
            )

        overrides = []
        if "NUM_SAMPLES" in header.parameters:
            overrides.append(f".NUM_SAMPLES({size_in})")
        elif "NEXT_RDY" in header.ports:
            size = int(header.parameters["SAMPLES"])

        next_data, next_valid = f"data_{idx}", f"valid_{idx}"
        lines.append(f"    wire {next_valid};")
        lines.append(f"    wire [{size * stage.bits_out - 1}:0] {next_data};")

        sample = data
        if header.extra_input_bit:
            sign = f"{data}[{stage.bits_in - 1}]" if stage.signed_in else "1'b0"
            sample = f"{{{sign}, {data}}}"

        connections = {
            "CLK_SYS": "CLK_SYS",
            "RSTN": "RSTN",
            "EN": "EN",
            "DO_CALC": valid,
            "DATA_IN": sample,
            "NEXT_RDY": "1'b1",
            "DATA_VALID": next_valid,
            "DATA_OUT": next_data,
        }
        ports = ", ".join(f".{port}({net})" for port, net in connections.items() if port in header.ports)
        params = f" #({', '.join(overrides)})" if overrides else ""
        lines.append(f"    {header.name}{params} MODULE_{idx} ({ports});")
        if "DATA_VALID" not in header.ports:
            # constant values are valid together with the input
            lines.append(f"    assign {next_valid} = {valid};")
        data, valid = next_data, next_valid

    lines.append(f"    assign DATA_VALID = {valid};")
    lines.append(f"    assign DATA_OUT = {data};")
    lines.append("    // --- End of chain")
    return "\n".join(lines), size
