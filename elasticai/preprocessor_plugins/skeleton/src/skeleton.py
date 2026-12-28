from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from elasticai.preprocessor.translation import (
    Code,
    Design,
    TemplateDirector,
    load_and_build_form_plugin,
    read_text,
)
from elasticai.preprocessor_plugins.skeleton.hw_function_id import VerilogHwFunctionIdUpdater

FILE_NAME = "skeleton_preprocessor.v"
FILE_NAME_WAVEFORM = "skeleton_waveform.v"
# Types in the header, see ConfigurationID of elasticAI.hw_measurements
TYPE_FILTER = 5
TYPE_PREPROCESSOR = 8
LOCALPARAMS_WAVEFORM = (
    "BITWIDTH",
    "BITWIDTH_WAIT",
    "BITWIDTH_RAM",
    "SIZE_RAM",
    "NUM_SAMPLES",
    "USE_RAM",
    "OUT_SIGNED",
)


def skeleton_preprocessor(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.skeleton"
    template = (
        TemplateDirector()
        .localparam("BITWIDTH_IN")
        .localparam("BITWIDTH_OUT")
        .localparam("SIZE_OUTPUT")
        .localparam("OUT_SIGNED")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, f"verilog/{FILE_NAME}")))
        .build()
    )
    verilog = template.substitute(
        module_name=impl.name.upper(),
        date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
        **impl.attributes,
    )
    return [(impl.name, verilog)]


def build_skeleton(
    path2save: Path,
    bitwidth_in: int,
    bitwidth_out: int,
    signed_out: bool,
    size_output: int = 1,
    is_filter: bool = False,
) -> Path:
    """Writing the skeleton for a generated chain (SEQUENTIAL_0) and setting the hash of its Verilog files
    :param path2save:       Folder with the Verilog files of the chain, the skeleton is added
    :param bitwidth_in:     Bitwidth of the input samples of the chain
    :param bitwidth_out:    Bitwidth of the output values of the chain
    :param signed_out:      Boolean if the output values are signed
    :param size_output:     Number of values of the output vector
    :param is_filter:       True if the chain is only a filter, which has a result for every sample. The header gets
                            the type of a filter and BUSY is high until the result is available
    :return:                Path to the skeleton file
    """
    # one byte for each address, 14 bit address
    if size_output * ((bitwidth_out + 7) // 8) > 2**14:
        raise ValueError(
            f"The output vector with {size_output} values does not fit into the address range"
        )
    load_and_build_form_plugin(
        type="skeleton_preprocessor",
        id="",
        params={
            "BITWIDTH_IN": bitwidth_in,
            "BITWIDTH_OUT": bitwidth_out,
            "SIZE_OUTPUT": size_output,
            "OUT_SIGNED": int(signed_out),
        },
        packages=["skeleton"],
        path2save=path2save,
    )
    file = Path(path2save) / FILE_NAME
    if is_filter:
        text = file.read_text()
        text = text.replace(f"DATA_HEAD = {{4'd{TYPE_PREPROCESSOR},", f"DATA_HEAD = {{4'd{TYPE_FILTER},")
        # Longer than every filter, BUSY ends with the result
        file.write_text(text.replace("LOCK_CYCLES = 256", "LOCK_CYCLES = 65535"))
    _write_id(file)
    return file


def _write_id(file: Path) -> None:
    updater = VerilogHwFunctionIdUpdater(file.parent, file)
    updater.compute_id()
    updater.write_id()


def skeleton_waveform(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.skeleton"
    director = TemplateDirector()
    for name in LOCALPARAMS_WAVEFORM:
        director.localparam(name)
    template = (
        director.replace_instance_name("WAVEFORM_PLAYER", impl.attributes["PLAYER"])
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, f"verilog/{FILE_NAME_WAVEFORM}")))
        .build()
    )
    verilog = template.substitute(
        module_name=impl.name.upper(),
        date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
        **impl.attributes,
    )
    return [(impl.name, verilog)]


def build_waveform_skeleton(
    path2save: Path,
    player: str,
    bitwidth: int,
    size_ram: int,
    use_ram: bool,
    do_opt: bool,
    is_signed: bool,
) -> Path:
    """Writing the skeleton for a generated waveform module (internal trigger) and setting the hash of its Verilog files
    :param path2save:   Folder with only the Verilog files of the waveform module, the skeleton is added
    :param player:      Name of the waveform module
    :param bitwidth:    Bitwidth of the samples (and of WAIT_CYC)
    :param size_ram:    Number of values in the LUT or RAM
    :param use_ram:     True if the module has a RAM, False if it has a LUT
    :param do_opt:      True if only a quarter of the waveform is saved
    :param is_signed:   True if the samples are signed
    :return:            Path to the skeleton file
    """
    load_and_build_form_plugin(
        type="skeleton_waveform",
        id="",
        params={
            "PLAYER": player,
            "BITWIDTH": bitwidth,
            "BITWIDTH_WAIT": bitwidth,
            "BITWIDTH_RAM": bitwidth - 1 if do_opt else bitwidth,
            "SIZE_RAM": size_ram,
            "NUM_SAMPLES": 4 * size_ram - 3 if do_opt else size_ram,
            "USE_RAM": int(use_ram),
            "OUT_SIGNED": int(is_signed),
        },
        packages=["skeleton"],
        path2save=path2save,
    )
    file = Path(path2save) / FILE_NAME_WAVEFORM
    _write_id(file)
    return file
