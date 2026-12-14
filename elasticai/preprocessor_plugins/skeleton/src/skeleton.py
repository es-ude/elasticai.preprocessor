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


def skeleton_preprocessor(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.skeleton"
    template = (
        TemplateDirector()
        .parameter("BITWIDTH_IN")
        .parameter("BITWIDTH_OUT")
        .parameter("SIZE_OUTPUT")
        .parameter("OUT_SIGNED")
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
    path2save: Path, bitwidth_in: int, bitwidth_out: int, signed_out: bool, size_output: int = 1
) -> Path:
    """Writing the skeleton for a generated chain (SEQUENTIAL_0) and setting the hash of its Verilog files
    :param path2save:       Folder with the Verilog files of the chain, the skeleton is added
    :param bitwidth_in:     Bitwidth of the input samples of the chain
    :param bitwidth_out:    Bitwidth of the output values of the chain
    :param signed_out:      Boolean if the output values are signed
    :param size_output:     Number of values of the output vector
    :return:                Path to the skeleton file
    """
    # the address range of an area has 12 bit
    if size_output * ((bitwidth_out + 7) // 8) > 4096:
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
    updater = VerilogHwFunctionIdUpdater(Path(path2save), file)
    updater.compute_id()
    updater.write_id()
    return file
