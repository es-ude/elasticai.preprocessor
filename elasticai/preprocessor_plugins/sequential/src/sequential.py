from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def sequential(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.sequential"
    path2file = "verilog/sequential.v"

    _template = (
        TemplateDirector()
        .define_scoped_switch("ADD_TRIGGER", False)
        .parameter("BITWIDTH_INPUT")
        .parameter("BITWIDTH_OUTPUT")
        .parameter("SIZE_INPUT")
        .parameter("SIZE_OUTPUT")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )
    verilog = _template.substitute(
        module_name=impl.name.upper(),
        date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
        **impl.attributes,
    )
    if "CHAIN" in impl.attributes:
        # the sequences of the attributes are tuples, so the code is passed as one string
        start = verilog.index("    // --- Start of chain")
        end = verilog.index("    // --- End of chain\n") + len("    // --- End of chain\n")
        verilog = verilog[:start] + impl.attributes["CHAIN"] + "\n" + verilog[end:]
    return [(impl.name, verilog)]
