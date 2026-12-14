from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def rescaler(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.adc"
    path2file = "verilog/rescaler.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH_IN")
        .parameter("IS_SIGNED_IN")
        .parameter("BITWIDTH_OUT")
        .parameter("IS_SIGNED_OUT")
        .parameter("NUM_SAMPLES")
        .localparam("SHIFT")
        .localparam("ZERO_POINT")
        .localparam("SYMMETRIC_RANGE")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )
    code = list()
    code.append(
        (
            impl.name,
            _template.substitute(
                module_name=impl.name.upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **impl.attributes,
            ),
        )
    )
    return code
