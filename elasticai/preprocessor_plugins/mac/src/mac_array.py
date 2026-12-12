from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def mac_array(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.mac"
    path2file = "verilog/mac_array.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("NUM_MULT")
        .parameter("SIZE_INPUT")
        .parameter("BITS_SCALE_BIAS")
        .parameter("BITS_SCALE_DOUT")
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )

    code = list()
    code.append(
        (
            impl.name,
            _template.substitute(
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **impl.attributes,
            ),
        )
    )
    return code
