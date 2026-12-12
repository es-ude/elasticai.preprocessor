from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def mult_lut_signed(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.multipliers"

    if impl.attributes["BITWIDTH"] in [2, 4, 6, 8, 10, 12]:
        path2file = f"verilog/mult_dadda_s{impl.attributes['BITWIDTH']}.v"
    else:
        path2file = "verilog/mult_lut_signed.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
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
