from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def mov_avg_abs_norm(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.thresholding"
    path2file = "verilog/mov_avg_abs_norm.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("LENGTH")
        .parameter("RECIPROCAL")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )
    # reciprocal of the window length, replaces the division in hardware: ceil(2**shift / LENGTH).
    # With this shift the result is exact for every sum of LENGTH samples.
    bitwidth, length = impl.attributes["BITWIDTH"], impl.attributes["LENGTH"]
    shift = bitwidth - 1 + 2 * (length - 1).bit_length()
    reciprocal = -(-(1 << shift) // length)
    code = list()
    code.append(
        (
            impl.name,
            _template.substitute(
                module_name=impl.name.upper(),
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                RECIPROCAL=reciprocal,
                **impl.attributes,
            ),
        )
    )
    return code
