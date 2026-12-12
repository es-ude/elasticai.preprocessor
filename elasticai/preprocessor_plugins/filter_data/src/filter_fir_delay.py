from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def fir_delay(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.filter_data"
    path2file = "verilog/filter_fir_delay.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("LENGTH")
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
