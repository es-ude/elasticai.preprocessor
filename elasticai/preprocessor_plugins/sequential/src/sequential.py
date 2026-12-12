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
