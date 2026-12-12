from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def windower_evnt(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.windower"
    path2file = "verilog/windower_evnt.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("SAMPLES")
        .parameter("NUM_SHIFT")
        .add_module_name()
        .set_prototype("\n".join(read_text(package_path, path2file)))
        .build()
    )
    code = list()
    code.append(
        (
            impl.name,
            _template.substitute(
                module_name="EVENT_WINDOWER",
                date_copy_created=datetime.now().strftime("%m/%d/%Y, %H:%M:%S"),
                **impl.attributes,
            ),
        )
    )
    return code
