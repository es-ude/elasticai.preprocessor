from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def waveform_lut_opt(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.waveform"
    path2file = "verilog/waveform_lut_opt.v"

    _template = (
        TemplateDirector()
        .define_scoped_switch("ACCESS_EXTERNAL", False)
        .define_scoped_switch("TRGG_EXTERNAL", False)
        .parameter("LUTWIDTH")
        .parameter("BITWIDTH")
        .parameter("WAIT_WIDTH")
        .parameter("SIGNED_OUT")
        .localparam("LUT_DATA")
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
