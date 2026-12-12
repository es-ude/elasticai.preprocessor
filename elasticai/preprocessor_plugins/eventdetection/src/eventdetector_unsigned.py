from collections.abc import Iterable
from datetime import datetime

from elasticai.preprocessor.translation import Code, Design, TemplateDirector, read_text


def eventdetector_normal_unsigned(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.eventdetection"
    path2file = "verilog/eventdetector_normal_unsigned.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("OUT_INVERT")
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


def eventdetector_sub_unsigned(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.eventdetection"
    path2file = "verilog/eventdetector_sub_unsigned.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("OUT_INVERT")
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


def eventdetector_hyst_unsigned(impl: Design) -> Iterable[Code]:
    package_path = "elasticai.preprocessor_plugins.eventdetection"
    path2file = "verilog/eventdetector_hyst_unsigned.v"

    _template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .parameter("THR_ON")
        .parameter("THR_OFF")
        .parameter("OUT_INVERT")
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
