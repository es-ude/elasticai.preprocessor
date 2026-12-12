from pathlib import Path
from typing import Any

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor.translation import load_and_build_form_plugin


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: Path = get_path_to_project() / "build",
    use_dsp_mult: bool = True,
    add_mac: bool = True,
    add_ringbuffer: bool = False,
    add_shiftregister: bool = False,
) -> None:
    load_and_build_form_plugin(type, id, params, packages, path2save)
    if add_ringbuffer or add_shiftregister:
        load_and_build_form_plugin(
            "shift_register" if add_shiftregister else "ring_buffer",
            "",
            params={"BITWIDTH": params["BITWIDTH"], "SAMPLES": params["LENGTH"]},
            packages=["windower"],
            path2save=path2save,
        )
    if add_mac:
        # the multiplier is used by MAC_CORE, which the plugin "mac" provides as static file
        load_and_build_form_plugin(
            "mult_dsp_signed" if use_dsp_mult else "mult_lut_signed",
            "",
            params={"BITWIDTH": params["BITWIDTH"]},
            packages=["multipliers", "mac"],
            path2save=path2save,
        )
