from pathlib import Path
from typing import Any

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor.translation import load_and_build_form_plugin


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list = ["windower"],
    path2save: Path = get_path_to_project() / "build",
    add_ringbuffer: bool = False,
) -> None:
    load_and_build_form_plugin(type, id, params, packages, path2save)
    load_and_build_form_plugin(
        type="ring_buffer" if add_ringbuffer else "shift_register",
        id="",
        params={"BITWIDTH": params["BITWIDTH"], "SAMPLES": params["SAMPLES"]},
        packages=["windower"],
        path2save=path2save,
    )
