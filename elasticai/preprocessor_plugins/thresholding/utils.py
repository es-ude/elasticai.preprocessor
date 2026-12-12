from pathlib import Path
from typing import Any

import numpy as np

from elasticai.preprocessor import get_path_to_project
from elasticai.preprocessor.translation import load_and_build_form_plugin


def load_and_plugin(
    type: str,
    id: str,
    params: dict[str, Any],
    packages: list,
    path2save: str | Path = get_path_to_project() / "build",
) -> None:
    load_and_build_form_plugin(type, id, params, packages, path2save)


# --- build test signal
def build_test_signal(bitwidth: int, length: int) -> list[int]:
    return [np.random.randint(0, 2**bitwidth - 1) for _ in range(length)]
