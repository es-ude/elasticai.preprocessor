"""Loading hardware designs from the preprocessor plugins and writing them into a folder."""

from collections.abc import Iterable, Mapping
from importlib import import_module, resources
from pathlib import Path
from typing import Any

from .verilog_template import Design

PLUGIN_ROOT = "elasticai.preprocessor_plugins"


def _to_attribute(value: Any) -> Any:
    """Sequences are passed as tuples to the templates"""
    if isinstance(value, Mapping):
        return {key: _to_attribute(item) for key, item in value.items()}
    if isinstance(value, Iterable) and not isinstance(value, str):
        return tuple(_to_attribute(item) for item in value)
    return value


def _build_design(type: str, id: str, params: dict[str, Any]) -> Design:
    name = (f"{type}_{id}" if id else type).lower()
    attributes = {key: _to_attribute(value) for key, value in params.items()}
    return Design(type=type, name=name, attributes=attributes | {"name": name, "type": type})


def load_and_build_form_plugin(
    type: str, id: str, params: dict[str, Any], packages: list, path2save: str | Path
) -> None:
    """Generating the Verilog files of one design
    :param type:        Name of the generator function inside the plugins
    :param id:          String with ID of the design (empty for no suffix)
    :param params:      Parameters of the design
    :param packages:    Names of the plugins in elasticai.preprocessor_plugins to load
    :param path2save:   Folder for saving the files
    :return:            None
    """
    design = _build_design(type=type, id=id, params=params)
    plugins = [import_module(f"{PLUGIN_ROOT}.{package}") for package in packages]
    generators = [getattr(plugin, type) for plugin in plugins if hasattr(plugin, type)]
    if not generators:
        raise KeyError(f"No design '{type}' in the plugins {packages}")

    build_dir = Path(path2save)
    build_dir.mkdir(exist_ok=True)

    for name, code in generators[-1](design):
        (build_dir / f"{name}.v").write_text(code)
    # files which are used by the designs and need no parameters
    for plugin in plugins:
        for file_name in getattr(plugin, "STATIC_FILES", ()):
            content = resources.files(plugin).joinpath("verilog", file_name).read_text()
            (build_dir / file_name).write_text(content)
