"""Turns the Verilog files of the plugins into templates and fills in their parameters.

Adapted from elasticAI.creator (see LICENSE.elasticai-creator).
"""

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from importlib import resources
from string import Template
from typing import Any, Self

# (module name, Verilog source code)
Code = tuple[str, str]


@dataclass(frozen=True)
class Design:
    """Description of one hardware design which a plugin has to generate
    :param type:        Name of the generator function inside the plugin
    :param name:        Name of the design (file name and module name)
    :param attributes:  Parameters of the design, including "name" and "type"
    """

    type: str
    name: str
    attributes: Mapping[str, Any]


def read_text(package: str, file_name: str) -> Iterator[str]:
    """Reading the lines of a file which is part of a package
    :param package:     Name of the python package
    :param file_name:   Path of the file relative to the package
    :return:            Lines of the file without line break
    """
    text = resources.files(package).joinpath(file_name).read_text(encoding="utf-8")
    yield from text.removesuffix("\n").split("\n")


class _Placeholders(Template):
    delimiter = "§"


@dataclass(frozen=True)
class _Rule:
    regex: re.Pattern[str]
    replace: Callable[[re.Match[str]], str]


def _definition(keyword: str, name: str) -> _Rule:
    regex = rf"(?P<param>{keyword}\b[^\n]*?{name}\s*=)\s?.([^;,\n]|,(?=.*}}))*"
    return _Rule(re.compile(regex), lambda m: f"{m['param']} §{name}")


def _switch(name: str) -> _Rule:
    regex = rf"(//+)?\s*`define\s+{name}(?=\s)?"
    return _Rule(re.compile(regex), lambda _: f"§def{name}")


def _identifier(name: str) -> _Rule:
    regex = rf"(?P<prefix>[^_a-zA-Z0-9]*){name}(?P<suffix>[^_a-zA-Z0-9]*)"
    return _Rule(re.compile(regex), lambda m: f"{m['prefix']}§{name}{m['suffix']}")


def _instance_of(module: str) -> _Rule:
    regex = rf"\s*{module}(?:\s*#\s*\([^;]*?\))?\s+[a-zA-Z0-9_]+(?=\s*\()"

    def replace(m: re.Match[str]) -> str:
        position = m[0].find(module)
        return m[0][:position] + "§" + m[0][position:]

    return _Rule(re.compile(regex), replace)


def _module_name(prototype: str) -> _Rule:
    names = re.findall(r"\s*module\s+([a-zA-Z_][a-zA-Z0-9_]*)", prototype)
    if not names:
        raise ValueError("No module name found")
    # whitespace in front of the name (except the last character) is dropped on purpose
    regex = rf"\s*(?P<prefix>[^_a-zA-Z0-9]){names[-1]}(?P<suffix>[^_a-zA-Z0-9])"
    return _Rule(re.compile(regex), lambda m: f"{m['prefix']}§module_name{m['suffix']}")


def _apply_rules(rules: list[_Rule], text: str) -> str:
    """Replacing all matches from left to right. If two rules match at the same position,
    the rule which was added first wins."""
    parts: list[str] = []
    position = 0
    while True:
        matches = [
            (match.start(), index, match)
            for index, rule in enumerate(rules)
            if (match := rule.regex.search(text, position))
        ]
        if not matches:
            break
        start, index, match = min(matches, key=lambda item: item[:2])
        parts.extend((text[position:start], rules[index].replace(match)))
        position = match.end()
    parts.append(text[position:])
    return "".join(parts)


class VerilogTemplate:
    def __init__(self, template: str, switches: dict[str, bool], modules: dict[str, str]) -> None:
        self._template = _Placeholders(template)
        self._switches = switches.copy()
        self._modules = modules.copy()

    def substitute(self, params: Mapping[str, Any] | None = None, /, **kwargs: Any) -> str:
        """Filling in the parameters of the template
        :param params:  Values of the parameters. A boolean value under the name of a switch
                        enables/disables the switch, "module_name" prefixes all switches.
        :return:        Verilog source code
        """
        values = dict(params or {}) | kwargs
        prefix = f"{values['module_name']}_" if "module_name" in values else ""
        mapping = {name: value for name, value in values.items() if name not in self._switches}

        for name, default in self._switches.items():
            value = values.get(name)
            enabled = value if isinstance(value, bool) else default
            mapping[name] = f"{prefix}{name}"
            mapping[f"def{name}"] = ("" if enabled else "//") + f"`define {prefix}{name}"

        for module, new_name in self._modules.items():
            value = values.get(module)
            mapping[module] = value if isinstance(value, str) else new_name
        return self._template.substitute(mapping)


class TemplateDirector:
    """Building a template from a Verilog file:

    ```python
    template = (
        TemplateDirector()
        .parameter("BITWIDTH")
        .add_module_name()
        .set_prototype("\\n".join(read_text(package, "verilog/design.v")))
        .build()
    )
    code = template.substitute(module_name="MY_DESIGN", BITWIDTH=8)
    ```
    """

    def __init__(self) -> None:
        self._prototype = ""
        # None is the placeholder for the module name, which is known after reading the prototype
        self._rules: list[_Rule | None] = []
        self._switches: dict[str, bool] = {}
        self._modules: dict[str, str] = {}

    def set_prototype(self, prototype: str) -> Self:
        self._prototype = prototype
        return self

    def parameter(self, name: str) -> Self:
        self._rules.append(_definition("parameter", name))
        return self

    def localparam(self, name: str) -> Self:
        self._rules.append(_definition("localparam", name))
        return self

    def add_module_name(self) -> Self:
        self._rules.append(None)
        return self

    def replace_instance_name(self, module_name: str, new_name: str) -> Self:
        self._rules.append(_instance_of(module_name))
        self._modules[module_name] = new_name
        return self

    def define_scoped_switch(self, name: str, default: bool) -> Self:
        """Adding a switch for a `define which is prefixed with the module name
        :param name:        Name of the switch
        :param default:     State of the switch if no value is given (True=defined)
        """
        self._rules.extend((_switch(name), _identifier(name)))
        self._switches[name] = default
        return self

    def build(self) -> VerilogTemplate:
        rules = [rule or _module_name(self._prototype) for rule in self._rules]
        return VerilogTemplate(_apply_rules(rules, self._prototype), self._switches, self._modules)
