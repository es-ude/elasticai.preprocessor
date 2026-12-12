"""Pytest plugin which runs the simulation tests in stages and only as far as needed.

Enabled with --codesign-first. The stage of a simulation test follows from its name:

1. codesign: "codesign" or "equal" is part of the name (hardware is compared with Python)
2. build:    "build" is part of the name
3. template: all other tests

All codesign tests of all files run first, then the build tests and at last the
template tests. In every test file with a codesign test

- the build tests are skipped if all selected codesign tests of the file passed,
- the template tests are skipped if all selected codesign tests of the file passed,
  or if all selected build tests of the file passed.

Files without a codesign test and tests without the simulation marker run as usual.
With pytest-xdist use --dist loadgroup, which keeps the tests of a file on one worker.

Adapted from elasticAI.creator (see LICENSE.elasticai-creator).
"""

from collections.abc import Generator
from pathlib import Path

import pytest

OPTION = "--codesign-first"
_CODESIGN, _BUILD, _TEMPLATE = 1, 2, 3


def _stage(item: pytest.Item) -> int | None:
    if item.get_closest_marker("simulation") is None:
        return None
    name = getattr(item, "originalname", item.name)
    if "codesign" in name or "equal" in name:
        return _CODESIGN
    return _BUILD if "build" in name else _TEMPLATE


class CodesignFirst:
    def __init__(self) -> None:
        self._files: set[Path] = set()
        self._not_passed: dict[tuple[Path, int], set[str]] = {}

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Runs before pytest-xdist reads the group names."""
        self._files = {item.path for item in items if _stage(item) == _CODESIGN}

        def rank(item: pytest.Item) -> int:
            stage = _stage(item)
            if stage is None:
                return 0
            return stage if item.path in self._files else _TEMPLATE + 1

        items.sort(key=rank)
        for item in items:
            if item.path in self._files and _stage(item) is not None:
                item.add_marker(pytest.mark.xdist_group(item.path.stem))

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Called after deselection, so only the results of selected tests are expected."""
        self._not_passed = {}
        for item in session.items:
            stage = _stage(item)
            if item.path in self._files and stage is not None:
                self._not_passed.setdefault((item.path, stage), set()).add(item.nodeid)

    def _all_passed(self, path: Path, stage: int) -> bool:
        return self._not_passed.get((path, stage)) == set()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        stage = _stage(item)
        if stage not in (_BUILD, _TEMPLATE):
            return
        if self._all_passed(item.path, _CODESIGN):
            pytest.skip(f"{OPTION}: all codesign tests of this file passed")
        if stage == _TEMPLATE and self._all_passed(item.path, _BUILD):
            pytest.skip(f"{OPTION}: all build tests of this file passed")

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(
        self, item: pytest.Item
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        stage = _stage(item)
        if report.when == "call" and report.passed and stage is not None:
            self._not_passed.get((item.path, stage), set()).discard(item.nodeid)
        return report


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        OPTION,
        action="store_true",
        help=(
            "Run codesign simulation tests first. Build tests of a file only run if its codesign"
            " tests fail, template tests only if its build tests fail too."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption(OPTION):
        config.pluginmanager.register(CodesignFirst(), "codesign_first_plugin")
