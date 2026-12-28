from hypothesis import HealthCheck, settings

pytest_plugins = [
    "elasticai.preprocessor.testing",
    "elasticai.preprocessor.testing.codesign_first",
    "elasticai.fpga_testing.on_device.hardware_pytest",
]

# numpy-heavy tests have a varying runtime, therefore no per-example deadline
settings.register_profile("default", deadline=None, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("default")


def pytest_sessionstart(session):
    from elasticai.preprocessor import get_path_to_project
    from shutil import rmtree

    # Only once and not in each worker of pytest-xdist (-n auto), which would delete the files of the others
    if hasattr(session.config, "workerinput"):
        return
    for folder in get_path_to_project().glob("build_*"):
        if folder.is_dir() and folder.name != "build_hw":
            rmtree(folder, ignore_errors=True)
    get_path_to_project("build_test").mkdir(parents=True, exist_ok=True)


def pytest_collection_finish(session):
    """The results of the hardware tests are kept until hardware tests are started again"""
    from elasticai.preprocessor import get_path_to_project
    from shutil import rmtree

    if session.config.option.collectonly or hasattr(session.config, "workerinput"):
        return
    if any(item.get_closest_marker("hardware") for item in session.items):
        rmtree(get_path_to_project("build_hw"), ignore_errors=True)


def pytest_sessionfinish(session, exitstatus):
    from elasticai.preprocessor import get_path_to_project
    from pathlib import Path

    def remove_empty_dirs(path, min_level: int = 3) -> None:
        from os import walk

        path = Path(path)
        if not path.exists():
            return

        root_depth = len(path.parts)
        for dirpath, _, _ in walk(path, topdown=False):
            folder = Path(dirpath)
            level = len(folder.parts) - root_depth
            if level < min_level:
                continue
            try:
                folder.rmdir()
            except OSError:
                pass

    path2check = get_path_to_project("build_test")
    remove_empty_dirs(path2check)
