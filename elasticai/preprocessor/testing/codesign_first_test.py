import pytest

pytest_plugins = ["pytester"]

PLUGIN = "elasticai.preprocessor.testing.codesign_first"


def make_tests(pytester: pytest.Pytester, codesign: bool, build: bool, name: str = "design") -> None:
    """Writing a test file with one test of each stage, the flags define which tests pass"""
    pytester.makeconftest(f"pytest_plugins = ['{PLUGIN}']")
    pytester.makepyfile(
        **{
            f"{name}_test": f"""
            import pytest

            pytestmark = pytest.mark.simulation

            def test_template():
                pass

            def test_build():
                assert {build}

            def test_codesign():
                assert {codesign}
            """
        }
    )


def run(pytester: pytest.Pytester, *args: str) -> pytest.RunResult:
    return pytester.runpytest("-v", "-o", "python_files=*_test.py", *args)


def test_passing_codesign_skips_build_and_template(pytester: pytest.Pytester) -> None:
    make_tests(pytester, codesign=True, build=True)
    result = run(pytester, "--codesign-first")
    result.assert_outcomes(passed=1, skipped=2)
    result.stdout.fnmatch_lines(
        ["*test_codesign*PASSED*", "*test_build*SKIPPED*", "*test_template*SKIPPED*"]
    )


def test_failing_codesign_with_passing_build_skips_template(pytester: pytest.Pytester) -> None:
    make_tests(pytester, codesign=False, build=True)
    result = run(pytester, "--codesign-first")
    result.assert_outcomes(failed=1, passed=1, skipped=1)


def test_failing_codesign_and_build_run_template(pytester: pytest.Pytester) -> None:
    make_tests(pytester, codesign=False, build=False)
    result = run(pytester, "--codesign-first")
    result.assert_outcomes(failed=2, passed=1)


def test_nothing_is_skipped_without_option(pytester: pytest.Pytester) -> None:
    make_tests(pytester, codesign=True, build=True)
    run(pytester).assert_outcomes(passed=3)


def test_nothing_is_skipped_without_codesign_test(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(f"pytest_plugins = ['{PLUGIN}']")
    pytester.makepyfile(
        design_test="""
        import pytest

        pytestmark = pytest.mark.simulation

        def test_template():
            pass

        def test_build():
            pass
        """
    )
    run(pytester, "--codesign-first").assert_outcomes(passed=2)
