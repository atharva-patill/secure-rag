"""Packaging metadata drift guards.

These tests keep the published version, Python floor, and wheel discovery
consistent with the source tree. They do not test runtime behaviour.
"""

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import secure_rag

ROOT = Path(__file__).resolve().parent.parent


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)


def test_version_matches_readme():
    project = _pyproject()["project"]
    assert secure_rag.__version__ == project["version"]

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"experimental research alpha\*\* \(`([^`]+)`\)", readme)
    assert match is not None, "README must state the experimental alpha version"
    assert match.group(1) == project["version"]


def test_dev_dependencies_backport_tomllib_for_python_310():
    dev = _pyproject()["project"]["optional-dependencies"]["dev"]
    assert any(
        dependency.startswith("tomli")
        and "python_version <" in dependency
        and "3.11" in dependency
        for dependency in dev
    ), "Python 3.10 needs a tomli backport for the packaging tests"


def test_benchmark_extra_keeps_presidio_optional():
    project = _pyproject()["project"]
    core = " ".join(project["dependencies"]).lower()
    assert "presidio" not in core, "Presidio must remain benchmark-only"
    benchmark = project["optional-dependencies"]["benchmark"]
    assert any(
        dependency.lower().startswith("presidio-analyzer") for dependency in benchmark
    )
    assert any(
        dependency.lower().startswith("presidio-anonymizer") for dependency in benchmark
    )


def test_ruff_gate_is_configured_and_run_in_ci():
    pyproject = _pyproject()
    assert pyproject["tool"]["ruff"]["lint"]["select"] == ["E9", "F"]
    workflow = (ROOT / ".github" / "workflows" / "python-ci.yml").read_text(
        encoding="utf-8"
    )
    assert "python -m ruff check secure_rag tests benchmarks" in workflow


def test_requires_python_matches_syntax_floor():
    project = _pyproject()["project"]
    spec = project["requires-python"]
    assert spec == ">=3.10"

    classifiers = project["classifiers"]
    for version in ("3.10", "3.11", "3.12"):
        assert f"Programming Language :: Python :: {version}" in classifiers
    assert "Programming Language :: Python :: 3.9" not in classifiers


def test_ci_matrix_matches_declared_python_versions():
    workflow = (ROOT / ".github" / "workflows" / "python-ci.yml").read_text(
        encoding="utf-8"
    )
    assert '["3.10", "3.11", "3.12"]' in workflow


def test_workflows_run_for_stacked_pull_requests():
    for name in ("python-ci.yml", "docker-ci.yml"):
        workflow = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        assert "pull_request:" in workflow
        assert "pull_request:\n    branches:" not in workflow, (
            f"{name} filters PRs by base branch, so stacked phase PRs get no CI"
        )


def test_wheel_discovery_is_restricted():
    find = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    assert find["include"] == ["secure_rag*"]
    assert any(pattern.startswith("tests") for pattern in find["exclude"])
    assert any(pattern.startswith("benchmarks") for pattern in find["exclude"])


def test_project_urls_point_at_canonical_repository():
    urls = _pyproject()["project"]["urls"]
    canonical = "https://github.com/atharva-patill/secure-rag"
    assert urls["Homepage"] == canonical
    assert urls["Repository"] == canonical
    assert urls["Source"] == canonical
    assert urls["Issues"] == f"{canonical}/issues"
