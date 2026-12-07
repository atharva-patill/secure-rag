"""Packaging metadata drift guards.

These tests keep the published version, Python floor, and wheel discovery
consistent with the source tree. They do not test runtime behaviour.
"""

import re
import tomllib
from pathlib import Path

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


def test_requires_python_matches_syntax_floor():
    project = _pyproject()["project"]
    spec = project["requires-python"]
    match = re.fullmatch(r">=(\d+)\.(\d+)", spec)
    assert match is not None, f"unexpected requires-python: {spec}"
    assert (int(match.group(1)), int(match.group(2))) >= (3, 10)

    classifiers = project["classifiers"]
    assert "Programming Language :: Python :: 3.9" not in classifiers
    assert not any("3.9" in classifier for classifier in classifiers)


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
