"""Check the metadata that pip and micropip read from the published package."""
from importlib import metadata

from packaging.requirements import Requirement
import pytest
from packaging.version import Version

import jaxort


def _requirements() -> dict[str, Requirement]:
    """The installed jaxort's dependencies outside its extras, by name."""
    requirements = [Requirement(text) for text in metadata.requires("jaxort") or []]
    return {requirement.name: requirement for requirement in requirements if requirement.marker is None}


# jnp.vecdot calls np.vecdot on constants, which NumPy added in 2.0, and only NumPy 2 is tested. Without a lower bound,
# pip would accept NumPy 1.26 (Pyodide 0.26 still ships it) and vecdot would fail with an AttributeError.
def test_numpy_lower_bound():
    numpy_requirement = _requirements()["numpy"]
    assert not numpy_requirement.specifier.contains("1.26.4")
    assert numpy_requirement.specifier.contains("2.0.0")


# PyPI shows these on the project page; README links are relative to the repository, so the page needs them to lead
# anywhere. No e-mail address may be published.
def test_project_page_metadata():
    package_metadata = metadata.metadata("jaxort")
    urls = dict(entry.split(", ", 1) for entry in package_metadata.get_all("Project-URL") or [])
    assert set(urls) >= {"Documentation", "Source", "Issues"}
    assert all(url.startswith("https://") for url in urls.values())
    assert package_metadata.get_all("Classifier")
    for field in ("Author-email", "Maintainer-email"):
        assert package_metadata.get(field) is None


# jaxort runs in Pyodide on jax-js; plain Python is for development and tests only (ADR 0002, step a). `pip install
# jaxort` used to install onnxruntime outside the browser (a 28 MB wheel, 74 MB installed, on Linux x86-64 for Python
# 3.14); only the test extra does now.
def test_onnxruntime_is_not_a_dependency():
    requirements = [Requirement(text) for text in metadata.requires("jaxort") or []]
    assert [str(requirement) for requirement in requirements if requirement.name == "onnxruntime"
            and (requirement.marker is None or requirement.marker.evaluate({"extra": ""}))] == []


# Without onnxruntime, jaxort imports and traces; its first computation in plain Python says what is missing.
_WITHOUT_ONNXRUNTIME = '''
import sys
sys.modules["onnxruntime"] = None  # as if it were not installed
import numpy as np
import jaxort
import jaxort.numpy as jnp
print(jaxort.eval_shape(lambda value: jnp.sin(value) * 2.0, np.zeros(3, np.float32)).shape)
try:
    jaxort.jit(lambda value: value * 2.0)(np.float32(1.5))
except ImportError as error:
    print(error)
'''


def test_plain_python_without_onnxruntime():
    import subprocess
    import sys
    result = subprocess.run([sys.executable, "-c", _WITHOUT_ONNXRUNTIME], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.splitlines() == [
        "(3,)",
        "jaxort computes in the browser (Pyodide) on jax-js. In plain Python, which is for its development and tests "
        "only, it needs onnxruntime: pip install onnxruntime",
    ]


# The build takes the version from the git tags (hatch-vcs) and jaxort.__version__ reads it from the metadata. It must
# be in PEP 440's normal form ("0.5.2.dev3", not "0.5.2-dev3"), the form the wheel name carries, without a local part
# ("+g1234abc"), which PyPI and TestPyPI refuse.
def test_version_agrees_with_the_metadata():
    assert jaxort.__version__ == metadata.version("jaxort")
    version = Version(jaxort.__version__)
    assert str(version) == jaxort.__version__ and version.local is None


# A version written into pyproject.toml would win over the tags and go stale, as 0.4.0 and 0.5.0 did.
def test_version_is_not_written_in_pyproject():
    import pathlib
    import tomllib
    project = tomllib.loads((pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml").read_text())["project"]
    assert "version" not in project and "version" in project["dynamic"]


# In a clone, the version is the last tag's, or the next patch release's development version after it. (The number of
# commits after the tag is that of the last install, so only the release part is compared.)
def test_version_follows_the_last_tag():
    import pathlib
    import subprocess
    root = pathlib.Path(__file__).resolve().parent.parent
    described = subprocess.run(["git", "describe", "--tags", "--abbrev=0", "--match", "v*"], cwd=root,
                               capture_output=True, text=True, check=False)
    if described.returncode != 0:
        pytest.skip("not a git clone with tags")
    tag = Version(described.stdout.strip().removeprefix("v"))
    version = Version(jaxort.__version__)
    major, minor, patch = tag.release
    assert version == tag or (version.is_devrelease and version.release == (major, minor, patch + 1))


# Run from a source tree on sys.path (PYTHONPATH=src, or a copy of the package in a project), jaxort has no installed
# metadata. Importing it must still work, with a version that cannot pass for a release.
def test_import_without_installed_metadata():
    import subprocess
    import sys
    script = """
from importlib import metadata
version = metadata.version
def without_jaxort(name):
    if name == "jaxort":
        raise metadata.PackageNotFoundError(name)
    return version(name)
metadata.version = without_jaxort
import jaxort
print(jaxort.__version__)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0+unknown"
