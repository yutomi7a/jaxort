"""Check the metadata that pip and micropip read from the published package."""
from importlib import metadata

from packaging.requirements import Requirement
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


# `pip install jaxort` must be able to compute: onnxruntime comes with it in plain Python. Pyodide has no onnxruntime
# wheel (it uses onnxruntime-web), so micropip must skip it there, or installing jaxort in the browser would fail.
def test_onnxruntime_outside_the_browser_only():
    requirements = [Requirement(text) for text in metadata.requires("jaxort") or []]
    onnxruntime = [requirement for requirement in requirements if requirement.name == "onnxruntime"
                   and (requirement.marker is None or requirement.marker.evaluate({"extra": ""}))]
    assert len(onnxruntime) == 1
    marker = onnxruntime[0].marker
    assert marker is not None and not marker.evaluate({"sys_platform": "emscripten", "extra": ""})
    assert marker.evaluate({"sys_platform": "linux", "extra": ""})


# The version is written in pyproject.toml (which sets the installed metadata) and in jaxort.__version__. publish.yml
# refuses a tag that does not match both, so without this test a drift between them would only show at release time.
# The version must also be in PEP 440's normal form ("0.5.1.dev0", not "0.5.1-dev"), the form the wheel name carries.
def test_version_agrees_with_the_metadata():
    assert jaxort.__version__ == metadata.version("jaxort")
    assert str(Version(jaxort.__version__)) == jaxort.__version__
