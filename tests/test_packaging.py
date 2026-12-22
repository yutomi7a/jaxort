"""Check the metadata that pip and micropip read from the published package."""
from importlib import metadata

from packaging.requirements import Requirement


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
