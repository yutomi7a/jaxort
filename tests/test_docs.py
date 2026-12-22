"""The manuals in docs/: their examples run and agree with JAX, their links resolve, and the coverage page is current.

The Python blocks of a page run in order in one namespace. A comment on the line before a block changes that:
`<!-- jaxort only -->` skips it on JAX, `<!-- not run -->` skips it altogether.
"""
import inspect
import re
import runpy
from pathlib import Path

import jax
import numpy as np
import pytest

import jaxort

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = sorted(DOCS.rglob("*.md"))
_BLOCK = re.compile(r"(?:<!-- (jaxort only|not run) -->\n)?^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
_PAGES_WITH_CODE = [page for page in PAGES if _BLOCK.search(page.read_text())]


def _page_id(page: Path) -> str:
    return page.relative_to(DOCS).as_posix()


def _run(page: Path, on_jax: bool) -> dict:
    """Run the page's blocks and return the variables they defined."""
    namespace: dict = {}
    for match in _BLOCK.finditer(page.read_text()):
        marker, code = match.groups()
        if marker == "not run" or (on_jax and marker == "jaxort only"):
            continue
        if on_jax:
            code = re.sub(r"\bjaxort\b", "jax", code)
        line = page.read_text()[: match.start(2)].count("\n")
        exec(compile("\n" * line + code, str(page), "exec"), namespace)
    return namespace


def _values(namespace: dict) -> dict:
    """The data among the variables, flattened into arrays (modules, functions and keys' objects are left out)."""
    values = {}
    for name, value in namespace.items():
        if name.startswith("__") or inspect.ismodule(value) or callable(value):
            continue
        leaves = jax.tree_util.tree_leaves(value)
        if leaves and all(isinstance(leaf, (bool, int, float, np.ndarray, jax.Array)) for leaf in leaves):
            # A typed JAX key is compared through its data; jaxort's keys are the data.
            values[name] = [
                np.asarray(jax.random.key_data(leaf) if isinstance(leaf, jax.Array)
                           and jax.numpy.issubdtype(leaf.dtype, jax.dtypes.prng_key) else leaf)
                for leaf in leaves
            ]
    return values


@pytest.mark.parametrize("page", _PAGES_WITH_CODE, ids=_page_id)
def test_examples_agree_with_jax(page):
    ours = _values(_run(page, on_jax=False))
    theirs = _values(_run(page, on_jax=True))
    for name, expected in theirs.items():
        assert len(ours[name]) == len(expected), name
        for got, want in zip(ours[name], expected):
            assert got.shape == want.shape, name
            np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5, err_msg=name)


def _anchors(page: Path) -> set:
    """GitHub's anchors of the page's headings."""
    text = re.sub(r"^```.*?^```$", "", page.read_text(), flags=re.MULTILINE | re.DOTALL)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
            for heading in re.findall(r"^#+ (.+)$", text, flags=re.MULTILINE)}


@pytest.mark.parametrize("page", PAGES + [ROOT / "README.md"], ids=lambda page: page.relative_to(ROOT).as_posix())
def test_relative_links_resolve(page):
    for link in re.findall(r"\]\((?!https?:)([^)\s]+)\)", page.read_text()):
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.is_file(), link
        if anchor:
            assert anchor in _anchors(target), link


# PyPI shows README.md without the repository around it, so a relative link to a file leads nowhere there. Links into
# the repository are absolute and must still name a file that exists. (Links to a heading of the README itself stay.)
_REPOSITORY_FILE = "https://github.com/yutomi7a/jaxort/blob/main/"


def test_readme_links_work_on_pypi():
    links = re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text())
    assert [link for link in links if not link.startswith(("https://", "http://", "#"))] == []
    for link in links:
        if link.startswith(_REPOSITORY_FILE):
            path, _, anchor = link.removeprefix(_REPOSITORY_FILE).partition("#")
            assert (ROOT / path).is_file(), link
            if anchor:
                assert anchor in _anchors(ROOT / path), link


def test_every_page_is_in_the_site_navigation():
    listed = set(re.findall(r"[\w/]+\.md", (ROOT / "mkdocs.yml").read_text()))
    assert listed == {_page_id(page) for page in PAGES}


def test_coverage_page_is_current():
    generator = runpy.run_path(str(ROOT / "scripts" / "gen_coverage.py"))
    page = DOCS / "reference" / "coverage.md"
    assert page.read_text() == generator["render"](), "run: uv run --extra test python scripts/gen_coverage.py"
