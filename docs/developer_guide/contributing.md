# Contributing

## Setup

```sh
uv sync --extra test                                       # the exact versions in uv.lock
```

## Tests

```sh
uv run --extra test pytest -q --ignore=tests/test_pyodide.py
(cd tests/web && pnpm install) && uv run --extra test pytest -q tests/test_pyodide.py    # Pyodide, Node.js 22+
uv run --extra test --with ty ty check                                                   # types
```

- Compare new behavior with real JAX (values, gradients, and second derivatives where relevant), or with float64 NumPy
  for accuracy. Real JAX is installed only for tests.
- Include edge inputs: 0, -0, tiny and huge values, inf, -inf, nan.
- Check both onnxruntime and onnxruntime-web when a change depends on how a kernel behaves.

## Numerical conventions

- Follow JAX, including at non-differentiable points (`abs'(0) = 1`, `relu'(0) = 0`, ties in `maximum` split the
  gradient).
- `where` does not stop NaN gradients: make the inputs of each branch safe.
- Prefer formulations that stay accurate in float32, and report accuracy in ulp or relative error.

## Code style

- Annotate every parameter and return value; shared aliases are in `_trace/_types.py`.
- Use descriptive names. Public functions keep JAX's parameter names so keyword calls work.
- Code, comments and documentation are in English.

## Documentation

The manuals are Markdown files in `docs/`, readable on GitHub and built as a site with
[Zensical](https://zensical.org/), which reads `mkdocs.yml`:

```sh
uv run --group docs zensical serve
```

- `tests/test_docs.py` runs the Python examples of each page in order, on jaxort and on real JAX, and compares the
  variables they define. Put `<!-- jaxort only -->` before an example that cannot run on JAX, and `<!-- not run -->`
  before one that cannot run in the test.
- `docs/reference/coverage.md` is generated. After adding a function, run
  `uv run --extra test python scripts/gen_coverage.py`; the test fails while the page is out of date.

## Releases

A version number names something published on PyPI. Changes collect on `main` under a development version, the next
patch release with `.dev0` (for example `0.5.1.dev0`); a wheel built from `main` carries it, and pip orders it before
`0.5.1`. A push, a feature or a fix does not change the version.

While jaxort is 0.x, a release is normally a patch release (0.5.0 to 0.5.1), new features included, as JAX does. A
minor release (0.5.x to 0.6.0) is for breaking changes or a milestone. Release when users need what has collected,
not after each change.

A release is a commit "Bump the version to X.Y.Z" that sets the version in `pyproject.toml`, `src/jaxort/__init__.py`
and `uv.lock` (`tests/test_packaging.py` checks that the first two agree), followed after publishing by a commit
"Start X.Y.(Z+1).dev0". 0.4.0 and 0.5.0 were set but never published; the first release on PyPI is 0.5.1 or later.
Publishing a GitHub release with the tag `vX.Y.Z` on that commit runs `.github/workflows/publish.yml`,
which runs the full test suite on the commit, checks that the tag matches both versions, builds the sdist and the
wheel, checks them with `twine check`, and uploads them to PyPI. Starting the workflow by hand (Actions > publish >
Run workflow) uploads to TestPyPI instead; do that first, since PyPI never accepts the same file name twice, even
after a release is deleted.

The upload uses PyPI's trusted publishing, so no API token is stored. Set it up once:

1. On GitHub, under Settings > Environments, create the environments `pypi` and `testpypi`. Requiring a reviewer for
   `pypi` makes every upload wait for an approval.
2. On [pypi.org](https://pypi.org/manage/account/publishing/) and
   [test.pypi.org](https://test.pypi.org/manage/account/publishing/), add a pending trusted publisher for the project
   `jaxort`: owner `yutomi7a`, repository `jaxort`, workflow `publish.yml`, environment `pypi` (on TestPyPI,
   `testpypi`). The first upload creates the project.
