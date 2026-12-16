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
