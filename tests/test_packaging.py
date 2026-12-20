"""Check what the source distribution contains."""
import pathlib
import shutil
import subprocess
import tarfile

import pytest

ROOT = pathlib.Path(__file__).parent.parent


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is missing")
def test_sdist_has_only_mit_licensed_sources(tmp_path):
    # The package metadata says MIT; jaxlib_wasm/ holds JAX and XLA sources under the Apache License 2.0.
    subprocess.run(["uv", "build", "-q", "--sdist", "-o", str(tmp_path), str(ROOT)], check=True)
    with tarfile.open(next(tmp_path.glob("jaxort-*.tar.gz"))) as sdist:
        names = {name.partition("/")[2] for name in sdist.getnames()}
    assert {"LICENSE", "pyproject.toml", "src/jaxort/__init__.py"} <= names
    assert [name for name in names if name.startswith("jaxlib_wasm")] == []
