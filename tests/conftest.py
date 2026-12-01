import sys

import pytest


@pytest.fixture
def installed():
    """Make `import jax` / `import memo` use jaxort (restored after the test)."""
    import jaxort

    jaxort.install()
    yield jaxort
    jaxort.uninstall()
    for k in [m for m in sys.modules if m == "memo" or m.startswith("memo.")]:
        del sys.modules[k]
