import sys

import pytest


@pytest.fixture
def installed():
    """Make `import jax` / `import memo` use jaxort (restored after the test)."""
    import jaxort

    jaxort.install()
    yield jaxort
    jaxort.uninstall()
    for module_name in [name for name in sys.modules if name == "memo" or name.startswith("memo.")]:
        del sys.modules[module_name]
