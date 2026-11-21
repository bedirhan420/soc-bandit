import pytest

from socbandit.bootstrap import load_plugins


@pytest.fixture(scope="session", autouse=True)
def _plugins() -> None:
    load_plugins()
