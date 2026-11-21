import pytest

from socbandit.core.registry import Registry


def test_register_and_create():
    reg: Registry[object] = Registry("demo")

    @reg.register("a")
    class A:
        def __init__(self, x: int = 1) -> None:
            self.x = x

    assert reg.create("a", x=3).x == 3
    assert reg.names() == ["a"]


def test_duplicate_and_unknown():
    reg: Registry[object] = Registry("demo")
    reg.register("a")(lambda: 1)
    with pytest.raises(KeyError):
        reg.register("a")(lambda: 2)
    with pytest.raises(KeyError):
        reg.create("yok")
