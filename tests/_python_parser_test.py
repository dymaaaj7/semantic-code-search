from semantic_code_search import CodeEntity, EntityKind, PythonParser

SOURCE = b'''\
import functools


def top(a: int, b: "dict[str, int]" = {}) -> list[str]:
    """Do the thing.

    More detail here.
    """
    return []


@functools.lru_cache(maxsize=None)
@staticmethod
def cached(
    x,
    *args,
    **kwargs,
):
    return x


class Base:
    pass


class Child(Base, metaclass=type):
    """A child class."""

    def method(self) -> "Child":
        def inner():
            pass
        return self

    @property
    def value(self):
        # comment before the "docstring"
        x = """not a docstring"""
        return x

    class Nested:
        def deep(self):
            pass


if True:
    def conditional():
        pass

x = lambda: 1
'''


def test_finds_all_entities_with_qualified_names() -> None:
    assert set(_by_qualname()) == {
        "top",
        "cached",
        "Base",
        "Child",
        "Child.method",
        "Child.method.inner",
        "Child.value",
        "Child.Nested",
        "Child.Nested.deep",
        "conditional",
    }


def test_kinds() -> None:
    e = _by_qualname()
    assert e["top"].kind is EntityKind.FUNCTION
    assert e["Child"].kind is EntityKind.CLASS
    assert e["Child.method"].kind is EntityKind.METHOD
    assert e["Child.method.inner"].kind is EntityKind.FUNCTION
    assert e["Child.Nested.deep"].kind is EntityKind.METHOD


def test_signature_keeps_complex_annotations() -> None:
    e = _by_qualname()
    assert e["top"].signature == (
        'def top(a: int, b: "dict[str, int]" = {}) -> list[str]'
    )
    assert e["cached"].signature == "def cached( x, *args, **kwargs, )"
    assert e["Child"].signature == "class Child(Base, metaclass=type)"


def test_docstrings() -> None:
    e = _by_qualname()
    assert e["top"].docstring == "Do the thing.\n\nMore detail here."
    assert e["Child"].docstring == "A child class."
    assert e["Base"].docstring is None
    assert e["Child.value"].docstring is None


def test_decorators_and_lines_include_decorators() -> None:
    e = _by_qualname()
    cached = e["cached"]
    assert cached.decorators == [
        "functools.lru_cache(maxsize=None)",
        "staticmethod",
    ]
    assert cached.start_line == 12  # noqa: PLR2004
    assert cached.code.startswith("@functools.lru_cache")
    assert e["Child.value"].decorators == ["property"]


def test_line_numbers_and_path() -> None:
    top = _by_qualname()["top"]
    assert (top.start_line, top.end_line) == (4, 9)
    assert top.file_path == "pkg/mod.py"


def test_tolerates_syntax_errors() -> None:
    source = b"def ok():\n    pass\n\ndef broken(:\n    pass\n"
    names = [e.name for e in PythonParser().parse(source, "x.py")]
    assert "ok" in names


def test_empty_file() -> None:
    assert PythonParser().parse(b"", "empty.py") == []


def _by_qualname() -> dict[str, CodeEntity]:
    entities = PythonParser().parse(SOURCE, "pkg/mod.py")
    return {e.qualified_name: e for e in entities}
