"""Splitting Python files into functions, methods and classes."""

import inspect

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from ._models import CodeEntity, EntityKind

_PY_LANGUAGE = Language(tree_sitter_python.language())


class PythonParser:
    """Extracts functions, methods and classes from Python source code.

    Uses tree-sitter, so a syntax error does not hide the rest of the file.
    """

    def __init__(self) -> None:
        """Initialize the instance."""
        self._parser = Parser(_PY_LANGUAGE)

    def parse(self, source: bytes, file_path: str) -> list[CodeEntity]:
        """Get every function, method and class in ``source``.

        Nested definitions are separate entities, with the enclosing names in
        ``qualified_name``.

        Parameters
        ----------
        source
            Content of a Python file.
        file_path
            Path of the file, stored in the entities.

        Returns
        -------
        list[CodeEntity]
            The entities, in order of appearance.
        """
        tree = self._parser.parse(source)
        entities: list[CodeEntity] = []
        self._visit(tree.root_node, source, file_path, [], None, entities)
        return entities

    def _visit(  # noqa: C901
        self,
        node: Node,
        source: bytes,
        file_path: str,
        scope: list[str],
        parent_kind: EntityKind | None,
        out: list[CodeEntity],
    ) -> None:
        for child in node.named_children:
            definition, decorators = child, []
            if child.type == "decorated_definition":
                inner = child.child_by_field_name("definition")
                if inner is None:
                    continue
                definition = inner
                decorators = [
                    _text(d).removeprefix("@").strip()
                    for d in child.named_children
                    if d.type == "decorator"
                ]

            if definition.type not in (
                "function_definition",
                "class_definition",
            ):
                if definition.type == "block" or (
                    definition.type != "expression_statement"
                    and definition.type.endswith(("_statement", "_clause"))
                ):
                    self._visit(
                        definition,
                        source,
                        file_path,
                        scope,
                        parent_kind,
                        out,
                    )
                continue

            name = (
                _text(definition.child_by_field_name("name")) or "<anonymous>"
            )
            if definition.type == "class_definition":
                kind = EntityKind.CLASS
            elif parent_kind == EntityKind.CLASS:
                kind = EntityKind.METHOD
            else:
                kind = EntityKind.FUNCTION

            body = definition.child_by_field_name("body")
            sig_end = (
                body.start_byte if body is not None else definition.end_byte
            )
            signature = (
                source[definition.start_byte : sig_end]
                .decode("utf-8", errors="replace")
                .strip()
                .removesuffix(":")
                .strip()
            )

            docstring = None
            statements = [] if body is None else body.named_children
            first = next((c for c in statements if c.type != "comment"), None)
            if first is not None and first.type == "expression_statement":
                string = (
                    first.named_children[0] if first.named_children else None
                )
                if string is not None and string.type == "string":
                    docstring = inspect.cleandoc(
                        "".join(
                            _text(part)
                            for part in string.named_children
                            if part.type == "string_content"
                        ),
                    )

            out.append(
                CodeEntity(
                    file_path=file_path,
                    kind=kind,
                    name=name,
                    qualified_name=".".join([*scope, name]),
                    signature=" ".join(signature.split()),
                    docstring=docstring,
                    decorators=decorators,
                    start_line=child.start_point[0] + 1,
                    end_line=child.end_point[0] + 1,
                    code=source[child.start_byte : child.end_byte].decode(
                        "utf-8",
                        errors="replace",
                    ),
                ),
            )
            if body is not None:
                self._visit(body, source, file_path, [*scope, name], kind, out)


def _text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace")
