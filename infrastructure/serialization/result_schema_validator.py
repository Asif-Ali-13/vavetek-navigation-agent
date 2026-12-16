"""JSON Schema validation for assignment result documents."""

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError


class ResultSchemaLoadError(RuntimeError):
    """Raised when the supplied result schema cannot be loaded or is invalid."""


class ResultSchemaValidationError(ValueError):
    """Raised when a result document violates the supplied JSON Schema."""


class ResultSchemaValidator:
    """Validate documents against an explicitly supplied assignment schema."""

    def __init__(self, schema_path: str | Path) -> None:
        path = Path(schema_path)
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ResultSchemaLoadError(
                f"Unable to load result schema '{path}': {exc}"
            ) from exc
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ResultSchemaLoadError(
                f"Result schema '{path}' is invalid: {exc.message}"
            ) from exc
        self._validator = Draft202012Validator(schema)

    def validate(self, document: Any) -> None:
        """Raise a path-specific error if a result document is invalid."""
        try:
            self._validator.validate(document)
        except ValidationError as exc:
            location = "$"
            for part in exc.absolute_path:
                location += f"[{part!r}]" if isinstance(part, str) else f"[{part}]"
            raise ResultSchemaValidationError(
                f"Result document violates the schema at {location}: {exc.message}"
            ) from exc
