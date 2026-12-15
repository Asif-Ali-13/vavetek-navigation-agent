"""JSON scene deserializer."""

import json
import math
from pathlib import Path
from typing import Any

from domain.exceptions import DomainValidationError, SceneParsingError
from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.scene import Scene

_SCENE_FIELDS = (
    "id",
    "bounds",
    "start",
    "goal",
    "max_altitude",
    "max_distance",
    "clearance",
    "obstacles",
    "preference",
)


class SceneParser:
    """Read scene JSON and construct validated domain models."""

    def parse_file(self, file_path: str | Path) -> Scene:
        """Load and parse a scene from a UTF-8 JSON file."""
        path = Path(file_path)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise SceneParsingError(f"Unable to read scene file '{path}': {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SceneParsingError(
                f"Scene file '{path}' contains malformed JSON: {exc.msg}."
            ) from exc
        return self.parse(data)

    def parse(self, data: Any) -> Scene:
        """Convert a decoded JSON object into a validated scene."""
        if not isinstance(data, dict):
            raise SceneParsingError("Scene JSON root must be an object.")
        missing_fields = [field for field in _SCENE_FIELDS if field not in data]
        if missing_fields:
            raise SceneParsingError(
                f"Scene is missing required field(s): {', '.join(missing_fields)}."
            )

        try:
            bounds_data = self._object(data["bounds"], "bounds")
            bounds = Bounds(
                min_point=self._point(bounds_data.get("min"), "bounds.min"),
                max_point=self._point(bounds_data.get("max"), "bounds.max"),
            )
            obstacles_data = data["obstacles"]
            if not isinstance(obstacles_data, list):
                raise SceneParsingError("Scene field 'obstacles' must be an array.")
            obstacles = tuple(
                self._obstacle(obstacle_data, index)
                for index, obstacle_data in enumerate(obstacles_data)
            )
            return Scene(
                id=self._string(data["id"], "id"),
                bounds=bounds,
                start=self._point(data["start"], "start"),
                goal=self._point(data["goal"], "goal"),
                max_altitude=self._number(data["max_altitude"], "max_altitude"),
                max_distance=self._number(data["max_distance"], "max_distance"),
                clearance=self._number(data["clearance"], "clearance"),
                obstacles=obstacles,
                preference=self._string(data["preference"], "preference"),
            )
        except DomainValidationError as exc:
            raise SceneParsingError(f"Invalid scene: {exc}") from exc

    @classmethod
    def _obstacle(cls, data: Any, index: int) -> Obstacle:
        label = f"obstacles[{index}]"
        obstacle_data = cls._object(data, label)
        return Obstacle(
            obstacle_id=cls._string(obstacle_data.get("id"), f"{label}.id"),
            min_point=cls._point(obstacle_data.get("min"), f"{label}.min"),
            max_point=cls._point(obstacle_data.get("max"), f"{label}.max"),
        )

    @staticmethod
    def _object(value: Any, field_name: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise SceneParsingError(f"Scene field '{field_name}' must be an object.")
        return value

    @staticmethod
    def _point(value: Any, field_name: str) -> Point:
        if not isinstance(value, list):
            raise SceneParsingError(f"Scene field '{field_name}' must be a 3-element array.")
        try:
            return Point.from_json_array(value)
        except DomainValidationError as exc:
            raise SceneParsingError(f"Invalid coordinate in '{field_name}': {exc}") from exc

    @staticmethod
    def _string(value: Any, field_name: str) -> str:
        if not isinstance(value, str):
            raise SceneParsingError(f"Scene field '{field_name}' must be a string.")
        return value

    @staticmethod
    def _number(value: Any, field_name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SceneParsingError(
                f"Scene field '{field_name}' must be a finite number."
            )
        try:
            number = float(value)
        except OverflowError as exc:
            raise SceneParsingError(
                f"Scene field '{field_name}' must be a finite number."
            ) from exc
        if not math.isfinite(number):
            raise SceneParsingError(
                f"Scene field '{field_name}' must be a finite number."
            )
        return number
