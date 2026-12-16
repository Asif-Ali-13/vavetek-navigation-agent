"""Versioned JSON persistence for effective navigation constraints."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

from application.result_models import ResultStatus
from domain.exceptions import DomainValidationError
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.scene import Scene
from infrastructure.storage.atomic_file import write_atomic_text

_SESSION_VERSION = 1
_ROOT_FIELDS = frozenset(
    {
        "version",
        "scene_id",
        "scene_fingerprint",
        "constraints",
        "last_request_id",
        "last_status",
    }
)
_CONSTRAINT_FIELDS = frozenset(
    {"max_altitude", "max_distance", "clearance", "preference", "obstacles"}
)


class SessionStoreError(ValueError):
    """Raised when persisted session state cannot be safely loaded or written."""


@dataclass(frozen=True, slots=True)
class SessionLoadResult:
    """Effective scene plus safe metadata from an optional session file."""

    scene: Scene
    loaded: bool
    last_request_id: str | None = None
    last_status: str | None = None


class JsonSessionStore:
    """Load and atomically save only validated scene constraints and metadata."""

    def load(self, path: str | Path, base_scene: Scene) -> SessionLoadResult:
        if not isinstance(base_scene, Scene):
            raise SessionStoreError("A validated base scene is required.")
        session_path = Path(path)
        try:
            session_path.stat()
        except FileNotFoundError:
            return SessionLoadResult(base_scene, False)
        except OSError as exc:
            raise SessionStoreError(
                f"Unable to access session file '{session_path}'."
            ) from exc
        try:
            text = session_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise SessionStoreError(
                f"Unable to read session file '{session_path}'."
            ) from exc
        try:
            payload = json.loads(
                text,
                parse_constant=self._reject_constant,
                object_pairs_hook=self._unique_object,
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise SessionStoreError(
                f"Session file '{session_path}' contains malformed JSON."
            ) from exc

        if not isinstance(payload, dict) or set(payload) != _ROOT_FIELDS:
            raise SessionStoreError("Session file has an unsupported structure.")
        version = payload["version"]
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != _SESSION_VERSION
        ):
            raise SessionStoreError("Session file has an unsupported version.")
        if payload["scene_id"] != base_scene.id:
            raise SessionStoreError("Session file belongs to a different scene.")
        expected_fingerprint = self._scene_fingerprint(base_scene)
        if payload["scene_fingerprint"] != expected_fingerprint:
            raise SessionStoreError(
                "Session file does not match the original scene inputs."
            )
        constraints = payload["constraints"]
        if not isinstance(constraints, Mapping) or set(constraints) != _CONSTRAINT_FIELDS:
            raise SessionStoreError("Session constraints have an unsupported structure.")

        try:
            updated_scene = replace(
                base_scene,
                max_altitude=self._number(
                    constraints["max_altitude"], "max_altitude"
                ),
                max_distance=self._number(
                    constraints["max_distance"], "max_distance"
                ),
                clearance=self._number(constraints["clearance"], "clearance"),
                preference=self._preference(constraints["preference"]),
                obstacles=self._obstacles(constraints["obstacles"]),
            )
        except (DomainValidationError, TypeError, ValueError) as exc:
            raise SessionStoreError("Session contains invalid scene constraints.") from exc

        last_request_id = payload["last_request_id"]
        last_status = payload["last_status"]
        if last_request_id is not None and (
            not isinstance(last_request_id, str) or not last_request_id.strip()
        ):
            raise SessionStoreError("Session last_request_id is invalid.")
        if last_status is not None and (
            not isinstance(last_status, str)
            or last_status not in {status.value for status in ResultStatus}
            or last_status == ResultStatus.ERROR.value
        ):
            raise SessionStoreError("Session last_status is invalid.")
        return SessionLoadResult(
            updated_scene, True, last_request_id, last_status
        )

    def save(
        self,
        path: str | Path,
        base_scene: Scene,
        effective_scene: Scene,
        *,
        request_id: str,
        result_status: ResultStatus,
    ) -> None:
        if not isinstance(base_scene, Scene) or not isinstance(effective_scene, Scene):
            raise SessionStoreError("Session persistence requires validated scenes.")
        if self._fixed_geometry_fingerprint(
            base_scene
        ) != self._fixed_geometry_fingerprint(effective_scene):
            raise SessionStoreError(
                "Session persistence cannot change fixed scene geometry."
            )
        if not isinstance(request_id, str) or not request_id.strip():
            raise SessionStoreError("request_id must be a non-empty string.")
        if not isinstance(result_status, ResultStatus) or result_status is ResultStatus.ERROR:
            raise SessionStoreError("Only completed non-error requests can be persisted.")

        payload = {
            "version": _SESSION_VERSION,
            "scene_id": base_scene.id,
            "scene_fingerprint": self._scene_fingerprint(base_scene),
            "constraints": {
                "max_altitude": effective_scene.max_altitude,
                "max_distance": effective_scene.max_distance,
                "clearance": effective_scene.clearance,
                "preference": effective_scene.preference,
                "obstacles": [
                    {
                        "id": obstacle.obstacle_id,
                        "min": obstacle.min_point.to_json_array(),
                        "max": obstacle.max_point.to_json_array(),
                    }
                    for obstacle in effective_scene.obstacles
                ],
            },
            "last_request_id": request_id,
            "last_status": result_status.value,
        }
        try:
            encoded = json.dumps(
                payload, ensure_ascii=False, allow_nan=False, indent=2
            )
            write_atomic_text(path, encoded + "\n")
        except (OSError, TypeError, ValueError) as exc:
            raise SessionStoreError("Unable to atomically write session state.") from exc

    @staticmethod
    def _number(value: Any, field_name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise SessionStoreError(f"Session field '{field_name}' must be numeric.")
        try:
            number = float(value)
        except OverflowError as exc:
            raise SessionStoreError(
                f"Session field '{field_name}' must be finite."
            ) from exc
        if not math.isfinite(number):
            raise SessionStoreError(f"Session field '{field_name}' must be finite.")
        return number

    @staticmethod
    def _preference(value: Any) -> str:
        if value not in ("shortest", "clearance"):
            raise SessionStoreError("Session preference is invalid.")
        return value

    @classmethod
    def _obstacles(cls, value: Any) -> tuple[Obstacle, ...]:
        if not isinstance(value, list):
            raise SessionStoreError("Session obstacles must be an array.")
        obstacles: list[Obstacle] = []
        for item in value:
            if not isinstance(item, Mapping) or set(item) != {"id", "min", "max"}:
                raise SessionStoreError("Session obstacle has an unsupported structure.")
            obstacle_id = item["id"]
            if not isinstance(obstacle_id, str) or not obstacle_id.strip():
                raise SessionStoreError("Session obstacle ID is invalid.")
            minimum = cls._point(item["min"], "obstacle.min")
            maximum = cls._point(item["max"], "obstacle.max")
            obstacles.append(Obstacle(obstacle_id, minimum, maximum))
        return tuple(obstacles)

    @classmethod
    def _point(cls, value: Any, field_name: str) -> Point:
        if not isinstance(value, list) or len(value) != 3:
            raise SessionStoreError(f"Session field '{field_name}' must be a 3D point.")
        coordinates = [
            cls._number(coordinate, field_name) for coordinate in value
        ]
        return Point(coordinates[0], coordinates[1], coordinates[2])

    @staticmethod
    def _scene_fingerprint(scene: Scene) -> str:
        scene_identity = {
            "scene_id": scene.id,
            "bounds": {
                "min": scene.bounds.min_point.to_json_array(),
                "max": scene.bounds.max_point.to_json_array(),
            },
            "start": scene.start.to_json_array(),
            "goal": scene.goal.to_json_array(),
            "max_altitude": scene.max_altitude,
            "max_distance": scene.max_distance,
            "clearance": scene.clearance,
            "preference": scene.preference,
            "obstacles": [
                {
                    "id": obstacle.obstacle_id,
                    "min": obstacle.min_point.to_json_array(),
                    "max": obstacle.max_point.to_json_array(),
                }
                for obstacle in scene.obstacles
            ],
        }
        canonical = json.dumps(
            scene_identity,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _fixed_geometry_fingerprint(scene: Scene) -> str:
        fixed_geometry = {
            "scene_id": scene.id,
            "bounds": {
                "min": scene.bounds.min_point.to_json_array(),
                "max": scene.bounds.max_point.to_json_array(),
            },
            "start": scene.start.to_json_array(),
            "goal": scene.goal.to_json_array(),
        }
        canonical = json.dumps(
            fixed_geometry,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key.")
            result[key] = value
        return result

    @staticmethod
    def _reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON numeric constant '{value}'.")
