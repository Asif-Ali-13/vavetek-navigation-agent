"""Validated navigation-scene aggregate."""

from dataclasses import dataclass
import math
from numbers import Real

from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point

_PREFERENCES = frozenset({"shortest", "clearance"})


def _finite_constraint(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise DomainValidationError(f"{field_name} must be a finite number.")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise DomainValidationError(f"{field_name} must be a finite number.") from exc
    if not math.isfinite(converted):
        raise DomainValidationError(f"{field_name} must be a finite number.")
    return converted


@dataclass(frozen=True, slots=True)
class Scene:
    """A complete, validated environment for route planning."""

    id: str
    bounds: Bounds
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: tuple[Obstacle, ...]
    preference: str

    def __post_init__(self) -> None:
        """Enforce scene-wide invariants after construction."""
        if not isinstance(self.id, str) or not self.id.strip():
            raise DomainValidationError("Scene id must be a non-empty string.")
        if not isinstance(self.bounds, Bounds):
            raise DomainValidationError("Scene bounds must be a Bounds instance.")
        if not isinstance(self.start, Point) or not isinstance(self.goal, Point):
            raise DomainValidationError("Scene start and goal must be Point instances.")

        for field_name in ("max_altitude", "max_distance", "clearance"):
            object.__setattr__(
                self,
                field_name,
                _finite_constraint(getattr(self, field_name), field_name),
            )
        if self.max_distance <= 0:
            raise DomainValidationError("max_distance must be positive.")
        if self.clearance < 0:
            raise DomainValidationError("clearance must be non-negative.")
        if not isinstance(self.preference, str) or self.preference not in _PREFERENCES:
            raise DomainValidationError(
                "preference must be either 'shortest' or 'clearance'."
            )
        if not isinstance(self.obstacles, (tuple, list)):
            raise DomainValidationError("obstacles must be a sequence of Obstacle instances.")
        obstacles = tuple(self.obstacles)
        if any(not isinstance(obstacle, Obstacle) for obstacle in obstacles):
            raise DomainValidationError("Every scene obstacle must be an Obstacle instance.")
        obstacle_ids = tuple(obstacle.obstacle_id for obstacle in obstacles)
        if len(set(obstacle_ids)) != len(obstacle_ids):
            raise DomainValidationError("Obstacle ids must be unique within a scene.")
        object.__setattr__(self, "obstacles", obstacles)
        if not self.bounds.contains(self.start):
            raise DomainValidationError("Scene start must be inside the operating bounds.")
        if not self.bounds.contains(self.goal):
            raise DomainValidationError("Scene goal must be inside the operating bounds.")
