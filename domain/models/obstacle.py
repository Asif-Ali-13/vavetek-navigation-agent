"""Axis-aligned bounding-box obstacle."""

from dataclasses import dataclass

from domain.exceptions import DomainValidationError
from domain.models.point import Point


@dataclass(frozen=True, slots=True)
class Obstacle:
    """An immutable obstacle represented by its inclusive AABB corners."""

    obstacle_id: str
    min_point: Point
    max_point: Point

    def __post_init__(self) -> None:
        """Validate the identifier and ordered AABB corners."""
        if not isinstance(self.obstacle_id, str) or not self.obstacle_id.strip():
            raise DomainValidationError("Obstacle id must be a non-empty string.")
        if not isinstance(self.min_point, Point) or not isinstance(self.max_point, Point):
            raise DomainValidationError("Obstacle corners must be Point instances.")
        for axis in ("x", "y", "z"):
            if getattr(self.min_point, axis) > getattr(self.max_point, axis):
                raise DomainValidationError(
                    f"Obstacle minimum {axis} must not exceed its maximum."
                )

    def contains(self, point: Point) -> bool:
        """Return whether a point lies inside or on the obstacle surface."""
        if not isinstance(point, Point):
            raise DomainValidationError("The value checked against an obstacle must be a Point.")
        return all(
            getattr(self.min_point, axis)
            <= getattr(point, axis)
            <= getattr(self.max_point, axis)
            for axis in ("x", "y", "z")
        )
