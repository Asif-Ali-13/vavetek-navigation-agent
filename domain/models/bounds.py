"""Operating-space bounds."""

from dataclasses import dataclass

from domain.exceptions import DomainValidationError
from domain.models.point import Point


@dataclass(frozen=True, slots=True)
class Bounds:
    """Inclusive axis-aligned bounds for a three-dimensional operating space."""

    min_point: Point
    max_point: Point

    def __post_init__(self) -> None:
        """Ensure the minimum corner does not exceed the maximum corner."""
        if not isinstance(self.min_point, Point) or not isinstance(self.max_point, Point):
            raise DomainValidationError("Bounds corners must be Point instances.")
        for axis in ("x", "y", "z"):
            if getattr(self.min_point, axis) > getattr(self.max_point, axis):
                raise DomainValidationError(
                    f"Bounds minimum {axis} must not exceed its maximum."
                )

    def contains(self, point: Point) -> bool:
        """Return whether a point lies inside or on every bound face."""
        if not isinstance(point, Point):
            raise DomainValidationError("The value checked against bounds must be a Point.")
        return all(
            getattr(self.min_point, axis)
            <= getattr(point, axis)
            <= getattr(self.max_point, axis)
            for axis in ("x", "y", "z")
        )
