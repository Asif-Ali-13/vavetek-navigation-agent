"""Three-dimensional coordinate value object."""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Sequence

from domain.exceptions import DomainValidationError


def _finite_float(value: object, coordinate: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise DomainValidationError(f"{coordinate} must be a finite number.")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise DomainValidationError(f"{coordinate} must be a finite number.") from exc
    if not math.isfinite(converted):
        raise DomainValidationError(f"{coordinate} must be a finite number.")
    return converted


@dataclass(frozen=True, slots=True)
class Point:
    """An immutable point in three-dimensional space."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        """Validate and normalize all coordinates to finite floats."""
        for coordinate in ("x", "y", "z"):
            object.__setattr__(
                self, coordinate, _finite_float(getattr(self, coordinate), coordinate)
            )

    @classmethod
    def from_json_array(cls, values: Sequence[Real]) -> "Point":
        """Create a point from a three-element coordinate array."""
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise DomainValidationError("A point must be a three-element array.")
        if len(values) != 3:
            raise DomainValidationError(
                f"A point must contain exactly 3 coordinates; got {len(values)}."
            )
        return cls(values[0], values[1], values[2])

    def to_json_array(self) -> list[float]:
        """Return coordinates in the assignment's JSON-array format."""
        return [self.x, self.y, self.z]
