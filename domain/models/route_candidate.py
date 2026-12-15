"""Immutable proposed route model."""

from collections.abc import Sequence
from dataclasses import dataclass

from domain.exceptions import DomainValidationError
from domain.models.point import Point


@dataclass(frozen=True, slots=True)
class RouteCandidate:
    """A stable-identified, unvalidated sequence of route waypoints."""

    candidate_id: str
    waypoints: tuple[Point, ...]

    def __init__(self, candidate_id: str, waypoints: Sequence[Point]) -> None:
        """Validate inputs and retain waypoints as an immutable tuple."""
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise DomainValidationError("Candidate id must be a non-empty string.")
        if isinstance(waypoints, (str, bytes, bytearray)) or not isinstance(
            waypoints, Sequence
        ):
            raise DomainValidationError("Candidate waypoints must be a sequence.")
        immutable_waypoints = tuple(waypoints)
        if len(immutable_waypoints) < 2:
            raise DomainValidationError(
                "A route candidate must contain at least two waypoints."
            )
        if any(not isinstance(waypoint, Point) for waypoint in immutable_waypoints):
            raise DomainValidationError(
                "Every route candidate waypoint must be a Point instance."
            )
        object.__setattr__(self, "candidate_id", candidate_id)
        object.__setattr__(self, "waypoints", immutable_waypoints)
