"""Abstraction for geometric calculations used by application services."""

from typing import Protocol, Sequence

from domain.models.obstacle import Obstacle
from domain.models.point import Point


class GeometryService(Protocol):
    """Contract for distance and route-length calculations."""

    def distance(self, first: Point, second: Point) -> float:
        """Return Euclidean distance between two points."""
        ...

    def point_to_aabb_distance(self, point: Point, obstacle: Obstacle) -> float:
        """Return the minimum distance from a point to an obstacle box."""
        ...

    def segment_to_aabb_distance(
        self, start: Point, end: Point, obstacle: Obstacle
    ) -> float:
        """Return the minimum distance between a segment and an obstacle box."""
        ...

    def polyline_to_obstacle_distance(
        self, waypoints: Sequence[Point], obstacle: Obstacle
    ) -> float:
        """Return minimum distance; reject empty or single-waypoint polylines."""
        ...

    def route_length(self, waypoints: Sequence[Point]) -> float:
        """Return route length; empty and single-waypoint routes have length zero."""
        ...
