"""Deterministic geometric route-candidate generation."""

from collections.abc import Sequence
import hashlib
import json
import math

from domain.exceptions import DomainValidationError
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.scene import Scene

_AXES = ("x", "y", "z")
_CORRIDOR_AXES = ("y", "x")
_FACE_MARGINS = (0.1, 0.5, 1.5)
_BOUND_MARGINS = (0.1, 0.5, 1.5)
_BATCH_SIZE = 12
_MAX_CORRIDOR_COORDINATES = 12
_MAX_CANDIDATES = 128


class GeometricRouteGenerator:
    """Propose direct, corridor, and altitude routes in stable bounded batches.

    Candidates are geometric proposals only. Obstacle intersections, route
    clearance, and route length are deliberately left to later validators.
    The route pool is capped at 128 distinct candidates per scene and calls
    return at most 12 unseen routes. Progress is stateless: callers pass the
    cumulative previously generated candidates on each call.
    """

    def generate(
        self,
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> tuple[RouteCandidate, ...]:
        """Return the next deterministic batch of routes not seen previously.

        ``attempt_number`` is the caller's one-based planning-attempt context.
        Candidate pagination is based on waypoint sequences in
        ``previously_generated``, not on arithmetic offsets into the route pool.
        """
        self._validate_context(scene, attempt_number, previously_generated)
        if not self._endpoints_within_altitude_limit(scene):
            return ()

        candidates = self._candidate_routes(scene)
        prior_routes = {
            candidate.waypoints for candidate in previously_generated
        }
        unseen = tuple(
            waypoints for waypoints in candidates if waypoints not in prior_routes
        )
        return tuple(
            RouteCandidate(
                candidate_id=self._candidate_id(waypoints),
                waypoints=waypoints,
            )
            for waypoints in unseen[:_BATCH_SIZE]
        )

    @staticmethod
    def _validate_context(
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> None:
        if not isinstance(scene, Scene):
            raise DomainValidationError("Route generation requires a Scene.")
        if (
            isinstance(attempt_number, bool)
            or not isinstance(attempt_number, int)
            or attempt_number < 1
        ):
            raise DomainValidationError("attempt_number must be a positive integer.")
        if isinstance(previously_generated, (str, bytes, bytearray)) or not isinstance(
            previously_generated, Sequence
        ):
            raise DomainValidationError(
                "previously_generated must be a sequence of RouteCandidate instances."
            )
        if any(
            not isinstance(candidate, RouteCandidate)
            for candidate in previously_generated
        ):
            raise DomainValidationError(
                "previously_generated must contain only RouteCandidate instances."
            )

    @classmethod
    def _candidate_routes(cls, scene: Scene) -> tuple[tuple[Point, ...], ...]:
        routes: list[tuple[Point, ...]] = []
        seen: set[tuple[Point, ...]] = set()

        cls._add_route(routes, seen, (scene.start, scene.goal), scene)
        coordinates = {
            axis: cls._corridor_coordinates(scene, axis)
            for axis in _CORRIDOR_AXES
        }
        for axis in _CORRIDOR_AXES:
            for coordinate in coordinates[axis]:
                cls._add_route(
                    routes,
                    seen,
                    cls._axis_corridor(scene.start, scene.goal, axis, coordinate),
                    scene,
                )
                if len(routes) >= _MAX_CANDIDATES:
                    return tuple(routes)

        for altitude in cls._altitude_coordinates(scene):
            cls._add_route(
                routes,
                seen,
                cls._axis_corridor(scene.start, scene.goal, "z", altitude),
                scene,
            )
            if len(routes) >= _MAX_CANDIDATES:
                return tuple(routes)

        for x_coordinate in coordinates["x"]:
            for y_coordinate in coordinates["y"]:
                for x_first in (True, False):
                    cls._add_route(
                        routes,
                        seen,
                        cls._two_axis_corridor(
                            scene.start,
                            scene.goal,
                            x_coordinate,
                            y_coordinate,
                            x_first,
                        ),
                        scene,
                    )
                    if len(routes) >= _MAX_CANDIDATES:
                        return tuple(routes)
        return tuple(routes)

    @classmethod
    def _corridor_coordinates(cls, scene: Scene, axis: str) -> tuple[float, ...]:
        coordinates: set[float] = set()
        clearance = scene.clearance
        offsets = tuple(clearance + margin for margin in _FACE_MARGINS)

        for obstacle in scene.obstacles:
            minimum = getattr(obstacle.min_point, axis)
            maximum = getattr(obstacle.max_point, axis)
            for offset in offsets:
                coordinates.update(
                    value
                    for value in (minimum - offset, maximum + offset)
                    if math.isfinite(value)
                )

        lower = getattr(scene.bounds.min_point, axis)
        upper = getattr(scene.bounds.max_point, axis)
        for margin in _BOUND_MARGINS:
            coordinates.update(
                value
                for value in (lower + margin, upper - margin)
                if math.isfinite(value)
            )

        bounded = tuple(
            coordinate
            for coordinate in sorted(coordinates)
            if cls._coordinate_within_bounds(scene, axis, coordinate)
        )
        return cls._limit_coordinates(bounded)

    @classmethod
    def _altitude_coordinates(cls, scene: Scene) -> tuple[float, ...]:
        highest_endpoint = max(scene.start.z, scene.goal.z)
        altitude_cap = min(scene.max_altitude, scene.bounds.max_point.z)
        coordinates: set[float] = set()
        for obstacle in scene.obstacles:
            for margin in _FACE_MARGINS:
                altitude = obstacle.max_point.z + scene.clearance + margin
                if math.isfinite(altitude):
                    coordinates.add(altitude)

        lower = scene.bounds.min_point.z
        upper = scene.bounds.max_point.z
        for margin in _BOUND_MARGINS:
            coordinates.update(
                altitude
                for altitude in (lower + margin, upper - margin)
                if math.isfinite(altitude)
            )

        bounded = tuple(
            altitude
            for altitude in sorted(coordinates)
            if highest_endpoint < altitude <= altitude_cap
            and scene.bounds.min_point.z <= altitude
        )
        return cls._limit_coordinates(bounded)

    @staticmethod
    def _limit_coordinates(coordinates: tuple[float, ...]) -> tuple[float, ...]:
        """Sample an ordered coordinate list evenly when it exceeds its cap."""
        if len(coordinates) <= _MAX_CORRIDOR_COORDINATES:
            return coordinates
        last_index = len(coordinates) - 1
        indexes = {
            round(index * last_index / (_MAX_CORRIDOR_COORDINATES - 1))
            for index in range(_MAX_CORRIDOR_COORDINATES)
        }
        return tuple(coordinates[index] for index in sorted(indexes))

    @staticmethod
    def _coordinate_within_bounds(scene: Scene, axis: str, coordinate: float) -> bool:
        return getattr(scene.bounds.min_point, axis) <= coordinate <= getattr(
            scene.bounds.max_point, axis
        )

    @staticmethod
    def _axis_corridor(
        start: Point, goal: Point, axis: str, coordinate: float
    ) -> tuple[Point, ...]:
        start_coordinates = {name: getattr(start, name) for name in _AXES}
        goal_coordinates = {name: getattr(goal, name) for name in _AXES}
        start_coordinates[axis] = coordinate
        goal_coordinates[axis] = coordinate
        return (
            start,
            Point(**start_coordinates),
            Point(**goal_coordinates),
            goal,
        )

    @staticmethod
    def _two_axis_corridor(
        start: Point,
        goal: Point,
        x_coordinate: float,
        y_coordinate: float,
        x_first: bool,
    ) -> tuple[Point, ...]:
        """Build an orthogonal two-corridor route with multiple bends."""
        if x_first:
            middle = (
                Point(x_coordinate, start.y, start.z),
                Point(x_coordinate, y_coordinate, start.z),
                Point(goal.x, y_coordinate, start.z),
                Point(goal.x, goal.y, start.z),
            )
        else:
            middle = (
                Point(start.x, y_coordinate, start.z),
                Point(x_coordinate, y_coordinate, start.z),
                Point(x_coordinate, goal.y, start.z),
                Point(goal.x, goal.y, start.z),
            )
        return (start, *middle, goal)

    @staticmethod
    def _add_route(
        routes: list[tuple[Point, ...]],
        seen: set[tuple[Point, ...]],
        waypoints: tuple[Point, ...],
        scene: Scene,
    ) -> None:
        if len(routes) >= _MAX_CANDIDATES or len(waypoints) < 2:
            return
        if len(waypoints) > 30 or not all(
            scene.bounds.contains(point)
            and point.z <= scene.max_altitude
            and all(math.isfinite(value) for value in (point.x, point.y, point.z))
            for point in waypoints
        ):
            return

        # Remove redundant interior points while keeping both endpoints.
        compacted = [waypoints[0]]
        for point in waypoints[1:-1]:
            if point != compacted[-1]:
                compacted.append(point)
        compacted.append(waypoints[-1])
        route = tuple(compacted)
        if route not in seen:
            seen.add(route)
            routes.append(route)

    @staticmethod
    def _endpoints_within_altitude_limit(scene: Scene) -> bool:
        return (
            scene.start.z <= scene.max_altitude
            and scene.goal.z <= scene.max_altitude
        )

    @staticmethod
    def _candidate_id(waypoints: tuple[Point, ...]) -> str:
        coordinates = [
            [
                0.0 if coordinate == 0.0 else coordinate
                for coordinate in (point.x, point.y, point.z)
            ]
            for point in waypoints
        ]
        encoded = json.dumps(coordinates, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()
        return f"route-{digest}"
