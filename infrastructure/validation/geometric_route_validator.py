"""Deterministic route validation using the geometry abstraction."""

from collections.abc import Sequence

from application.interfaces.geometry_service import GeometryService
from domain.exceptions import DomainValidationError
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_validation_result import (
    RouteValidationResult,
    ValidationCheck,
)
from domain.models.scene import Scene

_MAX_WAYPOINTS = 30
_DISTANCE_TOLERANCE_M = 1e-6
_CLEARANCE_TOLERANCE_M = 1e-6


class GeometricRouteValidator:
    """Validate all route constraints with injected deterministic geometry.

    Bounds and altitude are checked at every waypoint. Because bounds form a
    convex box and the altitude constraint is a half-space, each straight
    segment between compliant endpoints also satisfies those constraints.
    Obstacle clearance is measured exactly over complete polyline segments by
    the injected geometry service.
    """

    def __init__(self, geometry: GeometryService) -> None:
        """Create a validator with its geometry dependency supplied by caller."""
        if geometry is None:
            raise DomainValidationError("A GeometryService is required.")
        self._geometry = geometry

    def validate(self, scene: Scene, candidate: RouteCandidate) -> RouteValidationResult:
        """Calculate route metrics and check each applicable scene constraint."""
        self._validate_inputs(scene, candidate)
        waypoints = candidate.waypoints
        length = self._geometry.route_length(waypoints)
        minimum_clearance = self._minimum_clearance(scene, waypoints)
        checks = (
            self._check_waypoint_count(waypoints),
            self._check_start_goal(scene, waypoints),
            self._check_bounds(scene, waypoints),
            self._check_altitude(scene, waypoints),
            self._check_clearance(scene, minimum_clearance, len(waypoints)),
            self._check_distance(scene, length),
        )
        return RouteValidationResult(
            candidate_id=candidate.candidate_id,
            length_m=round(length, 3),
            min_clearance_m=(
                round(minimum_clearance, 3)
                if minimum_clearance is not None
                else None
            ),
            checks=checks,
        )

    @staticmethod
    def _validate_inputs(scene: Scene, candidate: RouteCandidate) -> None:
        if not isinstance(scene, Scene):
            raise DomainValidationError("Route validation requires a Scene.")
        if not isinstance(candidate, RouteCandidate):
            raise DomainValidationError(
                "Route validation requires a RouteCandidate."
            )

    def _minimum_clearance(
        self, scene: Scene, waypoints: Sequence[Point]
    ) -> float | None:
        if not scene.obstacles or len(waypoints) < 2:
            return None
        return min(
            self._geometry.polyline_to_obstacle_distance(waypoints, obstacle)
            for obstacle in scene.obstacles
        )

    @staticmethod
    def _check_waypoint_count(waypoints: Sequence[Point]) -> ValidationCheck:
        count = len(waypoints)
        passed = 2 <= count <= _MAX_WAYPOINTS
        reason = (
            None
            if passed
            else f"Route has {count} waypoints; expected between 2 and {_MAX_WAYPOINTS}."
        )
        return ValidationCheck("waypoint_count", passed, reason)

    @staticmethod
    def _check_start_goal(
        scene: Scene, waypoints: Sequence[Point]
    ) -> ValidationCheck:
        passed = (
            len(waypoints) >= 2
            and waypoints[0] == scene.start
            and waypoints[-1] == scene.goal
        )
        reason = (
            None
            if passed
            else "The first and last waypoints must match the scene start and goal."
        )
        return ValidationCheck("start_goal", passed, reason)

    @staticmethod
    def _check_bounds(
        scene: Scene, waypoints: Sequence[Point]
    ) -> ValidationCheck:
        passed = all(scene.bounds.contains(point) for point in waypoints)
        reason = (
            None
            if passed
            else "One or more waypoints lie outside the inclusive scene bounds."
        )
        return ValidationCheck("bounds", passed, reason)

    @staticmethod
    def _check_altitude(
        scene: Scene, waypoints: Sequence[Point]
    ) -> ValidationCheck:
        passed = all(point.z <= scene.max_altitude for point in waypoints)
        reason = (
            None
            if passed
            else f"One or more waypoints exceed max_altitude ({scene.max_altitude} m)."
        )
        return ValidationCheck("altitude", passed, reason)

    @staticmethod
    def _check_clearance(
        scene: Scene,
        minimum_clearance: float | None,
        waypoint_count: int,
    ) -> ValidationCheck:
        if not scene.obstacles:
            return ValidationCheck("obstacle_clearance", True)
        if waypoint_count < 2 or minimum_clearance is None:
            return ValidationCheck(
                "obstacle_clearance",
                False,
                "Obstacle clearance cannot be calculated for fewer than two waypoints.",
            )
        passed = (
            minimum_clearance + _CLEARANCE_TOLERANCE_M >= scene.clearance
        )
        reason = (
            None
            if passed
            else (
                f"Minimum clearance {minimum_clearance:.6f} m is below the "
                f"required {scene.clearance:.6f} m."
            )
        )
        return ValidationCheck("obstacle_clearance", passed, reason)

    @staticmethod
    def _check_distance(scene: Scene, length: float) -> ValidationCheck:
        passed = length <= scene.max_distance + _DISTANCE_TOLERANCE_M
        reason = (
            None
            if passed
            else (
                f"Route length {length:.6f} m exceeds max_distance "
                f"({scene.max_distance:.6f} m)."
            )
        )
        return ValidationCheck("distance", passed, reason)
