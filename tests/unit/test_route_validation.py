"""Focused tests for deterministic route validation."""

import math
from pathlib import Path

import pytest

from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_validation_result import (
    RouteValidationResult,
    ValidationCheck,
)
from domain.models.scene import Scene
from infrastructure.geometry.euclidean_geometry import EuclideanGeometry
from infrastructure.parsers.scene_parser import SceneParser
from infrastructure.validation.geometric_route_validator import (
    GeometricRouteValidator,
)

DATASET_DIR = Path(__file__).parents[2] / "datasets"


def _scene(
    obstacles: tuple[Obstacle, ...] = (),
    *,
    max_altitude: float = 9,
    max_distance: float = 30,
    clearance: float = 0.5,
) -> Scene:
    return Scene(
        id="validation-test",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        obstacles=obstacles,
        preference="shortest",
    )


def _candidate(*waypoints: Point) -> RouteCandidate:
    return RouteCandidate("test-route", waypoints)


def _case(filename: str) -> Scene:
    return SceneParser().parse_file(DATASET_DIR / filename)


def _validator() -> GeometricRouteValidator:
    return GeometricRouteValidator(EuclideanGeometry())


def _check(result: RouteValidationResult, name: str) -> ValidationCheck:
    return next(check for check in result.checks if check.name == name)


def _malformed_candidate(waypoints: tuple[Point, ...]) -> RouteCandidate:
    """Construct an invalid model solely to exercise defensive count checks."""
    candidate = object.__new__(RouteCandidate)
    object.__setattr__(candidate, "candidate_id", "malformed")
    object.__setattr__(candidate, "waypoints", waypoints)
    return candidate


def test_valid_direct_route_without_obstacles_has_deterministic_metrics() -> None:
    scene = _scene()
    result = _validator().validate(scene, _candidate(scene.start, scene.goal))

    assert result.is_valid
    assert result.candidate_id == "test-route"
    assert result.length_m == 8.0
    assert result.min_clearance_m is None
    assert all(check.passed for check in result.checks)
    assert result.rejection_reasons == ()


def test_valid_route_around_case_a_obstacle() -> None:
    scene = _case("case_a.json")
    route = _candidate(
        scene.start,
        Point(3, 2.5, 2),
        Point(7, 2.5, 2),
        scene.goal,
    )

    result = _validator().validate(scene, route)

    assert result.is_valid
    assert result.length_m == round(2 * math.sqrt(10.25) + 4, 3)
    assert result.min_clearance_m == 0.5


def test_direct_route_through_case_c_wall_fails_clearance() -> None:
    scene = _case("case_c.json")
    result = _validator().validate(scene, _candidate(scene.start, scene.goal))

    assert not result.is_valid
    assert not _check(result, "obstacle_clearance").passed
    assert "below the required" in result.rejection_reasons[0]
    assert result.min_clearance_m == 0.0


def test_route_below_required_clearance_is_rejected() -> None:
    obstacle = Obstacle("nearby", Point(4, 3, 0), Point(6, 7, 5))
    scene = _scene((obstacle,))
    result = _validator().validate(
        scene,
        _candidate(scene.start, Point(3, 2.7, 2), Point(7, 2.7, 2), scene.goal),
    )

    assert not _check(result, "obstacle_clearance").passed
    assert result.min_clearance_m == 0.3


def test_clearance_within_tolerance_is_valid() -> None:
    obstacle = Obstacle("nearby", Point(4, 3, 0), Point(6, 7, 5))
    scene = _scene((obstacle,))
    result = _validator().validate(
        scene,
        _candidate(
            scene.start,
            Point(3, 2.5000005, 2),
            Point(7, 2.5000005, 2),
            scene.goal,
        ),
    )

    assert _check(result, "obstacle_clearance").passed
    assert result.min_clearance_m == 0.5


def test_clearance_beyond_tolerance_is_invalid() -> None:
    obstacle = Obstacle("nearby", Point(4, 3, 0), Point(6, 7, 5))
    scene = _scene((obstacle,))
    result = _validator().validate(
        scene,
        _candidate(
            scene.start,
            Point(3, 2.500002, 2),
            Point(7, 2.500002, 2),
            scene.goal,
        ),
    )

    assert not _check(result, "obstacle_clearance").passed


def test_route_over_maximum_distance_is_rejected() -> None:
    scene = _scene(max_distance=7.9)
    result = _validator().validate(scene, _candidate(scene.start, scene.goal))

    assert not _check(result, "distance").passed
    assert result.length_m == 8.0


def test_route_at_maximum_distance_threshold_is_valid() -> None:
    scene = _scene(max_distance=8.0)
    result = _validator().validate(scene, _candidate(scene.start, scene.goal))

    assert _check(result, "distance").passed


def test_distance_within_tolerance_is_valid() -> None:
    scene = _scene(max_distance=8.0 - 0.5e-6)
    result = _validator().validate(scene, _candidate(scene.start, scene.goal))

    assert _check(result, "distance").passed


def test_route_exceeding_maximum_altitude_is_rejected() -> None:
    scene = _scene(max_altitude=3)
    result = _validator().validate(
        scene,
        _candidate(scene.start, Point(5, 5, 4), scene.goal),
    )

    assert not _check(result, "altitude").passed


def test_route_leaving_inclusive_scene_bounds_is_rejected() -> None:
    scene = _scene()
    result = _validator().validate(
        scene,
        _candidate(scene.start, Point(-0.1, 5, 2), scene.goal),
    )

    assert not _check(result, "bounds").passed
    assert "outside the inclusive" in result.rejection_reasons[0]


def test_waypoints_on_inclusive_bound_faces_are_valid() -> None:
    scene = _scene()
    result = _validator().validate(
        scene,
        _candidate(
            scene.start,
            Point(0, 5, 2),
            Point(10, 5, 2),
            scene.goal,
        ),
    )

    assert _check(result, "bounds").passed


def test_altitude_equal_to_maximum_is_valid() -> None:
    scene = _scene(max_altitude=3)
    result = _validator().validate(
        scene,
        _candidate(scene.start, Point(5, 5, 3), scene.goal),
    )

    assert _check(result, "altitude").passed


def test_incorrect_start_or_goal_is_rejected() -> None:
    scene = _scene()
    wrong_start = _validator().validate(
        scene,
        _candidate(Point(2, 5, 2), scene.goal),
    )
    wrong_goal = _validator().validate(
        scene,
        _candidate(scene.start, Point(8, 5, 2)),
    )

    assert not _check(wrong_start, "start_goal").passed
    assert not _check(wrong_goal, "start_goal").passed


def test_too_few_waypoints_are_reported_as_invalid() -> None:
    scene = _scene()
    candidate = _malformed_candidate((scene.start,))

    result = _validator().validate(scene, candidate)

    assert not _check(result, "waypoint_count").passed
    assert not _check(result, "start_goal").passed


def test_more_than_30_waypoints_are_rejected() -> None:
    scene = _scene()
    candidate = _candidate(scene.start, *([scene.start] * 29), scene.goal)

    result = _validator().validate(scene, candidate)

    assert len(candidate.waypoints) == 31
    assert not _check(result, "waypoint_count").passed


def test_multiple_obstacles_contribute_to_minimum_clearance() -> None:
    scene = _case("case_b.json")
    route = _candidate(
        scene.start,
        Point(3, 2.5, 2),
        Point(7, 2.5, 2),
        scene.goal,
    )

    result = _validator().validate(scene, route)

    assert result.is_valid
    assert result.min_clearance_m == 0.5


def test_zero_obstacle_scene_passes_clearance_vacuously() -> None:
    scene = _scene()
    result = _validator().validate(scene, _candidate(scene.start, scene.goal))

    assert _check(result, "obstacle_clearance").passed
    assert result.min_clearance_m is None


def test_non_finite_coordinates_are_rejected_by_point_model() -> None:
    with pytest.raises(DomainValidationError, match="finite"):
        Point(math.inf, 5, 2)


def test_validator_requires_injected_geometry_service() -> None:
    with pytest.raises(DomainValidationError, match="GeometryService"):
        GeometricRouteValidator(None)  # type: ignore[arg-type]


def test_validation_result_is_immutable_and_exposes_failure_reasons() -> None:
    scene = _scene(max_distance=7.9)
    result = _validator().validate(scene, _candidate(scene.start, scene.goal))

    assert len(result.checks) == 6
    assert len(result.rejection_reasons) == 1
    with pytest.raises((AttributeError, TypeError)):
        result.checks[0] = ValidationCheck("distance", True)  # type: ignore[index]


def test_altitude_limit_from_case_b_is_checked() -> None:
    scene = _case("case_b.json")
    result = _validator().validate(
        scene,
        _candidate(scene.start, Point(5, 5, 4.1), scene.goal),
    )

    assert not _check(result, "altitude").passed
