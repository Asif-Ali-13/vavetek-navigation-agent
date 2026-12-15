"""Focused tests for deterministic route selection and ranking."""

from itertools import permutations

import pytest

from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RouteSelectionResult
from domain.models.route_validation_result import (
    RouteValidationResult,
    ValidationCheck,
)
from domain.models.scene import Scene
from infrastructure.geometry.euclidean_geometry import EuclideanGeometry
from infrastructure.selection.geometric_route_selector import (
    DISTINCTNESS_THRESHOLD_M,
    SAMPLE_INTERVAL_M,
    GeometricRouteSelector,
    _RankableCandidate,
)

_CHECK_NAMES = (
    "waypoint_count",
    "start_goal",
    "bounds",
    "altitude",
    "obstacle_clearance",
    "distance",
)


def _scene(
    preference: str = "shortest",
    obstacles: tuple[Obstacle, ...] = (),
) -> Scene:
    return Scene(
        id="selection-test",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=9,
        max_distance=30,
        clearance=0,
        obstacles=obstacles,
        preference=preference,
    )


def _candidate(candidate_id: str, *waypoints: Point) -> RouteCandidate:
    return RouteCandidate(candidate_id, waypoints)


def _corridor(scene: Scene, candidate_id: str, y: float) -> RouteCandidate:
    return _candidate(
        candidate_id,
        scene.start,
        Point(scene.start.x, y, scene.start.z),
        Point(scene.goal.x, y, scene.goal.z),
        scene.goal,
    )


def _validation(
    candidate: RouteCandidate, *, valid: bool = True
) -> RouteValidationResult:
    checks = tuple(
        ValidationCheck(
            name,
            valid or name != "distance",
            None if valid or name != "distance" else "Rejected for this test.",
        )
        for name in _CHECK_NAMES
    )
    return RouteValidationResult(
        candidate_id=candidate.candidate_id,
        length_m=0.0,
        min_clearance_m=None,
        checks=checks,
    )


def _select(
    scene: Scene, candidates: tuple[RouteCandidate, ...]
) -> RouteSelectionResult:
    return GeometricRouteSelector(EuclideanGeometry()).select(
        scene, candidates, tuple(_validation(candidate) for candidate in candidates)
    )


def _rankable(
    candidate_id: str,
    length: float,
    clearance: float | None,
    waypoints: tuple[Point, ...] | None = None,
) -> _RankableCandidate:
    route = _candidate(
        candidate_id,
        *(waypoints or (Point(1, 5, 2), Point(9, 5, 2))),
    )
    return _RankableCandidate(
        route,
        _validation(route),
        length,
        clearance,
    )


def test_invalid_candidates_are_excluded() -> None:
    scene = _scene()
    invalid = _corridor(scene, "invalid", 3)
    valid = _corridor(scene, "valid", 7)
    result = GeometricRouteSelector(EuclideanGeometry()).select(
        scene,
        (invalid, valid),
        (_validation(invalid, valid=False), _validation(valid)),
    )

    assert tuple(route.candidate.candidate_id for route in result.selected_routes) == (
        "valid",
    )
    assert result.valid_candidate_count == 1


def test_duplicate_candidates_are_not_selected_twice() -> None:
    scene = _scene()
    candidate = _corridor(scene, "repeated", 3)
    result = GeometricRouteSelector(EuclideanGeometry()).select(
        scene,
        (candidate, candidate),
        (_validation(candidate),),
    )

    assert len(result.selected_routes) == 1
    assert result.selected_routes[0].candidate.candidate_id == "repeated"


def test_empty_candidate_input_returns_explanation() -> None:
    result = GeometricRouteSelector(EuclideanGeometry()).select(_scene(), (), ())

    assert result.selected_routes == ()
    assert result.valid_candidate_count == 0
    assert result.selection_reason == "No candidates passed route validation."


def test_no_valid_candidates_returns_empty_selection() -> None:
    scene = _scene()
    candidate = _corridor(scene, "invalid", 3)
    result = GeometricRouteSelector(EuclideanGeometry()).select(
        scene, (candidate,), (_validation(candidate, valid=False),)
    )

    assert result.selected_routes == ()
    assert result.selection_reason == "No candidates passed route validation."


def test_one_valid_candidate_is_selected() -> None:
    scene = _scene()
    candidate = _corridor(scene, "one", 3)

    result = _select(scene, (candidate,))

    assert len(result.selected_routes) == 1
    assert result.selected_routes[0].rank == 1
    assert result.selection_reason is not None


def test_two_valid_distinct_candidates_are_selected() -> None:
    scene = _scene()
    candidates = (_corridor(scene, "lower", 2), _corridor(scene, "upper", 8))

    result = _select(scene, candidates)

    assert len(result.selected_routes) == 2
    assert result.selection_reason is not None


def test_more_than_three_valid_distinct_candidates_are_capped_at_three() -> None:
    scene = _scene()
    candidates = tuple(
        _corridor(scene, f"lane-{index}", y)
        for index, y in enumerate((0.5, 2.5, 7.5, 9.5))
    )

    result = _select(scene, candidates)

    assert len(result.selected_routes) == 3
    assert tuple(route.rank for route in result.selected_routes) == (1, 2, 3)
    assert result.selection_reason is None


def test_identical_geometry_with_different_waypoints_is_not_distinct() -> None:
    scene = _scene()
    straight = _candidate("straight", scene.start, scene.goal)
    split = _candidate("split", scene.start, Point(5, 5, 2), scene.goal)

    result = _select(scene, (straight, split))

    assert len(result.selected_routes) == 1
    assert result.selected_routes[0].candidate.candidate_id == "straight"


@pytest.mark.parametrize(
    ("offset", "expected_count"),
    [(1.499, 1), (1.5, 2), (1.501, 2)],
)
def test_distinctness_threshold_boundary(
    offset: float, expected_count: int
) -> None:
    scene = _scene()
    candidates = (
        _corridor(scene, "base", 5),
        _corridor(scene, "offset", 5 + offset),
    )

    assert len(_select(scene, candidates).selected_routes) == expected_count
    assert DISTINCTNESS_THRESHOLD_M == 1.5


def test_multiple_segment_routes_use_the_complete_sampled_polyline() -> None:
    scene = _scene()
    first = _candidate(
        "first",
        scene.start,
        Point(3, 5, 2),
        Point(6, 5, 2),
        scene.goal,
    )
    same_geometry = _candidate(
        "same",
        scene.start,
        Point(2, 5, 2),
        Point(8, 5, 2),
        scene.goal,
    )

    assert len(_select(scene, (first, same_geometry)).selected_routes) == 1


def test_sampling_includes_endpoints_and_segment_boundaries_with_short_steps() -> None:
    scene = _scene()
    route = _candidate(
        "multi",
        scene.start,
        Point(1.037, 5, 2),
        Point(1.037, 5.083, 2),
        scene.goal,
    )
    selector = GeometricRouteSelector(EuclideanGeometry())
    samples = selector._sample_route(route)
    geometry = EuclideanGeometry()

    assert samples[0] == scene.start
    assert samples[-1] == scene.goal
    for boundary in route.waypoints[1:-1]:
        assert boundary in samples
    assert all(
        geometry.distance(first, second) <= SAMPLE_INTERVAL_M + 1e-12
        for first, second in zip(samples, samples[1:])
    )


def test_distinctness_evaluates_both_route_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    scene = _scene()
    selector = GeometricRouteSelector(EuclideanGeometry())
    first = selector._sampled_route(_corridor(scene, "first", 3))
    second = selector._sampled_route(_corridor(scene, "second", 7))
    original = selector._has_isolated_sample
    checked_directions: list[tuple[Point, ...]] = []

    def count_direction(
        points: tuple[Point, ...], index: dict[tuple[int, int, int], tuple[Point, ...]]
    ) -> bool:
        checked_directions.append(points)
        return original(points, index)

    monkeypatch.setattr(selector, "_has_isolated_sample", count_direction)

    assert selector._routes_are_distinct(first, second)
    assert checked_directions == [first.points, second.points]


def test_sampling_interval_constant_is_exactly_20_millimetres() -> None:
    assert SAMPLE_INTERVAL_M == 0.02


def test_shortest_preference_orders_by_unrounded_route_length() -> None:
    scene = _scene("shortest")
    candidates = (_corridor(scene, "long", 1), _corridor(scene, "short", 4))

    result = _select(scene, candidates)

    assert result.selected_routes[0].candidate.candidate_id == "short"


def test_clearance_preference_orders_by_minimum_obstacle_clearance() -> None:
    obstacle = Obstacle("central", Point(4, 4, 0), Point(6, 6, 5))
    scene = _scene("clearance", (obstacle,))
    candidates = (_corridor(scene, "near", 3), _corridor(scene, "far", 2))

    result = _select(scene, candidates)

    assert result.selected_routes[0].candidate.candidate_id == "far"


def test_shortest_tie_uses_greater_absolute_clearance() -> None:
    routes = (
        _rankable("slightly-longer", 10.0009, 2.1),
        _rankable("slightly-shorter", 10.0, 2.0),
    )

    ranked = GeometricRouteSelector._rank_candidates(routes, "shortest")

    assert ranked[0].candidate.candidate_id == "slightly-longer"


def test_exactly_one_millimetre_primary_difference_is_a_tie() -> None:
    routes = (
        _rankable("at-boundary-longer", 10.001, 3.0),
        _rankable("shorter", 10.0, 2.0),
    )

    ranked = GeometricRouteSelector._rank_candidates(routes, "shortest")

    assert tuple(route.candidate.candidate_id for route in ranked) == (
        "at-boundary-longer",
        "shorter",
    )


def test_primary_values_just_beyond_tolerance_keep_primary_order() -> None:
    routes = (
        _rankable("short", 10.0, 1.0),
        _rankable("longer-more-clearance", 10.0010001, 100.0),
    )

    ranked = GeometricRouteSelector._rank_candidates(routes, "shortest")

    assert ranked[0].candidate.candidate_id == "short"


def test_overlapping_near_ties_use_non_overlapping_anchor_groups() -> None:
    routes = (
        _rankable("anchor", 1.0, 1.0),
        _rankable("near-anchor", 1.0009, 2.0),
        _rankable("next-group", 1.0018, 100.0),
    )

    ranked = GeometricRouteSelector._rank_candidates(routes, "shortest")

    assert tuple(route.candidate.candidate_id for route in ranked) == (
        "near-anchor",
        "anchor",
        "next-group",
    )


def test_clearance_primary_tie_uses_shorter_length() -> None:
    routes = (
        _rankable("longer", 10.0009, 5.0),
        _rankable("shorter", 10.0, 5.0009),
    )

    ranked = GeometricRouteSelector._rank_candidates(routes, "clearance")

    assert ranked[0].candidate.candidate_id == "shorter"


def test_fewer_waypoints_break_equal_metric_ties() -> None:
    short_route = (Point(1, 5, 2), Point(9, 5, 2))
    long_route = (Point(1, 5, 2), Point(5, 5, 2), Point(9, 5, 2))
    routes = (
        _rankable("more-points", 10.0, 2.0, long_route),
        _rankable("fewer-points", 10.0, 2.0, short_route),
    )

    ranked = GeometricRouteSelector._rank_candidates(routes, "shortest")

    assert ranked[0].candidate.candidate_id == "fewer-points"


def test_lexicographic_waypoint_order_is_final_tie_breaker() -> None:
    scene_start = Point(1, 5, 2)
    scene_goal = Point(9, 5, 2)
    lex_first = (scene_start, Point(3, 4, 2), scene_goal)
    lex_second = (scene_start, Point(3, 6, 2), scene_goal)
    routes = (
        _rankable("a-id", 10.0, 2.0, lex_second),
        _rankable("z-id", 10.0, 2.0, lex_first),
    )

    ranked = GeometricRouteSelector._rank_candidates(routes, "shortest")

    assert ranked[0].candidate.candidate_id == "z-id"


def test_no_obstacle_clearance_ranks_by_length_without_inventing_clearance() -> None:
    scene = _scene("clearance")
    short = _candidate("short", scene.start, scene.goal)
    long = _candidate(
        "long",
        scene.start,
        Point(scene.start.x, 8, scene.start.z),
        Point(scene.goal.x, 8, scene.goal.z),
        scene.goal,
    )

    result = GeometricRouteSelector(EuclideanGeometry()).select(
        scene,
        (long, short),
        (_validation(long), _validation(short)),
    )

    assert result.selected_routes[0].candidate.candidate_id == "short"
    assert all(
        route.validation.min_clearance_m is None
        for route in result.selected_routes
    )


def test_candidate_id_is_final_fallback_when_all_ranking_criteria_match() -> None:
    route_points = (Point(1, 5, 2), Point(9, 5, 2))
    routes = (
        _rankable("z-id", 10.0, 2.0, route_points),
        _rankable("a-id", 10.0, 2.0, route_points),
    )

    expected_ids = ("a-id", "z-id")
    for permutation in permutations(routes):
        ranked = GeometricRouteSelector._rank_candidates(
            permutation, "shortest"
        )
        assert tuple(
            route.candidate.candidate_id for route in ranked
        ) == expected_ids


def test_repeated_selection_is_deterministic_for_permuted_inputs() -> None:
    scene = _scene()
    candidates = tuple(
        _corridor(scene, f"lane-{index}", y)
        for index, y in enumerate((0.5, 2.5, 7.5, 9.5))
    )
    selector = GeometricRouteSelector(EuclideanGeometry())
    expected = selector.select(
        scene, candidates, tuple(_validation(candidate) for candidate in candidates)
    )
    expected_ids = tuple(
        route.candidate.candidate_id for route in expected.selected_routes
    )

    for permutation in permutations(candidates):
        actual = selector.select(
            scene,
            permutation,
            tuple(_validation(candidate) for candidate in permutation),
        )
        assert tuple(
            route.candidate.candidate_id for route in actual.selected_routes
        ) == expected_ids
