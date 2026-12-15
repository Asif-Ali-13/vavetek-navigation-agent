"""Focused tests for deterministic geometric route-candidate generation."""

from dataclasses import FrozenInstanceError
import math
from pathlib import Path

import pytest

from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.scene import Scene
from infrastructure.parsers.scene_parser import SceneParser
from infrastructure.route_generation.geometric_route_generator import (
    GeometricRouteGenerator,
)

DATASET_DIR = Path(__file__).parents[2] / "datasets"


def _scene(obstacles: tuple = (), max_altitude: float = 10) -> Scene:
    return Scene(
        id="test-scene",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=max_altitude,
        max_distance=100,
        clearance=0.5,
        obstacles=obstacles,
        preference="shortest",
    )


def _dataset(filename: str) -> Scene:
    return SceneParser().parse_file(DATASET_DIR / filename)


def _several_attempts(
    generator: GeometricRouteGenerator, scene: Scene, attempts: int = 4
) -> tuple[RouteCandidate, ...]:
    candidates: list[RouteCandidate] = []
    for attempt in range(1, attempts + 1):
        candidates.extend(generator.generate(scene, attempt, candidates))
    return tuple(candidates)


def test_candidate_model_copies_waypoints_into_immutable_tuple() -> None:
    waypoints = [Point(1, 2, 3), Point(4, 5, 6)]
    candidate = RouteCandidate("stable-id", waypoints)
    waypoints.clear()

    assert len(candidate.waypoints) == 2
    assert isinstance(candidate.waypoints, tuple)
    with pytest.raises(FrozenInstanceError):
        setattr(candidate, "candidate_id", "changed")


@pytest.mark.parametrize(
    "waypoints",
    [(), (Point(1, 2, 3),), (Point(1, 2, 3), object())],
)
def test_candidate_model_rejects_invalid_waypoint_structure(waypoints: tuple) -> None:
    with pytest.raises(DomainValidationError):
        RouteCandidate("candidate", waypoints)


def test_empty_scene_generates_direct_route_first() -> None:
    scene = _scene()
    candidates = GeometricRouteGenerator().generate(scene, 1, ())

    assert candidates
    assert candidates[0].waypoints == (scene.start, scene.goal)


def test_axis_aligned_detours_are_generated() -> None:
    candidates = GeometricRouteGenerator().generate(_dataset("case_a.json"), 1, ())

    assert any(
        len(candidate.waypoints) == 4
        and candidate.waypoints[1].y != candidate.waypoints[0].y
        for candidate in candidates
    )


def test_altitude_detours_obey_altitude_and_bounds() -> None:
    scene = _dataset("case_a.json")
    candidates = _several_attempts(GeometricRouteGenerator(), scene)

    assert any(
        point.z > scene.start.z
        and point.z <= scene.max_altitude
        for candidate in candidates
        for point in candidate.waypoints[1:-1]
    )
    assert all(
        scene.bounds.contains(point) and point.z <= scene.max_altitude
        for candidate in candidates
        for point in candidate.waypoints
    )


@pytest.mark.parametrize("filename", ["case_a.json", "case_b.json", "case_c.json"])
def test_generated_routes_have_ordered_endpoints_and_valid_waypoint_coordinates(
    filename: str,
) -> None:
    scene = _dataset(filename)
    candidates = _several_attempts(GeometricRouteGenerator(), scene)

    assert candidates
    for candidate in candidates:
        assert candidate.waypoints[0] == scene.start
        assert candidate.waypoints[-1] == scene.goal
        assert len(candidate.waypoints) <= 30
        for point in candidate.waypoints:
            assert scene.bounds.contains(point)
            assert point.z <= scene.max_altitude
            assert all(math.isfinite(value) for value in (point.x, point.y, point.z))


def test_identical_inputs_produce_deterministic_candidates_and_ids() -> None:
    scene = _dataset("case_a.json")
    generator = GeometricRouteGenerator()

    first = generator.generate(scene, 1, ())
    second = generator.generate(scene, 1, ())

    assert first == second
    assert [candidate.candidate_id for candidate in first] == [
        candidate.candidate_id for candidate in second
    ]
    assert len({candidate.candidate_id for candidate in first}) == len(first)


def test_later_attempt_returns_a_distinct_batch_when_available() -> None:
    scene = _dataset("case_a.json")
    generator = GeometricRouteGenerator()
    first = generator.generate(scene, 1, ())
    later = generator.generate(scene, 2, first)

    assert later
    assert {candidate.waypoints for candidate in first}.isdisjoint(
        candidate.waypoints for candidate in later
    )


def test_prior_candidates_do_not_make_attempt_pagination_skip_unseen_routes() -> None:
    scene = _dataset("case_a.json")
    generator = GeometricRouteGenerator()
    first_batch = generator.generate(scene, 1, ())
    previously_generated = (first_batch[0],)

    next_batch = generator.generate(scene, 2, previously_generated)

    assert first_batch[1] in next_batch


def test_candidate_order_is_deterministic_for_identical_generation_context() -> None:
    scene = _dataset("case_a.json")
    generator = GeometricRouteGenerator()
    previous = generator.generate(scene, 1, ())

    first = generator.generate(scene, 2, previous)
    second = generator.generate(scene, 2, previous)

    assert first == second


def test_previously_generated_routes_are_not_repeated() -> None:
    scene = _dataset("case_a.json")
    generator = GeometricRouteGenerator()
    previous = generator.generate(scene, 1, ())

    next_candidates = generator.generate(scene, 1, previous[:1])

    assert next_candidates
    assert not {candidate.waypoints for candidate in previous[:1]}.intersection(
        candidate.waypoints for candidate in next_candidates
    )


def test_case_a_produces_a_useful_batch_of_distinct_candidates() -> None:
    candidates = GeometricRouteGenerator().generate(_dataset("case_a.json"), 1, ())

    assert len(candidates) > 1
    assert len({candidate.waypoints for candidate in candidates}) == len(candidates)


def test_case_b_explores_corridors_within_its_altitude_restriction() -> None:
    scene = _dataset("case_b.json")
    candidates = _several_attempts(GeometricRouteGenerator(), scene)

    assert any(
        point.y > 7.0
        for candidate in candidates
        for point in candidate.waypoints[1:-1]
    )
    assert all(
        point.z <= scene.max_altitude
        for candidate in candidates
        for point in candidate.waypoints
    )


def test_case_c_blocked_direct_path_does_not_prevent_candidate_generation() -> None:
    scene = _dataset("case_c.json")
    candidates = GeometricRouteGenerator().generate(scene, 1, ())

    assert candidates
    assert candidates[0].waypoints == (scene.start, scene.goal)


def test_multiple_obstacles_produce_multi_corridor_candidates() -> None:
    obstacles = (
        Obstacle("left", Point(3, 0, 0), Point(4, 6, 4)),
        Obstacle("right", Point(6, 4, 0), Point(7, 10, 4)),
    )
    scene = _scene(obstacles)
    candidates = _several_attempts(GeometricRouteGenerator(), scene, attempts=8)

    assert any(len(candidate.waypoints) >= 5 for candidate in candidates)


def test_candidate_generation_limit_bounds_total_candidate_growth() -> None:
    obstacles = tuple(
        Obstacle(
            f"box-{index}",
            Point(index * 0.1, index * 0.1, 1),
            Point(index * 0.1 + 0.05, index * 0.1 + 0.05, 2),
        )
        for index in range(40)
    )
    scene = _scene(obstacles)
    generator = GeometricRouteGenerator()
    generated: list[RouteCandidate] = []

    for attempt in range(1, 20):
        batch = generator.generate(scene, attempt, generated)
        if not batch:
            break
        generated.extend(batch)

    assert 0 < len(generated) <= 128


def test_candidate_exhaustion_returns_empty_tuple() -> None:
    scene = _dataset("case_a.json")
    generator = GeometricRouteGenerator()
    generated: list[RouteCandidate] = []

    for attempt in range(1, 20):
        batch = generator.generate(scene, attempt, generated)
        if not batch:
            break
        generated.extend(batch)

    assert generated
    assert generator.generate(scene, 20, generated) == ()


def test_invalid_attempt_number_is_rejected() -> None:
    with pytest.raises(DomainValidationError, match="positive integer"):
        GeometricRouteGenerator().generate(_scene(), 0, ())
