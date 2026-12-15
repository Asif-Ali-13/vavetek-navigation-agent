"""Tests for one-batch route planning orchestration."""

from collections.abc import Sequence

import pytest

from application.route_planning_service import (
    RouteGenerationBatchResult,
    RoutePlanningService,
)
from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_validation_result import (
    RouteValidationResult,
    ValidationCheck,
)
from domain.models.scene import Scene

_CHECK_NAMES = (
    "waypoint_count",
    "start_goal",
    "bounds",
    "altitude",
    "obstacle_clearance",
    "distance",
)


def _scene() -> Scene:
    return Scene(
        id="planning-test",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=10,
        max_distance=100,
        clearance=0,
        obstacles=(),
        preference="shortest",
    )


def _candidate(candidate_id: str) -> RouteCandidate:
    scene = _scene()
    return RouteCandidate(candidate_id, (scene.start, scene.goal))


def _validation(candidate: RouteCandidate, valid: bool) -> RouteValidationResult:
    checks = tuple(
        ValidationCheck(name, valid, None if valid else "Rejected for this test.")
        for name in _CHECK_NAMES
    )
    return RouteValidationResult(candidate.candidate_id, 8.0, None, checks)


class FakeGenerator:
    def __init__(self, candidates: Sequence[RouteCandidate]) -> None:
        self.candidates = candidates
        self.calls: list[tuple[Scene, int, Sequence[RouteCandidate]]] = []

    def generate(
        self,
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> Sequence[RouteCandidate]:
        self.calls.append((scene, attempt_number, previously_generated))
        return self.candidates


class FakeValidator:
    def __init__(self, invalid_ids: frozenset[str] = frozenset()) -> None:
        self.invalid_ids = invalid_ids
        self.calls: list[tuple[Scene, RouteCandidate]] = []

    def validate(self, scene: Scene, candidate: RouteCandidate) -> RouteValidationResult:
        self.calls.append((scene, candidate))
        return _validation(candidate, candidate.candidate_id not in self.invalid_ids)


@pytest.mark.parametrize(
    ("candidates", "invalid_ids"),
    [
        ((_candidate("a"), _candidate("b")), frozenset({"b"})),
        ((), frozenset()),
    ],
)
def test_generates_once_and_validates_every_returned_candidate(
    candidates: tuple[RouteCandidate, ...], invalid_ids: frozenset[str]
) -> None:
    generator = FakeGenerator(candidates)
    validator = FakeValidator(invalid_ids)

    result = RoutePlanningService(generator, validator).generate_and_validate_batch(
        _scene(), 1, ()
    )

    assert generator.calls == [(_scene(), 1, ())]
    assert validator.calls == [(_scene(), candidate) for candidate in candidates]
    assert result.candidates == candidates
    assert tuple(item.candidate_id for item in result.validation_results) == tuple(
        item.candidate_id for item in candidates
    )
    assert tuple(item.is_valid for item in result.validation_results) == tuple(
        item.candidate_id not in invalid_ids for item in candidates
    )


def test_invalid_attempt_number_is_rejected() -> None:
    generator = FakeGenerator(())

    with pytest.raises(DomainValidationError, match="positive integer"):
        RoutePlanningService(generator, FakeValidator()).generate_and_validate_batch(
            _scene(), 0, ()
        )

    assert generator.calls == []


def test_generator_failure_propagates() -> None:
    class BrokenGenerator(FakeGenerator):
        def generate(
            self,
            scene: Scene,
            attempt_number: int,
            previously_generated: Sequence[RouteCandidate],
        ) -> Sequence[RouteCandidate]:
            self.calls.append((scene, attempt_number, previously_generated))
            raise RuntimeError("generator failure")

    with pytest.raises(RuntimeError, match="generator failure"):
        RoutePlanningService(BrokenGenerator(()), FakeValidator()).generate_and_validate_batch(
            _scene(), 1, ()
        )


def test_validator_failure_propagates() -> None:
    class BrokenValidator(FakeValidator):
        def validate(
            self, scene: Scene, candidate: RouteCandidate
        ) -> RouteValidationResult:
            self.calls.append((scene, candidate))
            raise RuntimeError("validator failure")

    with pytest.raises(RuntimeError, match="validator failure"):
        RoutePlanningService(
            FakeGenerator((_candidate("candidate"),)), BrokenValidator()
        ).generate_and_validate_batch(_scene(), 1, ())


def test_batch_result_rejects_mismatched_candidate_and_validation_ids() -> None:
    candidate = _candidate("candidate")
    other_candidate = _candidate("other")

    with pytest.raises(DomainValidationError, match="candidate ID"):
        RouteGenerationBatchResult(
            (candidate,), (_validation(other_candidate, True),), 1
        )
