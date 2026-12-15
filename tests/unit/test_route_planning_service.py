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


def _scene() -> Scene:
    return Scene(
        id="planning-test",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=10,
        max_distance=100,
        clearance=0.5,
        obstacles=(),
        preference="shortest",
    )


def _candidate(candidate_id: str) -> RouteCandidate:
    return RouteCandidate(candidate_id, (_scene().start, _scene().goal))


def _validation(candidate: RouteCandidate, *, valid: bool) -> RouteValidationResult:
    check_names = (
        "waypoint_count",
        "start_goal",
        "bounds",
        "altitude",
        "obstacle_clearance",
        "distance",
    )
    checks = tuple(
        ValidationCheck(name, valid, None if valid else "Rejected for this test.")
        for name in check_names
    )
    return RouteValidationResult(candidate.candidate_id, 8.0, None, checks)


class FakeGenerator:
    def __init__(
        self,
        candidates: Sequence[RouteCandidate] = (),
        error: Exception | None = None,
    ) -> None:
        self.candidates = candidates
        self.error = error
        self.calls: list[tuple[Scene, int, Sequence[RouteCandidate]]] = []

    def generate(
        self,
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> Sequence[RouteCandidate]:
        self.calls.append((scene, attempt_number, previously_generated))
        if self.error is not None:
            raise self.error
        return self.candidates


class FakeValidator:
    def __init__(
        self,
        results: dict[str, RouteValidationResult] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results or {}
        self.error = error
        self.calls: list[tuple[Scene, RouteCandidate]] = []

    def validate(self, scene: Scene, candidate: RouteCandidate) -> RouteValidationResult:
        self.calls.append((scene, candidate))
        if self.error is not None:
            raise self.error
        return self.results[candidate.candidate_id]


def test_generates_once_and_validates_every_candidate_in_order() -> None:
    scene = _scene()
    candidates = (_candidate("first"), _candidate("second"))
    previously_generated = (_candidate("prior"),)
    generator = FakeGenerator(candidates)
    validator = FakeValidator(
        {candidate.candidate_id: _validation(candidate, valid=True) for candidate in candidates}
    )

    result = RoutePlanningService(generator, validator).generate_and_validate_batch(
        scene, 2, previously_generated
    )

    assert generator.calls == [(scene, 2, previously_generated)]
    assert validator.calls == [(scene, candidates[0]), (scene, candidates[1])]
    assert result == RouteGenerationBatchResult(
        candidates,
        tuple(validator.results[candidate.candidate_id] for candidate in candidates),
        2,
    )


def test_invalid_candidates_are_retained_with_matching_validation_results() -> None:
    candidates = (_candidate("rejected"), _candidate("accepted"))
    results = (
        _validation(candidates[0], valid=False),
        _validation(candidates[1], valid=True),
    )
    validator = FakeValidator(
        {candidate.candidate_id: result for candidate, result in zip(candidates, results)}
    )

    batch = RoutePlanningService(FakeGenerator(candidates), validator).generate_and_validate_batch(
        _scene(), 1, ()
    )

    assert batch.candidates == candidates
    assert batch.validation_results == results
    assert not batch.validation_results[0].is_valid
    assert batch.validation_results[1].is_valid
    assert tuple(result.candidate_id for result in batch.validation_results) == tuple(
        candidate.candidate_id for candidate in batch.candidates
    )


def test_empty_batch_returns_empty_immutable_tuples() -> None:
    generator = FakeGenerator()
    validator = FakeValidator()

    result = RoutePlanningService(generator, validator).generate_and_validate_batch(
        _scene(), 1, ()
    )

    assert result.candidates == ()
    assert result.validation_results == ()
    assert generator.calls
    assert validator.calls == []


def test_generator_failure_propagates_without_validation() -> None:
    error = RuntimeError("generator failed")
    generator = FakeGenerator(error=error)
    validator = FakeValidator()

    with pytest.raises(RuntimeError, match="generator failed") as raised:
        RoutePlanningService(generator, validator).generate_and_validate_batch(
            _scene(), 1, ()
        )

    assert raised.value is error
    assert len(generator.calls) == 1
    assert validator.calls == []


def test_validator_failure_propagates() -> None:
    candidate = _candidate("candidate")
    error = RuntimeError("validator failed")
    generator = FakeGenerator((candidate,))

    with pytest.raises(RuntimeError, match="validator failed") as raised:
        RoutePlanningService(generator, FakeValidator(error=error)).generate_and_validate_batch(
            _scene(), 1, ()
        )

    assert raised.value is error


@pytest.mark.parametrize("attempt_number", [0, -1, True, 1.5])
def test_invalid_attempt_number_is_rejected_before_generation(
    attempt_number: int,
) -> None:
    generator = FakeGenerator()

    with pytest.raises(DomainValidationError, match="positive integer"):
        RoutePlanningService(generator, FakeValidator()).generate_and_validate_batch(
            _scene(), attempt_number, ()
        )

    assert generator.calls == []


def test_result_rejects_mismatched_candidate_and_validation_ids() -> None:
    candidate = _candidate("candidate")
    wrong_result = _validation(_candidate("other"), valid=True)

    with pytest.raises(DomainValidationError, match="candidate ID"):
        RouteGenerationBatchResult((candidate,), (wrong_result,), 1)
