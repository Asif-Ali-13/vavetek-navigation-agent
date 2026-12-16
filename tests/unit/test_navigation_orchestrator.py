"""Tests for bounded application-level route-planning orchestration."""

from collections.abc import Sequence

import pytest

from application.interfaces.route_selector import RouteSelector
from application.navigation_orchestrator import (
    NavigationOrchestrator,
    NavigationResult,
)
from application.route_planning_service import (
    RouteGenerationBatchResult,
    RoutePlanningService,
)
from domain.models.bounds import Bounds
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import (
    RankedRoute,
    RouteSelectionResult,
)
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
        id="orchestrator-test",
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
    return RouteCandidate(candidate_id, (_scene().start, _scene().goal))


def _corridor_candidate(candidate_id: str, y: float) -> RouteCandidate:
    scene = _scene()
    return RouteCandidate(
        candidate_id,
        (
            scene.start,
            Point(scene.start.x, y, scene.start.z),
            Point(scene.goal.x, y, scene.goal.z),
            scene.goal,
        ),
    )


def _validation(
    candidate: RouteCandidate, *, valid: bool = True
) -> RouteValidationResult:
    checks = tuple(
        ValidationCheck(
            name,
            valid,
            None if valid else "Rejected for this test.",
        )
        for name in _CHECK_NAMES
    )
    return RouteValidationResult(candidate.candidate_id, 8.0, None, checks)


def _selection(
    candidates: Sequence[RouteCandidate],
    validation_results: Sequence[RouteValidationResult],
    selected_ids: tuple[str, ...],
) -> RouteSelectionResult:
    validations_by_id = {
        result.candidate_id: result for result in validation_results
    }
    candidates_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    selected = tuple(
        RankedRoute(
            rank,
            candidates_by_id[candidate_id],
            validations_by_id[candidate_id],
        )
        for rank, candidate_id in enumerate(selected_ids, start=1)
    )
    valid_count = sum(result.is_valid for result in validation_results)
    reason = "Fewer than three valid distinct routes were available."
    return RouteSelectionResult(
        selected,
        valid_count,
        None if len(selected) == 3 else reason,
    )


class FakePlanningService(RoutePlanningService):
    def __init__(
        self,
        batches: Sequence[
            Sequence[RouteCandidate] | RouteGenerationBatchResult
        ],
        *,
        error: Exception | None = None,
    ) -> None:
        self.batches = tuple(
            batch
            if isinstance(batch, RouteGenerationBatchResult)
            else tuple(batch)
            for batch in batches
        )
        self.error = error
        self.calls: list[tuple[Scene, int, tuple[RouteCandidate, ...]]] = []

    def generate_and_validate_batch(
        self,
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> RouteGenerationBatchResult:
        self.calls.append((scene, attempt_number, tuple(previously_generated)))
        if self.error is not None:
            raise self.error
        batch = (
            self.batches[attempt_number - 1]
            if attempt_number <= len(self.batches)
            else ()
        )
        if isinstance(batch, RouteGenerationBatchResult):
            return batch
        candidates = batch
        results = tuple(_validation(candidate) for candidate in candidates)
        return RouteGenerationBatchResult(candidates, results, attempt_number)


class FakeSelector(RouteSelector):
    def __init__(
        self,
        selected_ids: tuple[str, ...] = (),
        *,
        error: Exception | None = None,
    ) -> None:
        self.selected_ids = selected_ids
        self.error = error
        self.calls: list[
            tuple[
                Scene,
                tuple[RouteCandidate, ...],
                tuple[RouteValidationResult, ...],
            ]
        ] = []

    def select(
        self,
        scene: Scene,
        candidates: Sequence[RouteCandidate],
        validation_results: Sequence[RouteValidationResult],
    ) -> RouteSelectionResult:
        immutable_candidates = tuple(candidates)
        immutable_results = tuple(validation_results)
        self.calls.append((scene, immutable_candidates, immutable_results))
        if self.error is not None:
            raise self.error
        return _selection(immutable_candidates, immutable_results, self.selected_ids)


def test_three_valid_distinct_routes_are_returned_by_selector() -> None:
    scene = _scene()
    candidates = tuple(
        _corridor_candidate(f"route-{index}", y)
        for index, y in enumerate((0.5, 5, 9.5))
    )
    planning_service = FakePlanningService((candidates, ()))
    selector = FakeSelector(tuple(candidate.candidate_id for candidate in candidates))

    result = NavigationOrchestrator(planning_service, selector).plan_routes(scene)

    assert tuple(
        route.candidate.candidate_id
        for route in result.selection_result.selected_routes
    ) == tuple(candidate.candidate_id for candidate in candidates)
    assert result.attempt_count == 12
    assert result.first_empty_batch_attempt == 2
    assert len(planning_service.calls) == 12


def test_multiple_batches_accumulate_candidates_and_matching_results() -> None:
    scene = _scene()
    first_batch = (_candidate("first"), _candidate("second"))
    second_batch = (_candidate("third"),)
    planning_service = FakePlanningService((first_batch, second_batch, ()))
    selector = FakeSelector(("first", "second", "third"))

    result = NavigationOrchestrator(planning_service, selector).plan_routes(scene)

    assert result.candidates == (*first_batch, *second_batch)
    assert tuple(item.candidate_id for item in result.validation_results) == (
        "first",
        "second",
        "third",
    )
    assert [call[1] for call in planning_service.calls] == list(range(1, 13))
    assert [call[2] for call in planning_service.calls[:3]] == [
        (),
        first_batch,
        (*first_batch, *second_batch),
    ]
    assert selector.calls == [
        (scene, result.candidates, result.validation_results)
    ]
    assert result.attempt_count == 12
    assert result.first_empty_batch_attempt == 3


def test_invalid_candidates_are_retained_and_sent_with_evidence_to_selector() -> None:
    scene = _scene()
    invalid = _candidate("invalid")
    valid = _candidate("valid")
    first_batch = RouteGenerationBatchResult(
        (invalid, valid),
        (_validation(invalid, valid=False), _validation(valid)),
        1,
    )
    planning_service = FakePlanningService(
        (first_batch, RouteGenerationBatchResult((), (), 2))
    )
    selector = FakeSelector(("valid",))

    result = NavigationOrchestrator(planning_service, selector).plan_routes(scene)

    assert result.candidates == (invalid, valid)
    assert tuple(item.is_valid for item in result.validation_results) == (False, True)
    assert tuple(
        route.candidate.candidate_id
        for route in result.selection_result.selected_routes
    ) == ("valid",)
    assert selector.calls[0][1:] == (result.candidates, result.validation_results)


def test_attempt_limit_is_twelve_and_counts_batches_not_candidates() -> None:
    scene = _scene()
    batches = tuple(
        tuple(_candidate(f"route-{attempt}-{item}") for item in range(4))
        for attempt in range(1, 13)
    )
    planning_service = FakePlanningService(batches)
    selector = FakeSelector(("route-1-0",))

    result = NavigationOrchestrator(planning_service, selector).plan_routes(scene)

    assert result.attempt_count == 12
    assert len(planning_service.calls) == 12
    assert tuple(call[1] for call in planning_service.calls) == tuple(range(1, 13))
    assert len(result.candidates) == 48
    assert selector.calls[0][1] == result.candidates


def test_empty_batch_is_not_infeasibility_and_attempts_continue() -> None:
    planning_service = FakePlanningService(((),))
    selector = FakeSelector()

    result = NavigationOrchestrator(planning_service, selector).plan_routes(_scene())

    assert result.attempt_count == 12
    assert result.first_empty_batch_attempt == 1
    assert result.candidates == ()
    assert result.validation_results == ()
    assert result.selection_result.selected_routes == ()
    assert result.selection_result.selection_reason is not None
    assert len(planning_service.calls) == 12
    assert len(selector.calls) == 1


def test_planning_service_failure_propagates_and_skips_selection() -> None:
    error = RuntimeError("planning failed")
    selector = FakeSelector()

    with pytest.raises(RuntimeError, match="planning failed") as raised:
        NavigationOrchestrator(
            FakePlanningService(((),), error=error), selector
        ).plan_routes(_scene())

    assert raised.value is error
    assert selector.calls == []


def test_selector_failure_propagates() -> None:
    error = RuntimeError("selection failed")
    planning_service = FakePlanningService(((),))

    with pytest.raises(RuntimeError, match="selection failed") as raised:
        NavigationOrchestrator(
            planning_service, FakeSelector(error=error)
        ).plan_routes(_scene())

    assert raised.value is error


def test_repeated_runs_produce_identical_results() -> None:
    scene = _scene()
    batches = ((_candidate("first"), _candidate("second")), ())

    def run() -> NavigationResult:
        selector = FakeSelector(("first",))
        return NavigationOrchestrator(
            FakePlanningService(batches), selector
        ).plan_routes(scene)

    assert run() == run()
