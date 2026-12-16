"""Tests for assignment result construction, serialization, and schema validation."""

from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path
from typing import cast

import pytest

from application.navigation_orchestrator import NavigationResult
from application.result_builder import ResultBuilder, ResultContractError
from application.result_models import (
    MAX_ATTEMPTS,
    RequestContext,
    ResultError,
    ResultErrorCode,
    ResultStatus,
    Shortfall,
    ShortfallCode,
    ShortfallKind,
)
from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RouteSelectionResult
from domain.models.scene import Scene
from infrastructure.geometry.euclidean_geometry import EuclideanGeometry
from infrastructure.selection.geometric_route_selector import GeometricRouteSelector
from infrastructure.serialization.result_schema_validator import (
    ResultSchemaValidationError,
    ResultSchemaValidator,
)
from infrastructure.serialization.result_serializer import (
    ResultSerializationError,
    ResultSerializer,
)
from infrastructure.validation.geometric_route_validator import (
    GeometricRouteValidator,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ASSIGNMENT_SCHEMA = (
    _PROJECT_ROOT / "schema" / "result.schema.json"
)


def _scene(
    *,
    obstacles: tuple[Obstacle, ...] | None = None,
    preference: str = "shortest",
    max_altitude: float = 9,
) -> Scene:
    scene_obstacles = (
        (Obstacle("O1", Point(4, 4, 0), Point(6, 6, 5)),)
        if obstacles is None
        else obstacles
    )
    return Scene(
        id="scene-A",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=max_altitude,
        max_distance=30,
        clearance=0.5,
        obstacles=scene_obstacles,
        preference=preference,
    )


def _candidates(scene: Scene) -> tuple[RouteCandidate, ...]:
    return (
        RouteCandidate(
            "north",
            (
                scene.start,
                Point(1, 8, 2),
                Point(9, 8, 2),
                scene.goal,
            ),
        ),
        RouteCandidate(
            "south",
            (
                scene.start,
                Point(1, 2, 2),
                Point(9, 2, 2),
                scene.goal,
            ),
        ),
        RouteCandidate(
            "over",
            (
                scene.start,
                Point(1, 5, 8),
                Point(9, 5, 8),
                scene.goal,
            ),
        ),
    )


def _navigation(
    scene: Scene,
    candidates: tuple[RouteCandidate, ...] = (),
    *,
    attempts: int = MAX_ATTEMPTS,
    first_empty_batch_attempt: int | None = None,
) -> NavigationResult:
    geometry = EuclideanGeometry()
    validations = tuple(
        GeometricRouteValidator(geometry).validate(scene, candidate)
        for candidate in candidates
    )
    selection = GeometricRouteSelector(geometry).select(
        scene, candidates, validations
    )
    return NavigationResult(
        candidates,
        validations,
        selection,
        attempts,
        first_empty_batch_attempt,
    )


def _unchecked_shortfall(
    kind: ShortfallKind,
    code: ShortfallCode,
    proof_evidence: tuple[str, ...] = (),
) -> Shortfall:
    shortfall = object.__new__(Shortfall)
    object.__setattr__(shortfall, "kind", kind)
    object.__setattr__(shortfall, "code", code)
    object.__setattr__(shortfall, "reason", "Unvalidated test shortfall.")
    object.__setattr__(shortfall, "proof_evidence", proof_evidence)
    return shortfall


@pytest.fixture
def serializer() -> ResultSerializer:
    return ResultSerializer(ResultSchemaValidator(_ASSIGNMENT_SCHEMA))


def test_three_route_success_preserves_selection_order_and_recommendation(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    candidates = _candidates(scene)
    navigation = _navigation(
        scene, candidates, attempts=2, first_empty_batch_attempt=2
    )

    result = ResultBuilder().build(
        RequestContext("Find three routes.", scene.id, scene.preference),
        scene,
        navigation,
    )
    document = serializer.to_dict(result)

    assert result.status is ResultStatus.OK
    assert [route["id"] for route in document["routes"]] == [
        route.candidate.candidate_id
        for route in navigation.selection_result.selected_routes
    ]
    assert [route["rank"] for route in document["routes"]] == [1, 2, 3]
    assert document["recommended_route_id"] == document["routes"][0]["id"]
    assert document["attempts"] == 2
    assert document["max_attempts"] == 12


def test_one_route_produces_partial_budget_shortfall(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    navigation = _navigation(scene, _candidates(scene)[:1])

    result = ResultBuilder().build(
        RequestContext("Find three routes.", scene.id, scene.preference),
        scene,
        navigation,
    )
    document = serializer.to_dict(result)

    assert result.status is ResultStatus.PARTIAL
    assert len(document["routes"]) == 1
    assert document["recommended_route_id"] == document["routes"][0]["id"]
    assert document["shortfall"]["kind"] == "budget_exhausted"


def test_two_routes_produce_partial_budget_shortfall(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    navigation = _navigation(scene, _candidates(scene)[:2])

    result = ResultBuilder().build(
        RequestContext("Find three routes.", scene.id, scene.preference),
        scene,
        navigation,
    )

    assert result.status is ResultStatus.PARTIAL
    assert len(serializer.to_dict(result)["routes"]) == 2


def test_proven_infeasibility_requires_explicit_evidence(
    serializer: ResultSerializer,
) -> None:
    scene = _scene(max_altitude=1)
    navigation = _navigation(scene, (), attempts=1)
    proof = Shortfall(
        ShortfallKind.PROVEN,
        ShortfallCode.START_OR_GOAL_INVALID,
        "Both endpoints exceed the altitude constraint.",
        ("start.z=2 > max_altitude=1", "goal.z=2 > max_altitude=1"),
    )

    result = ResultBuilder().build(
        RequestContext("Find a route.", scene.id, scene.preference),
        scene,
        navigation,
        shortfall=proof,
    )

    assert result.status is ResultStatus.INFEASIBLE
    assert result.attempts == 1
    assert serializer.to_dict(result)["shortfall"]["kind"] == "proven"


def test_proven_shortfall_rejects_search_budget_code() -> None:
    with pytest.raises(ValueError, match="cannot use the search-budget code"):
        Shortfall(
            ShortfallKind.PROVEN,
            ShortfallCode.SEARCH_BUDGET_EXHAUSTED,
            "The search budget is not proof of infeasibility.",
            ("No independent infeasibility proof.",),
        )


def test_shortfall_models_accept_consistent_proof_and_budget_evidence() -> None:
    proven = Shortfall(
        ShortfallKind.PROVEN,
        ShortfallCode.START_OR_GOAL_INVALID,
        "Both endpoints violate the altitude constraint.",
        ("start.z=2 > max_altitude=1",),
    )
    budget = Shortfall(
        ShortfallKind.BUDGET_EXHAUSTED,
        ShortfallCode.SEARCH_BUDGET_EXHAUSTED,
        "The twelve-attempt limit was reached without proof.",
    )

    assert proven.proof_evidence
    assert not budget.proof_evidence


def test_final_result_rejects_status_and_shortfall_mismatches() -> None:
    scene = _scene()
    context = RequestContext("Find a route.", scene.id, scene.preference)
    builder = ResultBuilder()
    proven = Shortfall(
        ShortfallKind.PROVEN,
        ShortfallCode.START_OR_GOAL_INVALID,
        "Both endpoints violate the altitude constraint.",
        ("start.z=2 > max_altitude=1",),
    )
    budget = Shortfall(
        ShortfallKind.BUDGET_EXHAUSTED,
        ShortfallCode.SEARCH_BUDGET_EXHAUSTED,
        "The twelve-attempt limit was reached without proof.",
    )

    infeasible = builder.build(
        context,
        scene,
        _navigation(scene, (), attempts=1),
        shortfall=proven,
    )
    with pytest.raises(ValueError, match="infeasible requires a proven shortfall"):
        replace(infeasible, shortfall=budget)
    # Bypass Shortfall's own invariant to exercise the final-result guard too.
    contradictory_proof = _unchecked_shortfall(
        ShortfallKind.PROVEN,
        ShortfallCode.SEARCH_BUDGET_EXHAUSTED,
        ("No independent proof exists.",),
    )
    with pytest.raises(ValueError, match="proven shortfall with a proof code"):
        replace(infeasible, shortfall=contradictory_proof)

    not_found = builder.build(
        context,
        scene,
        _navigation(scene, (), attempts=MAX_ATTEMPTS),
    )
    with pytest.raises(ValueError, match="not_found requires twelve attempts"):
        replace(not_found, shortfall=proven)

    fewer_routes = Shortfall(
        ShortfallKind.PROVEN,
        ShortfallCode.FEWER_DISTINCT_ROUTES_EXIST,
        "Only one distinct route can be produced.",
        ("Independent route-space analysis found one route.",),
    )
    partial = builder.build(
        context,
        scene,
        _navigation(scene, _candidates(scene)[:1], attempts=1),
        shortfall=fewer_routes,
    )
    with pytest.raises(ValueError, match="proven partial result requires"):
        replace(partial, shortfall=proven)

    budget_partial = builder.build(
        context,
        scene,
        _navigation(scene, _candidates(scene)[:1], attempts=MAX_ATTEMPTS),
    )
    inconsistent_budget = _unchecked_shortfall(
        ShortfallKind.BUDGET_EXHAUSTED,
        ShortfallCode.OTHER,
    )
    with pytest.raises(ValueError, match="budget-exhausted partial result requires"):
        replace(budget_partial, shortfall=inconsistent_budget)


def test_not_found_requires_twelve_actual_empty_batch_attempts(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()

    class EmptyGenerator:
        def __init__(self) -> None:
            self.calls = 0
            self.attempt_numbers: list[int] = []
            self.call_contexts: list[
                tuple[Scene, int, tuple[RouteCandidate, ...]]
            ] = []

        def generate(
            self,
            scene: Scene,
            attempt_number: int,
            previously_generated: Sequence[RouteCandidate],
        ) -> tuple[RouteCandidate, ...]:
            self.calls += 1
            self.attempt_numbers.append(attempt_number)
            self.call_contexts.append(
                (scene, attempt_number, tuple(previously_generated))
            )
            return ()

    class UnusedValidator:
        def validate(self, scene, candidate):
            assert isinstance(scene, Scene)
            assert isinstance(candidate, RouteCandidate)
            raise AssertionError("An empty batch has no candidates to validate.")

    generator = EmptyGenerator()
    from application.navigation_orchestrator import NavigationOrchestrator
    from application.route_planning_service import RoutePlanningService

    planning = RoutePlanningService(generator, UnusedValidator())
    navigation = NavigationOrchestrator(
        planning, GeometricRouteSelector(EuclideanGeometry())
    ).plan_routes(scene)

    result = ResultBuilder().build(
        RequestContext("Find a route.", scene.id, scene.preference),
        scene,
        navigation,
    )

    assert generator.calls == 12
    assert generator.attempt_numbers == list(range(1, 13))
    assert all(
        call_scene == scene and not prior
        for call_scene, _, prior in generator.call_contexts
    )
    assert navigation.attempt_count == 12
    assert navigation.first_empty_batch_attempt == 1
    assert result.status is ResultStatus.NOT_FOUND
    assert result.shortfall is not None
    assert "first empty batch occurred at attempt 1" in result.shortfall.reason
    serializer.to_dict(result)


def test_error_result_preserves_valid_raw_scene_id(
    serializer: ResultSerializer,
) -> None:
    result = ResultBuilder().build(
        RequestContext("Malformed scene request.", "raw-scene-id"),
        None,
        None,
        error=ResultError(
            ResultErrorCode.MALFORMED_INPUT,
            "The scene input is malformed.",
        ),
    )

    document = serializer.to_dict(result)

    assert result.status is ResultStatus.ERROR
    assert document["scene_id"] == "raw-scene-id"
    assert document["constraints_applied"] is None
    assert document["routes"] == []
    assert document["recommended_route_id"] is None
    assert document["error"]["code"] == "MALFORMED_INPUT"


def test_missing_scene_id_is_reported_instead_of_invented() -> None:
    with pytest.raises(ResultContractError, match="non-empty scene_id"):
        ResultBuilder().build(
            RequestContext("Malformed input.", None),
            None,
            None,
            error=ResultError(
                ResultErrorCode.MALFORMED_INPUT,
                "The scene input is malformed.",
            ),
        )


def test_early_empty_batch_does_not_create_infeasibility_claim(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    navigation = _navigation(
        scene, (), attempts=MAX_ATTEMPTS, first_empty_batch_attempt=1
    )

    result = ResultBuilder().build(
        RequestContext("Find a route.", scene.id, scene.preference),
        scene,
        navigation,
    )
    document = serializer.to_dict(result)

    assert result.status is ResultStatus.NOT_FOUND
    assert result.shortfall is not None
    assert result.shortfall.kind is ShortfallKind.BUDGET_EXHAUSTED
    assert document["attempts"] == 12
    assert "no proof" in result.shortfall.reason


def test_supported_rejected_route_is_serialized_with_complete_checks(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    accepted = _candidates(scene)[1]
    rejected = RouteCandidate("blocked", (scene.start, scene.goal))
    navigation = _navigation(scene, (accepted, rejected))

    result = ResultBuilder().build(
        RequestContext("Find a route.", scene.id, scene.preference),
        scene,
        navigation,
    )
    document = serializer.to_dict(result)

    assert len(document["rejected_routes"]) == 1
    assert document["rejected_routes"][0]["id"] == "blocked"
    assert document["rejected_routes"][0]["failed_checks"] == [
        "obstacle_clearance"
    ]


def test_rejected_route_with_unsupported_failure_is_omitted(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    accepted = _candidates(scene)[1]
    wrong_start = RouteCandidate(
        "wrong-start",
        (
            Point(2, 5, 2),
            Point(1, 2, 2),
            Point(9, 2, 2),
            scene.goal,
        ),
    )
    navigation = _navigation(scene, (accepted, wrong_start))
    assert [
        check.name
        for check in navigation.validation_results[1].checks
        if not check.passed
    ] == ["start_goal"]

    result = ResultBuilder().build(
        RequestContext("Find a route.", scene.id, scene.preference),
        scene,
        navigation,
    )

    assert result.rejected_routes == ()
    assert serializer.to_dict(result)["rejected_routes"] == []


def test_no_obstacle_clearance_stays_none_and_serializer_reports_limit() -> None:
    scene = _scene(obstacles=())
    navigation = _navigation(
        scene, (RouteCandidate("direct", (scene.start, scene.goal)),)
    )
    result = ResultBuilder().build(
        RequestContext("Find a route.", scene.id, scene.preference),
        scene,
        navigation,
    )

    assert result.routes[0].min_clearance_m is None
    with pytest.raises(
        ResultSerializationError, match="requires numeric min_clearance_m"
    ):
        ResultSerializer(ResultSchemaValidator(_ASSIGNMENT_SCHEMA)).to_dict(result)


def test_schema_validation_accepts_result_and_rejects_missing_or_invalid_fields(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    result = ResultBuilder().build(
        RequestContext("Find three routes.", scene.id, scene.preference),
        scene,
        _navigation(scene, _candidates(scene), attempts=2),
    )
    valid_document = serializer.to_dict(result)
    validator = ResultSchemaValidator(_ASSIGNMENT_SCHEMA)

    validator.validate(valid_document)
    missing_request = dict(valid_document)
    missing_request.pop("request")
    with pytest.raises(ResultSchemaValidationError, match="request"):
        validator.validate(missing_request)

    invalid_status = dict(valid_document)
    invalid_status["status"] = "unknown"
    with pytest.raises(ResultSchemaValidationError, match="status"):
        validator.validate(invalid_status)


def test_serialization_preserves_waypoints_metrics_and_constraints(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    navigation = _navigation(scene, _candidates(scene), attempts=2)
    result = ResultBuilder().build(
        RequestContext("Find three routes.", scene.id, scene.preference),
        scene,
        navigation,
    )

    document = serializer.to_dict(result)
    output_route = document["routes"][0]
    source_route = navigation.selection_result.selected_routes[0]
    source_validation = source_route.validation

    assert output_route["waypoints"] == [
        point.to_json_array() for point in source_route.candidate.waypoints
    ]
    assert output_route["length_m"] == source_validation.length_m
    assert output_route["min_clearance_m"] == source_validation.min_clearance_m
    assert output_route["validation"]["status"] == "valid"
    assert document["constraints_applied"] == {
        "start": scene.start.to_json_array(),
        "goal": scene.goal.to_json_array(),
        "max_altitude": scene.max_altitude,
        "max_distance": scene.max_distance,
        "clearance": scene.clearance,
        "obstacle_ids": ["O1"],
    }
    assert json.loads(serializer.to_json(result)) == document


@pytest.mark.parametrize("attempts", [0, MAX_ATTEMPTS])
def test_error_attempt_count_boundaries_serialize(
    serializer: ResultSerializer, attempts: int
) -> None:
    result = ResultBuilder().build(
        RequestContext("Malformed input.", "scene-A"),
        None,
        None,
        error=ResultError(ResultErrorCode.MALFORMED_INPUT, "Malformed input."),
        attempts_used=attempts,
    )

    assert serializer.to_dict(result)["attempts"] == attempts


@pytest.mark.parametrize("attempts_used", [True, 1.5, -1, 13])
def test_error_attempt_count_rejects_invalid_values_with_navigation_result(
    attempts_used: object,
) -> None:
    scene = _scene()

    with pytest.raises(ResultContractError, match="between zero and twelve"):
        ResultBuilder().build(
            RequestContext("Planning failed.", scene.id, scene.preference),
            None,
            _navigation(scene, (), attempts=1),
            error=ResultError(ResultErrorCode.TOOL_FAILURE, "Planning failed."),
            attempts_used=cast(int, attempts_used),
        )


def test_error_attempt_count_must_match_navigation_result() -> None:
    scene = _scene()

    with pytest.raises(ResultContractError, match="must match"):
        ResultBuilder().build(
            RequestContext("Planning failed.", scene.id, scene.preference),
            None,
            _navigation(scene, (), attempts=2),
            error=ResultError(ResultErrorCode.TOOL_FAILURE, "Planning failed."),
            attempts_used=1,
        )


def test_error_attempt_count_accepts_matching_and_navigation_only_values(
    serializer: ResultSerializer,
) -> None:
    scene = _scene()
    context = RequestContext("Planning failed.", scene.id, scene.preference)
    navigation = _navigation(scene, (), attempts=2)
    error = ResultError(ResultErrorCode.TOOL_FAILURE, "Planning failed.")

    matching = ResultBuilder().build(
        context,
        None,
        navigation,
        error=error,
        attempts_used=2,
    )
    navigation_only = ResultBuilder().build(
        context,
        None,
        navigation,
        error=error,
    )

    assert matching.attempts == 2
    assert navigation_only.attempts == 2
    assert serializer.to_dict(matching)["attempts"] == 2


def test_error_attempt_count_above_limit_is_rejected() -> None:
    with pytest.raises(ResultContractError, match="between zero and twelve"):
        ResultBuilder().build(
            RequestContext("Malformed input.", "scene-A"),
            None,
            None,
            error=ResultError(
                ResultErrorCode.MALFORMED_INPUT,
                "Malformed input.",
            ),
            attempts_used=13,
        )


def test_navigation_result_rejects_attempt_count_outside_limit() -> None:
    empty_selection = RouteSelectionResult((), 0, "No candidates passed validation.")

    with pytest.raises(DomainValidationError, match="attempt_count"):
        NavigationResult((), (), empty_selection, 13)
