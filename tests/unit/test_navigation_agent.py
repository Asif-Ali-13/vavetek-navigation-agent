"""Offline tests for navigation tool execution and the bounded agent loop."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from application.llm_contracts import (
    LLMMessage,
    LLMRole,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from application.navigation_agent import NavigationAgent
from application.navigation_orchestrator import NavigationOrchestrator
from application.navigation_tool_executor import (
    NAVIGATION_TOOLS,
    NavigationToolExecutor,
)
from application.planning_limits import (
    MAX_LLM_INTERACTION_LIMIT,
    MAX_PLANNING_ATTEMPTS,
    MAX_TOOL_CALL_RETRIES,
)
from application.result_models import (
    RequestContext,
    ResultErrorCode,
    ResultStatus,
)
from application.route_planning_service import RoutePlanningService
from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RankedRoute, RouteSelectionResult
from domain.models.route_validation_result import (
    RouteValidationResult,
    ValidationCheck,
)
from domain.models.scene import Scene
from infrastructure.serialization.result_schema_validator import ResultSchemaValidator
from infrastructure.serialization.result_serializer import ResultSerializer

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CHECKS = (
    "waypoint_count",
    "start_goal",
    "bounds",
    "altitude",
    "obstacle_clearance",
    "distance",
)


def _scene() -> Scene:
    return Scene(
        id="agent-test",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 5, 2),
        goal=Point(9, 5, 2),
        max_altitude=9,
        max_distance=30,
        clearance=0.5,
        obstacles=(Obstacle("O1", Point(4, 4, 0), Point(6, 6, 5)),),
        preference="shortest",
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


def _validation(
    candidate: RouteCandidate, *, valid: bool = True
) -> RouteValidationResult:
    return RouteValidationResult(
        candidate.candidate_id,
        10.0,
        2.0,
        tuple(
            ValidationCheck(
                name,
                valid,
                None if valid else "Blocked by the test validator.",
            )
            for name in _CHECKS
        ),
    )


class FixedGenerator:
    def __init__(
        self,
        candidates: tuple[RouteCandidate, ...] = (),
    ) -> None:
        self.candidates = candidates
        self.calls: list[tuple[Scene, int, tuple[RouteCandidate, ...]]] = []

    def generate(
        self,
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> Sequence[RouteCandidate]:
        self.calls.append((scene, attempt_number, tuple(previously_generated)))
        return self.candidates


class FixedValidator:
    def __init__(self, invalid_ids: frozenset[str] = frozenset()) -> None:
        self.invalid_ids = invalid_ids

    def validate(
        self, scene: Scene, candidate: RouteCandidate
    ) -> RouteValidationResult:
        assert isinstance(scene, Scene)
        return _validation(candidate, valid=candidate.candidate_id not in self.invalid_ids)


class FixedSelector:
    def __init__(self) -> None:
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
        candidates = tuple(candidates)
        validation_results = tuple(validation_results)
        self.calls.append((scene, candidates, validation_results))
        validations = {result.candidate_id: result for result in validation_results}
        valid = tuple(
            candidate
            for candidate in candidates
            if validations[candidate.candidate_id].is_valid
        )
        selected = tuple(
            RankedRoute(index, candidate, validations[candidate.candidate_id])
            for index, candidate in enumerate(valid[:3], start=1)
        )
        return RouteSelectionResult(
            selected,
            len(valid),
            None if len(selected) == 3 else "Fewer than three test routes.",
        )


def _orchestrator(
    candidates: tuple[RouteCandidate, ...] = (),
    *,
    invalid_ids: frozenset[str] = frozenset(),
) -> tuple[NavigationOrchestrator, FixedGenerator, FixedSelector]:
    generator = FixedGenerator(candidates)
    selector = FixedSelector()
    service = RoutePlanningService(generator, FixedValidator(invalid_ids))
    return NavigationOrchestrator(service, selector), generator, selector


def _executor(
    scene: Scene | None = None,
    candidates: tuple[RouteCandidate, ...] | None = None,
    *,
    invalid_ids: frozenset[str] = frozenset(),
) -> tuple[NavigationToolExecutor, FixedGenerator, FixedSelector]:
    scene = scene or _scene()
    orchestrator, generator, selector = _orchestrator(
        _candidates(scene) if candidates is None else candidates,
        invalid_ids=invalid_ids,
    )
    return (
        NavigationToolExecutor(
            scene, orchestrator, RequestContext("Find routes", scene.id)
        ),
        generator,
        selector,
    )


def _call(
    name: str, call_id: str, arguments: dict[str, object] | None = None
) -> ToolCall:
    return ToolCall(call_id, name, arguments or {})


def _interpret_call(
    call_id: str = "interpret-1",
    *,
    route_count: int = 3,
    constraints: dict[str, object] | None = None,
) -> ToolCall:
    arguments: dict[str, object] = {
        "goal": "Reach the scene destination.",
        "requested_route_count": route_count,
    }
    if constraints is not None:
        arguments["constraints"] = constraints
    return _call("interpret_request", call_id, arguments)


def _batch_call(call_id: str) -> ToolCall:
    return _call("request_next_batch", call_id)


def _finish_call(call_id: str) -> ToolCall:
    return _call("finish_planning", call_id)


class ScriptedLLM:
    def __init__(self, replies: Sequence[LLMMessage | Exception]) -> None:
        self.replies = list(replies)
        self.calls: list[
            tuple[tuple[LLMMessage, ...], tuple[ToolDefinition, ...]]
        ] = []

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolDefinition],
    ) -> LLMMessage:
        self.calls.append((tuple(messages), tuple(tools)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _tool_message(*calls: ToolCall) -> LLMMessage:
    return LLMMessage(LLMRole.ASSISTANT, tool_calls=calls)


def _tool_content(result: ToolResult) -> Mapping[str, object]:
    assert isinstance(result.content, Mapping)
    return result.content


def _mapping(value: object) -> Mapping[str, object]:
    assert isinstance(value, Mapping)
    return value


def _sequence(value: object) -> Sequence[object]:
    assert isinstance(value, Sequence)
    return value


def _error_code(result: ToolResult) -> object:
    return _mapping(_tool_content(result)["error"])["code"]


def test_tool_executor_interprets_constraints_and_preserves_unspecified_scene_values() -> None:
    scene = _scene()
    executor, generator, _ = _executor(scene)

    result = executor.execute(
        _interpret_call(
            constraints={
                "preference": "clearance",
                "max_altitude": 8,
                "obstacles": [],
            }
        )
    )

    assert _tool_content(result)["ok"] is True
    assert executor.interpretation is not None
    assert executor.interpretation.requested_route_count == 3
    batch_result = executor.execute(_batch_call("batch-1"))
    assert _tool_content(batch_result)["attempt_number"] == 1
    planned_scene = generator.calls[0][0]
    assert planned_scene.preference == "clearance"
    assert planned_scene.max_altitude == 8
    assert planned_scene.max_distance == scene.max_distance
    assert planned_scene.clearance == scene.clearance
    assert planned_scene.start == scene.start
    assert planned_scene.goal == scene.goal
    assert planned_scene.obstacles == ()


@pytest.mark.parametrize(
    "arguments",
    [
        {"goal": "Find routes"},
        {"requested_route_count": 3},
        {"goal": "Find routes", "requested_route_count": 0},
        {"goal": "Find routes", "requested_route_count": 4},
        {"goal": "Find routes", "requested_route_count": True},
        {
            "goal": "Find routes",
            "requested_route_count": 3,
            "constraints": {"preference": "fastest"},
        },
        {
            "goal": "Find routes",
            "requested_route_count": 3,
            "constraints": {"max_distance": True},
        },
        {
            "goal": "Find routes",
            "requested_route_count": 3,
            "extra_scene_field": "start",
        },
    ],
)
def test_interpret_tool_rejects_missing_or_invalid_fields(
    arguments: dict[str, object],
) -> None:
    executor, generator, _ = _executor()

    result = executor.execute(_call("interpret_request", "interpret-bad", arguments))

    assert result.is_error
    assert _error_code(result) == "invalid_arguments"
    assert generator.calls == []


def test_interpret_tool_validates_obstacles_and_retains_all_other_values() -> None:
    scene = _scene()
    executor, generator, _ = _executor(scene)
    updated_obstacles = [
        {"id": "O2", "min": [3, 3, 0], "max": [4, 4, 5]}
    ]

    result = executor.execute(
        _interpret_call(constraints={"obstacles": updated_obstacles})
    )
    executor.execute(_batch_call("batch-1"))

    assert _tool_content(result)["ok"] is True
    updated_scene = generator.calls[0][0]
    assert updated_scene.obstacles == (
        Obstacle("O2", Point(3, 3, 0), Point(4, 4, 5)),
    )
    assert updated_scene.preference == scene.preference
    assert updated_scene.max_altitude == scene.max_altitude
    assert updated_scene.max_distance == scene.max_distance
    assert updated_scene.clearance == scene.clearance


def test_executor_exposes_all_tools_and_returns_structured_batch_and_snapshot() -> None:
    scene = _scene()
    candidates = (
        *_candidates(scene),
        RouteCandidate("invalid", (scene.start, scene.goal)),
    )
    executor, generator, selector = _executor(
        scene, candidates, invalid_ids=frozenset({"invalid"})
    )
    registered_names = {tool.name for tool in NAVIGATION_TOOLS}
    assert registered_names == {
        "interpret_request",
        "request_next_batch",
        "inspect_planning",
        "finish_planning",
    }

    before = executor.execute(_call("inspect_planning", "inspect-before"))
    assert _tool_content(before)["attempts_remaining"] == MAX_PLANNING_ATTEMPTS
    assert _tool_content(before)["session_finished"] is False

    interpreted = executor.execute(_interpret_call())
    batch = executor.execute(_batch_call("batch-1"))
    batch_data = _tool_content(batch)
    assert batch_data["attempt_number"] == 1
    assert batch_data["generated_candidate_count"] == 4
    assert batch_data["valid_candidate_count"] == 3
    assert batch_data["invalid_candidate_count"] == 1
    failures = _sequence(batch_data["validation_failures"])
    assert len(failures) == 1
    failure = _mapping(failures[0])
    assert failure["candidate_id"] == "invalid"
    assert failure["reasons"] == ("Blocked by the test validator.",) * len(_CHECKS)
    after = executor.execute(_call("inspect_planning", "inspect-after"))
    assert _tool_content(after)["attempts_used"] == 1
    assert _tool_content(after)["candidates_considered"] == 4
    assert _tool_content(after)["valid_candidates"] == 3

    finished = executor.execute(_finish_call("finish-1"))

    assert _tool_content(finished)["ok"] is True
    assert executor.final_result is not None
    assert executor.final_result.status is ResultStatus.OK
    assert executor.final_result.attempts == 1
    assert executor.final_result.shortfall is None
    assert len(generator.calls) == 1
    assert len(selector.calls) == 1
    assert _tool_content(interpreted)["requested_route_count"] == 3


def test_unknown_tool_and_bad_empty_tool_arguments_return_safe_errors() -> None:
    executor, _, _ = _executor()

    unknown = executor.execute(_call("not_registered", "unknown-1"))
    bad_inspection = executor.execute(
        _call("inspect_planning", "inspect-1", {"coordinates": [1, 2, 3]})
    )

    assert _error_code(unknown) == "unknown_tool"
    assert _error_code(bad_inspection) == "invalid_arguments"


def test_executor_returns_validation_reasons_for_empty_batch_as_an_attempt() -> None:
    executor, generator, _ = _executor(candidates=())
    executor.execute(_interpret_call())

    result = executor.execute(_batch_call("empty-batch"))
    snapshot = executor.execute(_call("inspect_planning", "inspect-1"))

    assert _tool_content(result)["attempt_number"] == 1
    assert _tool_content(result)["generated_candidate_count"] == 0
    assert _tool_content(result)["budget_exhausted"] is False
    assert _tool_content(snapshot)["attempts_used"] == 1
    assert _tool_content(snapshot)["empty_batch_encountered"] is True
    assert len(generator.calls) == 1


def test_finish_before_interpretation_or_a_batch_does_not_select() -> None:
    executor, _, selector = _executor()

    not_interpreted = executor.execute(_finish_call("finish-early"))
    executor.execute(_interpret_call())
    no_batch = executor.execute(_finish_call("finish-no-batch"))

    assert _error_code(not_interpreted) == "request_not_interpreted"
    assert _error_code(no_batch) == "no_planning_attempts"
    assert selector.calls == []


def test_tool_schemas_do_not_allow_llm_supplied_route_or_result_fields() -> None:
    schemas = {tool.name: tool.parameters_schema for tool in NAVIGATION_TOOLS}
    interpret = _mapping(schemas["interpret_request"])
    properties = _mapping(interpret["properties"])
    finish = _mapping(schemas["finish_planning"])
    assert "coordinates" not in properties
    assert "routes" not in properties
    assert "metrics" not in properties
    assert "ranking" not in properties
    assert "recommended_route_id" not in properties
    assert finish["additionalProperties"] is False


def test_agent_runs_interpretation_multiple_tools_batches_and_deterministic_finish() -> None:
    scene = _scene()
    candidates = _candidates(scene)
    orchestrator, generator, selector = _orchestrator(candidates)
    llm = ScriptedLLM(
        [
            _tool_message(
                _interpret_call(route_count=1),
                _call("inspect_planning", "inspect-initial"),
            ),
            _tool_message(_batch_call("batch-1")),
            _tool_message(_finish_call("finish-1")),
        ]
    )
    agent = NavigationAgent(llm, orchestrator)

    result = agent.run("Find one route.", scene)

    assert result.status is ResultStatus.OK
    assert len(result.routes) == 3
    assert result.recommended_route_id == result.routes[0].candidate_id
    assert len(llm.calls) == 3
    assert len(generator.calls) == 1
    assert len(selector.calls) == 1
    assert llm.calls[1][0][-3].role is LLMRole.ASSISTANT
    assert llm.calls[1][0][-3].tool_calls[0].call_id == "interpret-1"
    assert llm.calls[1][0][-2].role is LLMRole.TOOL
    assert llm.calls[1][0][-2].tool_call_id == "interpret-1"
    assert llm.calls[1][0][-1].role is LLMRole.TOOL
    assert llm.calls[1][0][-1].tool_call_id == "inspect-initial"
    assert json.loads(llm.calls[1][0][-1].content or "")["attempts_used"] == 0

    serializer = ResultSerializer(
        ResultSchemaValidator(_PROJECT_ROOT / "schema" / "result.schema.json")
    )
    document = serializer.to_dict(result)
    assert document["status"] == "ok"


def test_agent_selects_once_from_all_candidates_across_multiple_batches() -> None:
    scene = _scene()
    candidates = _candidates(scene)

    class TwoBatchGenerator:
        def __init__(self) -> None:
            self.calls: list[
                tuple[Scene, int, tuple[RouteCandidate, ...]]
            ] = []

        def generate(
            self,
            scene: Scene,
            attempt_number: int,
            previously_generated: Sequence[RouteCandidate],
        ) -> Sequence[RouteCandidate]:
            self.calls.append(
                (scene, attempt_number, tuple(previously_generated))
            )
            return candidates[:1] if attempt_number == 1 else candidates[1:]

    generator = TwoBatchGenerator()
    selector = FixedSelector()
    orchestrator = NavigationOrchestrator(
        RoutePlanningService(generator, FixedValidator()), selector
    )
    llm = ScriptedLLM(
        [
            _tool_message(_interpret_call()),
            _tool_message(_batch_call("batch-1")),
            _tool_message(_call("inspect_planning", "inspect-1")),
            _tool_message(_batch_call("batch-2")),
            _tool_message(_finish_call("finish-1")),
        ]
    )

    result = NavigationAgent(llm, orchestrator).run("Find three routes.", scene)

    assert result.status is ResultStatus.OK
    assert [call[1] for call in generator.calls] == [1, 2]
    assert len(selector.calls) == 1
    assert selector.calls[0][1] == candidates
    assert len(selector.calls[0][2]) == len(candidates)


def test_agent_normal_text_finishes_only_through_deterministic_selection() -> None:
    scene = _scene()
    orchestrator, _, selector = _orchestrator(_candidates(scene))
    llm = ScriptedLLM(
        [
            _tool_message(_interpret_call()),
            _tool_message(_batch_call("batch-1")),
            LLMMessage(LLMRole.ASSISTANT, "The planning is complete."),
        ]
    )

    result = NavigationAgent(llm, orchestrator).run("Find three routes.", scene)

    assert result.status is ResultStatus.OK
    assert len(selector.calls) == 1


def test_agent_returns_controlled_error_for_empty_assistant_response() -> None:
    scene = _scene()
    orchestrator, _, selector = _orchestrator(_candidates(scene))
    llm = ScriptedLLM([LLMMessage(LLMRole.ASSISTANT, "  ")])

    result = NavigationAgent(llm, orchestrator).run("Find routes.", scene)

    assert result.status is ResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is ResultErrorCode.LLM_FAILURE
    assert result.routes == ()
    assert selector.calls == []


def test_agent_provider_failure_never_fabricates_success_after_planning() -> None:
    scene = _scene()
    orchestrator, _, selector = _orchestrator(_candidates(scene))
    llm = ScriptedLLM(
        [
            _tool_message(_interpret_call()),
            _tool_message(_batch_call("batch-1")),
            RuntimeError("provider internals must not leak"),
        ]
    )

    result = NavigationAgent(llm, orchestrator).run("Find routes.", scene)

    assert result.status is ResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is ResultErrorCode.LLM_FAILURE
    assert "provider internals" not in result.error.message
    assert result.attempts == 1
    assert result.routes == ()
    assert selector.calls == []


def test_agent_rejects_duplicate_tool_call_ids_without_second_execution() -> None:
    scene = _scene()
    orchestrator, generator, _ = _orchestrator(_candidates(scene))
    llm = ScriptedLLM(
        [
            _tool_message(_interpret_call("reused-id")),
            _tool_message(_batch_call("reused-id")),
        ]
    )

    result = NavigationAgent(llm, orchestrator).run("Find routes.", scene)

    assert result.status is ResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is ResultErrorCode.LLM_FAILURE
    assert generator.calls == []
    assert len(llm.calls) == 2


def test_agent_stops_after_bounded_tool_retries() -> None:
    scene = _scene()
    orchestrator, generator, _ = _orchestrator(_candidates(scene))
    llm = ScriptedLLM(
        [
            _tool_message(_call("unknown_tool", f"bad-{index}"))
            for index in range(MAX_TOOL_CALL_RETRIES + 1)
        ]
    )

    result = NavigationAgent(llm, orchestrator).run("Find routes.", scene)

    assert result.status is ResultStatus.ERROR
    assert result.error is not None
    assert result.error.code is ResultErrorCode.TOOL_FAILURE
    assert generator.calls == []
    assert len(llm.calls) == MAX_TOOL_CALL_RETRIES + 1
    assert sum(
        message.role is LLMRole.TOOL for message in llm.calls[-1][0]
    ) == MAX_TOOL_CALL_RETRIES


def test_agent_interaction_limit_is_separate_and_bounded() -> None:
    scene = _scene()
    orchestrator, generator, _ = _orchestrator()
    llm = ScriptedLLM([_tool_message(_interpret_call())])

    result = NavigationAgent(llm, orchestrator, interaction_limit=1).run(
        "Find routes.", scene
    )

    assert result.status is ResultStatus.ERROR
    assert result.attempts == 0
    assert len(llm.calls) == 1
    assert generator.calls == []
    with pytest.raises(DomainValidationError, match="interaction_limit"):
        NavigationAgent(llm, orchestrator, interaction_limit=MAX_LLM_INTERACTION_LIMIT + 1)


def test_agent_finalizes_after_twelve_empty_batches_without_claiming_infeasibility() -> None:
    scene = _scene()
    orchestrator, generator, selector = _orchestrator(())
    replies = [_tool_message(_interpret_call())]
    replies.extend(
        _tool_message(_batch_call(f"batch-{attempt}"))
        for attempt in range(1, MAX_PLANNING_ATTEMPTS + 1)
    )
    llm = ScriptedLLM(replies)

    result = NavigationAgent(llm, orchestrator).run("Find routes.", scene)

    assert result.status is ResultStatus.NOT_FOUND
    assert result.attempts == MAX_PLANNING_ATTEMPTS
    assert result.shortfall is not None
    assert result.shortfall.kind.value == "budget_exhausted"
    assert len(generator.calls) == MAX_PLANNING_ATTEMPTS
    assert len(selector.calls) == 1
    assert len(llm.calls) == MAX_PLANNING_ATTEMPTS + 1


def test_agent_handles_an_extra_batch_call_after_budget_exhaustion() -> None:
    scene = _scene()
    orchestrator, generator, selector = _orchestrator(())
    replies = [
        _tool_message(_interpret_call()),
        _tool_message(
            *(
                _batch_call(f"batch-{attempt}")
                for attempt in range(1, MAX_PLANNING_ATTEMPTS + 2)
            )
        ),
    ]
    llm = ScriptedLLM(replies)

    result = NavigationAgent(llm, orchestrator).run("Find routes.", scene)

    assert result.status is ResultStatus.NOT_FOUND
    assert result.attempts == MAX_PLANNING_ATTEMPTS
    assert len(generator.calls) == MAX_PLANNING_ATTEMPTS
    assert len(selector.calls) == 1
    assert len(llm.calls) == 2


def test_executor_rejects_thirteenth_planning_batch() -> None:
    executor, generator, _ = _executor(candidates=())
    executor.execute(_interpret_call())
    for attempt in range(1, MAX_PLANNING_ATTEMPTS + 1):
        executor.execute(_batch_call(f"batch-{attempt}"))

    result = executor.execute(_batch_call("batch-13"))

    assert _error_code(result) == "planning_budget_exhausted"
    assert len(generator.calls) == MAX_PLANNING_ATTEMPTS
    assert executor.planning_budget_exhausted


def test_agent_rejects_malformed_and_repeated_invalid_tool_patterns() -> None:
    scene = _scene()
    orchestrator, generator, _ = _orchestrator(_candidates(scene))
    llm = ScriptedLLM(
        [
            _tool_message(
                _call(
                    "interpret_request",
                    "invalid-1",
                    {"goal": "Missing route count"},
                )
            ),
            _tool_message(_interpret_call("valid-interpret")),
            _tool_message(_batch_call("batch-1")),
            LLMMessage(LLMRole.ASSISTANT, "Done."),
        ]
    )

    result = NavigationAgent(llm, orchestrator).run("Find routes.", scene)

    assert result.status is ResultStatus.OK
    assert len(generator.calls) == 1
    assert len(llm.calls) == 4
