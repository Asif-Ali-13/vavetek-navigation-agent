"""Allow-listed deterministic tools for the navigation agent."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from numbers import Real
from typing import cast
import uuid

from application.incremental_planning import (
    IncrementalPlanningSession,
    PlanningLimitReached,
)
from application.interfaces.event_sink import EventSink
from application.interfaces.tool_executor import ToolExecutor
from application.llm_contracts import (
    ConstraintUpdate,
    RequestInterpretation,
    ToolCall,
    ToolDefinition,
    ToolResult,
)
from application.navigation_orchestrator import NavigationOrchestrator
from application.planning_limits import MAX_PLANNING_ATTEMPTS
from application.result_builder import ResultBuilder, ResultContractError
from application.result_models import (
    FinalNavigationResult,
    RequestContext,
    ResultError,
    ResultErrorCode,
    ResultStatus,
)
from domain.exceptions import DomainValidationError
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.scene import Scene

_INTERPRET_REQUEST = "interpret_request"
_REQUEST_NEXT_BATCH = "request_next_batch"
_INSPECT_PLANNING = "inspect_planning"
_FINISH_PLANNING = "finish_planning"

_EMPTY_ARGUMENTS_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}

NAVIGATION_TOOLS = (
    ToolDefinition(
        _INTERPRET_REQUEST,
        "Interpret the user's navigation intent and apply only the supported "
        "constraint updates. Call this before requesting planning batches.",
        {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "minLength": 1},
                "requested_route_count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 3,
                },
                "constraints": {
                    "type": "object",
                    "description": (
                        "Only include fields that should change. An obstacles "
                        "array replaces the complete obstacle set; null or omission "
                        "retains the current set."
                    ),
                    "properties": {
                        "preference": {
                            "type": ["string", "null"],
                            "enum": ["shortest", "clearance", None],
                        },
                        "max_altitude": {
                            "type": ["number", "null"],
                            "description": "Maximum allowed waypoint altitude in metres.",
                        },
                        "max_distance": {
                            "type": ["number", "null"],
                            "description": "Maximum route length in metres.",
                        },
                        "clearance": {
                            "type": ["number", "null"],
                            "description": "Minimum required obstacle clearance in metres.",
                        },
                        "obstacles": {
                            "type": ["array", "null"],
                            "description": (
                                "Complete replacement set of axis-aligned box "
                                "obstacles; null retains the existing set."
                            ),
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string", "minLength": 1},
                                    "min": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 3,
                                        "maxItems": 3,
                                    },
                                    "max": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 3,
                                        "maxItems": 3,
                                    },
                                },
                                "required": ["id", "min", "max"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "additionalProperties": False,
                },
            },
            "required": ["goal", "requested_route_count"],
            "additionalProperties": False,
        },
    ),
    ToolDefinition(
        _REQUEST_NEXT_BATCH,
        "Generate and validate exactly one next route batch. One call consumes "
        f"one planning attempt; at most {MAX_PLANNING_ATTEMPTS} attempts are allowed.",
        _EMPTY_ARGUMENTS_SCHEMA,
    ),
    ToolDefinition(
        _INSPECT_PLANNING,
        "Read a safe summary of the current planning session without changing it.",
        _EMPTY_ARGUMENTS_SCHEMA,
    ),
    ToolDefinition(
        _FINISH_PLANNING,
        "Finish planning and use deterministic selection to rank the accumulated "
        "validated candidates.",
        _EMPTY_ARGUMENTS_SCHEMA,
    ),
)


class NavigationToolExecutor(ToolExecutor):
    """Execute only the navigation operations explicitly exposed to the LLM."""

    def __init__(
        self,
        scene: Scene,
        navigation_orchestrator: NavigationOrchestrator,
        request_context: RequestContext,
        result_builder: ResultBuilder | None = None,
        *,
        event_sink: EventSink | None = None,
        correlation_id: str | None = None,
    ) -> None:
        if not isinstance(scene, Scene):
            raise DomainValidationError("A validated Scene is required.")
        if navigation_orchestrator is None:
            raise DomainValidationError("A NavigationOrchestrator is required.")
        if not isinstance(request_context, RequestContext):
            raise DomainValidationError("A RequestContext is required.")
        if correlation_id is not None and (
            not isinstance(correlation_id, str) or not correlation_id.strip()
        ):
            raise DomainValidationError("correlation_id must be a non-empty string.")
        self._base_scene = scene
        self._scene = scene
        self._navigation_orchestrator = navigation_orchestrator
        self._request_context = request_context
        self._event_sink = event_sink
        self._correlation_id = (
            correlation_id if correlation_id is not None else uuid.uuid4().hex
        )
        self._result_builder = (
            result_builder if result_builder is not None else ResultBuilder()
        )
        self._interpretation: RequestInterpretation | None = None
        self._planning_session: IncrementalPlanningSession | None = None
        self._final_result: FinalNavigationResult | None = None
        self._finish_attempted = False
        self._budget_exhaustion_logged = False

    @property
    def interpretation(self) -> RequestInterpretation | None:
        """Return the validated request interpretation, if one was accepted."""
        return self._interpretation

    @property
    def effective_scene(self) -> Scene:
        """Return the validated scene after any accepted constraint update."""
        return self._scene

    @property
    def final_result(self) -> FinalNavigationResult | None:
        """Return the final result once deterministic finalization has completed."""
        return self._final_result

    @property
    def planning_budget_exhausted(self) -> bool:
        """Return whether the planning session consumed all allowed attempts."""
        if self._planning_session is None:
            return False
        return self._planning_session.snapshot().remaining_attempts == 0

    @property
    def attempts_used(self) -> int:
        """Return the number of completed planning attempts in this request."""
        if self._planning_session is None:
            return 0
        return self._planning_session.snapshot().attempt_count

    def execute(self, call: ToolCall) -> ToolResult:
        """Dispatch a single tool call and return a correlated structured result."""
        if not isinstance(call, ToolCall):
            raise DomainValidationError("ToolExecutor requires a ToolCall.")
        self._emit(
            "tool_invocation",
            tool_name=self._safe_tool_name(call.name),
        )
        if self._final_result is not None:
            result = self._error(
                call.call_id,
                "workflow_finished",
                "The navigation workflow has already finished.",
            )
        elif call.name == _INTERPRET_REQUEST:
            result = self._interpret_request(call)
        elif call.name == _REQUEST_NEXT_BATCH:
            result = self._request_next_batch(call)
        elif call.name == _INSPECT_PLANNING:
            result = self._inspect_planning(call)
        elif call.name == _FINISH_PLANNING:
            result = self._finish_planning(call)
        else:
            result = self._error(
                call.call_id, "unknown_tool", "The requested tool is unknown."
            )
        self._emit(
            "tool_result",
            tool_name=self._safe_tool_name(call.name),
            success=not result.is_error,
            details={"error_code": self._tool_error_code(result)},
        )
        return result

    def finalize(self) -> FinalNavigationResult:
        """Finish once and build a truthful result from deterministic evidence."""
        if self._final_result is not None:
            return self._final_result
        if self._planning_session is None:
            return self.fail(
                ResultErrorCode.TOOL_FAILURE,
                "Request interpretation did not complete before finalization.",
            )

        snapshot = self._planning_session.snapshot()
        if snapshot.attempt_count == 0:
            return self.fail(
                ResultErrorCode.TOOL_FAILURE,
                "No completed planning attempt is available for finalization.",
            )
        if self._finish_attempted:
            return self.fail(
                ResultErrorCode.TOOL_FAILURE,
                "Deterministic finalization could not be completed.",
            )

        self._finish_attempted = True
        try:
            navigation_result = self._planning_session.finish()
        except DomainValidationError:
            return self.fail(
                ResultErrorCode.TOOL_FAILURE,
                "The deterministic planning session could not be finalized.",
            )

        try:
            self._final_result = self._result_builder.build(
                self._request_context,
                self._scene,
                navigation_result,
            )
        except ResultContractError:
            self._final_result = self._error_result(
                ResultErrorCode.OTHER,
                "Deterministic selection did not produce a result allowed by "
                "the assignment output contract.",
                navigation_result.attempt_count,
            )
        self._emit(
            "final_selection_completed",
            success=self._final_result.status is not ResultStatus.ERROR,
            details={
                "status": self._final_result.status.value,
                "selected_route_count": len(self._final_result.routes),
            },
        )
        return self._final_result

    def fail(
        self, code: ResultErrorCode, message: str
    ) -> FinalNavigationResult:
        """Return an error result with the number of completed attempts so far."""
        if self._final_result is not None:
            return self._final_result
        attempts = (
            self._planning_session.snapshot().attempt_count
            if self._planning_session is not None
            else 0
        )
        self._final_result = self._error_result(code, message, attempts)
        return self._final_result

    def _interpret_request(self, call: ToolCall) -> ToolResult:
        if self._planning_session is not None:
            return self._error(
                call.call_id,
                "already_interpreted",
                "Request interpretation has already been applied.",
            )
        try:
            interpretation = self._parse_interpretation(call.arguments)
            constraints = interpretation.constraints
            scene = replace(
                self._base_scene,
                preference=constraints.preference or self._base_scene.preference,
                max_altitude=(
                    constraints.max_altitude
                    if constraints.max_altitude is not None
                    else self._base_scene.max_altitude
                ),
                max_distance=(
                    constraints.max_distance
                    if constraints.max_distance is not None
                    else self._base_scene.max_distance
                ),
                clearance=(
                    constraints.clearance
                    if constraints.clearance is not None
                    else self._base_scene.clearance
                ),
                obstacles=(
                    constraints.obstacles
                    if constraints.obstacles is not None
                    else self._base_scene.obstacles
                ),
            )
            session = self._navigation_orchestrator.start_planning(scene)
        except (DomainValidationError, _InvalidToolArguments):
            return self._error(
                call.call_id,
                "invalid_arguments",
                "Request interpretation arguments are invalid.",
            )

        self._interpretation = interpretation
        self._scene = scene
        self._planning_session = session
        self._request_context = replace(
            self._request_context, preference=scene.preference
        )
        changed_fields = [
            field
            for field in ("max_altitude", "max_distance", "clearance", "preference", "obstacles")
            if getattr(self._base_scene, field) != getattr(scene, field)
        ]
        self._emit(
            "interpretation_completed",
            success=True,
            details={
                "requested_route_count": interpretation.requested_route_count,
                "constraint_fields_changed": changed_fields,
            },
        )
        return self._success(
            call.call_id,
            {
                "goal": interpretation.goal,
                "requested_route_count": interpretation.requested_route_count,
                "constraints_applied": {
                    "preference": scene.preference,
                    "max_altitude": scene.max_altitude,
                    "max_distance": scene.max_distance,
                    "clearance": scene.clearance,
                    "obstacle_ids": [
                        obstacle.obstacle_id for obstacle in scene.obstacles
                    ],
                },
            },
        )

    def _request_next_batch(self, call: ToolCall) -> ToolResult:
        if call.arguments:
            return self._invalid_empty_arguments(call.call_id)
        if self._planning_session is None:
            return self._error(
                call.call_id,
                "request_not_interpreted",
                "Interpret the navigation request before planning.",
            )
        if self.planning_budget_exhausted:
            self._emit_budget_exhausted()
            return self._error(
                call.call_id,
                "planning_budget_exhausted",
                f"The {MAX_PLANNING_ATTEMPTS}-attempt planning budget is exhausted.",
            )
        attempt_number = self.attempts_used + 1
        self._emit(
            "planning_attempt_started",
            attempt_number=attempt_number,
        )
        try:
            batch = self._planning_session.request_next_batch()
        except PlanningLimitReached:
            self._emit_budget_exhausted()
            return self._error(
                call.call_id,
                "planning_budget_exhausted",
                f"The {MAX_PLANNING_ATTEMPTS}-attempt planning budget is exhausted.",
            )
        except DomainValidationError:
            self._emit(
                "planning_attempt_failed",
                attempt_number=attempt_number,
                success=False,
            )
            return self._error(
                call.call_id,
                "planning_failed",
                "The planning batch could not be completed.",
            )

        snapshot = self._planning_session.snapshot()
        valid_count = sum(
            validation.is_valid for validation in batch.validation_results
        )
        failures = [
            {
                "candidate_id": validation.candidate_id,
                "reasons": list(validation.rejection_reasons),
            }
            for validation in batch.validation_results
            if not validation.is_valid
        ]
        self._emit(
            "planning_attempt_completed",
            attempt_number=batch.attempt_number,
            success=True,
            details={
                "candidate_count": len(batch.candidates),
                "valid_candidate_count": valid_count,
                "invalid_candidate_count": len(batch.candidates) - valid_count,
                "empty_batch": not batch.candidates,
            },
        )
        for validation in batch.validation_results:
            self._emit(
                "candidate_validation",
                attempt_number=batch.attempt_number,
                success=validation.is_valid,
                details={
                    "candidate_id": validation.candidate_id,
                    "failed_checks": [
                        check.name
                        for check in validation.checks
                        if not check.passed
                    ],
                },
            )
        if snapshot.remaining_attempts == 0:
            self._emit_budget_exhausted()
        return self._success(
            call.call_id,
            {
                "attempt_number": batch.attempt_number,
                "generated_candidate_count": len(batch.candidates),
                "valid_candidate_count": valid_count,
                "invalid_candidate_count": len(batch.candidates) - valid_count,
                "validation_failures": failures,
                "budget_exhausted": snapshot.remaining_attempts == 0,
            },
        )

    def _inspect_planning(self, call: ToolCall) -> ToolResult:
        if call.arguments:
            return self._invalid_empty_arguments(call.call_id)
        if self._planning_session is None:
            return self._success(
                call.call_id,
                {
                    "attempts_used": 0,
                    "attempts_remaining": MAX_PLANNING_ATTEMPTS,
                    "candidates_considered": 0,
                    "valid_candidates": 0,
                    "empty_batch_encountered": False,
                    "session_finished": self._finish_attempted,
                },
            )

        snapshot = self._planning_session.snapshot()
        return self._success(
            call.call_id,
            {
                "attempts_used": snapshot.attempt_count,
                "attempts_remaining": snapshot.remaining_attempts,
                "candidates_considered": len(snapshot.candidates),
                "valid_candidates": sum(
                    result.is_valid for result in snapshot.validation_results
                ),
                "empty_batch_encountered": (
                    snapshot.first_empty_batch_attempt is not None
                ),
                "session_finished": self._finish_attempted,
            },
        )

    def _finish_planning(self, call: ToolCall) -> ToolResult:
        if call.arguments:
            return self._invalid_empty_arguments(call.call_id)
        if self._planning_session is None:
            return self._error(
                call.call_id,
                "request_not_interpreted",
                "Interpret the navigation request before finishing planning.",
            )
        if self._planning_session.snapshot().attempt_count == 0:
            return self._error(
                call.call_id,
                "no_planning_attempts",
                "Request one planning batch before finishing.",
            )

        result = self.finalize()
        if result.status is ResultStatus.ERROR:
            return self._error(
                call.call_id,
                "finalization_failed",
                "The deterministic planning result could not be finalized.",
            )
        return self._success(
            call.call_id,
            {
                "status": result.status.value,
                "attempts": result.attempts,
                "selected_route_count": len(result.routes),
            },
        )

    @staticmethod
    def _parse_interpretation(
        arguments: Mapping[str, object],
    ) -> RequestInterpretation:
        allowed = {"goal", "requested_route_count", "constraints"}
        if set(arguments) - allowed:
            raise _InvalidToolArguments
        goal = arguments.get("goal")
        route_count = arguments.get("requested_route_count")
        if not isinstance(goal, str) or not goal.strip():
            raise _InvalidToolArguments
        if isinstance(route_count, bool) or not isinstance(route_count, int):
            raise _InvalidToolArguments

        constraints_data = arguments.get("constraints", {})
        constraints = NavigationToolExecutor._parse_constraints(constraints_data)
        return RequestInterpretation(goal, route_count, constraints)

    @staticmethod
    def _parse_constraints(value: object) -> ConstraintUpdate:
        if value is None:
            return ConstraintUpdate()
        if not isinstance(value, Mapping):
            raise _InvalidToolArguments
        allowed = {
            "preference",
            "max_altitude",
            "max_distance",
            "clearance",
            "obstacles",
        }
        if set(value) - allowed:
            raise _InvalidToolArguments

        preference = value.get("preference")
        if preference is not None and not isinstance(preference, str):
            raise _InvalidToolArguments
        max_altitude = NavigationToolExecutor._optional_number(
            value.get("max_altitude")
        )
        max_distance = NavigationToolExecutor._optional_number(
            value.get("max_distance")
        )
        clearance = NavigationToolExecutor._optional_number(value.get("clearance"))

        obstacles: tuple[Obstacle, ...] | None = None
        if "obstacles" in value and value["obstacles"] is not None:
            raw_obstacles = value["obstacles"]
            if isinstance(raw_obstacles, (str, bytes, bytearray)) or not isinstance(
                raw_obstacles, Sequence
            ):
                raise _InvalidToolArguments
            obstacles = tuple(
                NavigationToolExecutor._parse_obstacle(obstacle)
                for obstacle in raw_obstacles
            )
        return ConstraintUpdate(
            preference=preference,
            max_altitude=max_altitude,
            max_distance=max_distance,
            clearance=clearance,
            obstacles=obstacles,
        )

    @staticmethod
    def _optional_number(value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _InvalidToolArguments
        try:
            return float(value)
        except OverflowError as exc:
            raise _InvalidToolArguments from exc

    @staticmethod
    def _parse_obstacle(value: object) -> Obstacle:
        if not isinstance(value, Mapping) or set(value) != {"id", "min", "max"}:
            raise _InvalidToolArguments
        obstacle_id = value["id"]
        if not isinstance(obstacle_id, str) or not obstacle_id.strip():
            raise _InvalidToolArguments
        try:
            minimum = Point.from_json_array(
                NavigationToolExecutor._point_sequence(value["min"])
            )
            maximum = Point.from_json_array(
                NavigationToolExecutor._point_sequence(value["max"])
            )
            return Obstacle(obstacle_id, minimum, maximum)
        except DomainValidationError:
            raise

    @staticmethod
    def _point_sequence(value: object) -> Sequence[Real]:
        if isinstance(value, (str, bytes, bytearray)) or not isinstance(
            value, Sequence
        ):
            raise _InvalidToolArguments
        if any(isinstance(item, bool) or not isinstance(item, Real) for item in value):
            raise _InvalidToolArguments
        return cast(Sequence[Real], value)

    @staticmethod
    def _invalid_empty_arguments(call_id: str) -> ToolResult:
        return NavigationToolExecutor._error(
            call_id,
            "invalid_arguments",
            "This tool does not accept arguments.",
        )

    def _error_result(
        self,
        code: ResultErrorCode,
        message: str,
        attempts: int,
    ) -> FinalNavigationResult:
        return self._result_builder.build(
            self._request_context,
            self._scene,
            None,
            error=ResultError(code, message),
            attempts_used=attempts,
        )

    def _emit(
        self,
        event: str,
        *,
        attempt_number: int | None = None,
        tool_name: str | None = None,
        success: bool | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if self._event_sink is not None:
            self._event_sink.emit(
                event,
                correlation_id=self._correlation_id,
                scene_id=self._scene.id,
                attempt_number=attempt_number,
                tool_name=tool_name,
                success=success,
                details=details,
            )

    def _emit_budget_exhausted(self) -> None:
        if self._budget_exhaustion_logged:
            return
        self._budget_exhaustion_logged = True
        self._emit("planning_budget_exhausted", success=True)

    @staticmethod
    def _safe_tool_name(name: str) -> str:
        if any(tool.name == name for tool in NAVIGATION_TOOLS):
            return name
        return "unknown"

    @staticmethod
    def _tool_error_code(result: ToolResult) -> str | None:
        if not result.is_error or not isinstance(result.content, Mapping):
            return None
        error = result.content.get("error")
        if not isinstance(error, Mapping):
            return None
        code = error.get("code")
        return code if isinstance(code, str) else None

    @staticmethod
    def _success(call_id: str, data: Mapping[str, object]) -> ToolResult:
        return ToolResult(call_id, {"ok": True, **data})

    @staticmethod
    def _error(call_id: str, code: str, message: str) -> ToolResult:
        return ToolResult(
            call_id,
            {"ok": False, "error": {"code": code, "message": message}},
            is_error=True,
        )


class _InvalidToolArguments(ValueError):
    """Signal rejected tool arguments without leaking their contents."""
