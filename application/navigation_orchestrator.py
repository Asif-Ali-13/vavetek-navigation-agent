"""Application orchestration for bounded route planning and selection."""

from collections.abc import Sequence
from dataclasses import dataclass

from application.incremental_planning import IncrementalPlanningSession
from application.interfaces.route_selector import RouteSelector
from application.planning_limits import MAX_PLANNING_ATTEMPTS
from application.route_planning_service import RoutePlanningService
from domain.exceptions import DomainValidationError
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RouteSelectionResult
from domain.models.route_validation_result import RouteValidationResult
from domain.models.scene import Scene


@dataclass(frozen=True, slots=True)
class NavigationResult:
    """Accumulated planning evidence and the final route-selection outcome."""

    candidates: tuple[RouteCandidate, ...]
    validation_results: tuple[RouteValidationResult, ...]
    selection_result: RouteSelectionResult
    attempt_count: int
    first_empty_batch_attempt: int | None = None

    def __post_init__(self) -> None:
        """Keep accumulated evidence immutable and internally associated."""
        for field_name in ("candidates", "validation_results"):
            values = getattr(self, field_name)
            if isinstance(values, (str, bytes, bytearray)) or not isinstance(
                values, Sequence
            ):
                raise DomainValidationError(f"{field_name} must be a sequence.")
            object.__setattr__(self, field_name, tuple(values))

        if any(not isinstance(item, RouteCandidate) for item in self.candidates):
            raise DomainValidationError(
                "candidates must contain only RouteCandidate instances."
            )
        if any(
            not isinstance(item, RouteValidationResult)
            for item in self.validation_results
        ):
            raise DomainValidationError(
                "validation_results must contain only RouteValidationResult instances."
            )
        if len(self.candidates) != len(self.validation_results):
            raise DomainValidationError(
                "Each candidate must have exactly one validation result."
            )
        if any(
            candidate.candidate_id != result.candidate_id
            for candidate, result in zip(
                self.candidates, self.validation_results, strict=True
            )
        ):
            raise DomainValidationError(
                "Each validation result must match its candidate ID and position."
            )
        if not isinstance(self.selection_result, RouteSelectionResult):
            raise DomainValidationError(
                "selection_result must be a RouteSelectionResult."
            )
        if (
            isinstance(self.attempt_count, bool)
            or not isinstance(self.attempt_count, int)
            or not 1 <= self.attempt_count <= MAX_PLANNING_ATTEMPTS
        ):
            raise DomainValidationError(
                "attempt_count must be between one and the planning-attempt limit."
            )
        if self.first_empty_batch_attempt is not None and (
            isinstance(self.first_empty_batch_attempt, bool)
            or not isinstance(self.first_empty_batch_attempt, int)
            or not 1 <= self.first_empty_batch_attempt <= self.attempt_count
        ):
            raise DomainValidationError(
                "first_empty_batch_attempt must identify an actual planning attempt."
            )


class NavigationOrchestrator:
    """Run bounded planning attempts, then delegate selection."""

    def __init__(
        self,
        route_planning_service: RoutePlanningService,
        route_selector: RouteSelector,
    ) -> None:
        """Create the orchestrator with injected planning and selection services."""
        if route_planning_service is None:
            raise DomainValidationError("A RoutePlanningService is required.")
        if route_selector is None:
            raise DomainValidationError("A RouteSelector is required.")
        self._route_planning_service = route_planning_service
        self._route_selector = route_selector

    def plan_routes(self, scene: Scene) -> NavigationResult:
        """Accumulate up to the attempt cap, retaining early empty-batch evidence."""
        session = self.start_planning(scene)
        for _ in range(MAX_PLANNING_ATTEMPTS):
            session.request_next_batch()
        return session.finish()

    def start_planning(self, scene: Scene) -> IncrementalPlanningSession:
        """Create an incremental session using this orchestrator's dependencies."""
        return IncrementalPlanningSession(
            scene, self._route_planning_service, self._route_selector
        )
