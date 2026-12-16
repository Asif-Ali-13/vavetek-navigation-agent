"""Application orchestration for bounded route planning and selection."""

from collections.abc import Sequence
from dataclasses import dataclass

from application.interfaces.route_selector import RouteSelector
from application.route_planning_service import RoutePlanningService
from domain.exceptions import DomainValidationError
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RouteSelectionResult
from domain.models.route_validation_result import RouteValidationResult
from domain.models.scene import Scene

_MAX_PLANNING_ATTEMPTS = 12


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
            or not 1 <= self.attempt_count <= _MAX_PLANNING_ATTEMPTS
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
        if not isinstance(scene, Scene):
            raise DomainValidationError("Navigation planning requires a Scene.")

        candidates: list[RouteCandidate] = []
        validation_results: list[RouteValidationResult] = []
        attempt_count = 0
        first_empty_batch_attempt: int | None = None

        # Empty proposals do not prove infeasibility; each service call is an attempt.
        for attempt_number in range(1, _MAX_PLANNING_ATTEMPTS + 1):
            batch = self._route_planning_service.generate_and_validate_batch(
                scene, attempt_number, tuple(candidates)
            )
            attempt_count += 1
            if batch.attempt_number != attempt_number:
                raise DomainValidationError(
                    "RoutePlanningService returned a mismatched attempt number."
                )
            candidates.extend(batch.candidates)
            validation_results.extend(batch.validation_results)
            if not batch.candidates and first_empty_batch_attempt is None:
                first_empty_batch_attempt = attempt_number

        immutable_candidates = tuple(candidates)
        immutable_results = tuple(validation_results)
        selection_result = self._route_selector.select(
            scene, immutable_candidates, immutable_results
        )
        return NavigationResult(
            immutable_candidates,
            immutable_results,
            selection_result,
            attempt_count,
            first_empty_batch_attempt,
        )
