"""Incremental, bounded planning sessions for agent-driven navigation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from application.interfaces.route_selector import RouteSelector
from application.planning_limits import MAX_PLANNING_ATTEMPTS
from application.route_planning_service import (
    RouteGenerationBatchResult,
    RoutePlanningService,
)
from domain.exceptions import DomainValidationError
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RouteSelectionResult
from domain.models.route_validation_result import RouteValidationResult
from domain.models.scene import Scene

if TYPE_CHECKING:
    from application.navigation_orchestrator import NavigationResult


class PlanningLimitReached(RuntimeError):
    """Raised when a session is asked for more than its allowed attempts."""


@dataclass(frozen=True, slots=True)
class PlanningSnapshot:
    """Immutable view of all completed planning evidence in a session."""

    scene: Scene
    candidates: tuple[RouteCandidate, ...]
    validation_results: tuple[RouteValidationResult, ...]
    attempt_count: int
    first_empty_batch_attempt: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.scene, Scene):
            raise DomainValidationError("Planning snapshot requires a Scene.")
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
        if (
            isinstance(self.attempt_count, bool)
            or not isinstance(self.attempt_count, int)
            or not 0 <= self.attempt_count <= MAX_PLANNING_ATTEMPTS
        ):
            raise DomainValidationError(
                "attempt_count must be between zero and the planning-attempt limit."
            )
        if self.first_empty_batch_attempt is not None and (
            isinstance(self.first_empty_batch_attempt, bool)
            or not isinstance(self.first_empty_batch_attempt, int)
            or not 1 <= self.first_empty_batch_attempt <= self.attempt_count
        ):
            raise DomainValidationError(
                "first_empty_batch_attempt must identify an actual planning attempt."
            )

    @property
    def remaining_attempts(self) -> int:
        """Return the number of unconsumed planning attempts."""
        return MAX_PLANNING_ATTEMPTS - self.attempt_count


class IncrementalPlanningSession:
    """Own mutable session state while exposing immutable snapshots."""

    def __init__(
        self,
        scene: Scene,
        route_planning_service: RoutePlanningService,
        route_selector: RouteSelector,
    ) -> None:
        if not isinstance(scene, Scene):
            raise DomainValidationError("Navigation planning requires a Scene.")
        if route_planning_service is None:
            raise DomainValidationError("A RoutePlanningService is required.")
        if route_selector is None:
            raise DomainValidationError("A RouteSelector is required.")
        self._scene = scene
        self._route_planning_service = route_planning_service
        self._route_selector = route_selector
        self._candidates: list[RouteCandidate] = []
        self._validation_results: list[RouteValidationResult] = []
        self._attempt_count = 0
        self._first_empty_batch_attempt: int | None = None
        self._selection_attempted = False
        self._navigation_result: NavigationResult | None = None

    def request_next_batch(self) -> RouteGenerationBatchResult:
        """Complete and commit exactly one generator-plus-validation attempt."""
        if self._selection_attempted:
            raise DomainValidationError("Planning has already been finished.")
        if self._attempt_count >= MAX_PLANNING_ATTEMPTS:
            raise PlanningLimitReached(
                f"The {MAX_PLANNING_ATTEMPTS}-attempt planning limit was reached."
            )

        attempt_number = self._attempt_count + 1
        batch = self._route_planning_service.generate_and_validate_batch(
            self._scene, attempt_number, tuple(self._candidates)
        )
        if batch.attempt_number != attempt_number:
            raise DomainValidationError(
                "RoutePlanningService returned a mismatched attempt number."
            )

        self._candidates.extend(batch.candidates)
        self._validation_results.extend(batch.validation_results)
        self._attempt_count = attempt_number
        if not batch.candidates and self._first_empty_batch_attempt is None:
            self._first_empty_batch_attempt = attempt_number
        return batch

    def snapshot(self) -> PlanningSnapshot:
        """Return immutable accumulated evidence without triggering selection."""
        return PlanningSnapshot(
            self._scene,
            tuple(self._candidates),
            tuple(self._validation_results),
            self._attempt_count,
            self._first_empty_batch_attempt,
        )

    def finish(self) -> NavigationResult:
        """Select from all completed evidence once and return the final result."""
        from application.navigation_orchestrator import NavigationResult

        if self._navigation_result is not None:
            return self._navigation_result
        if self._selection_attempted:
            raise DomainValidationError(
                "Route selection already failed for this planning session."
            )
        if self._attempt_count == 0:
            raise DomainValidationError(
                "At least one completed planning attempt is required before selection."
            )

        self._selection_attempted = True
        candidates = tuple(self._candidates)
        validation_results = tuple(self._validation_results)
        selection_result: RouteSelectionResult = self._route_selector.select(
            self._scene, candidates, validation_results
        )
        self._navigation_result = NavigationResult(
            candidates,
            validation_results,
            selection_result,
            self._attempt_count,
            self._first_empty_batch_attempt,
        )
        return self._navigation_result
