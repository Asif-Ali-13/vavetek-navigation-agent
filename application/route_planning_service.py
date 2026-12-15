"""Application service for generating and validating one route batch."""

from collections.abc import Sequence
from dataclasses import dataclass

from application.interfaces.route_generator import RouteGenerator
from application.interfaces.route_validator import RouteValidator
from domain.exceptions import DomainValidationError
from domain.models.route_candidate import RouteCandidate
from domain.models.route_validation_result import RouteValidationResult
from domain.models.scene import Scene


@dataclass(frozen=True, slots=True)
class RouteGenerationBatchResult:
    """Immutable candidates and matching validation results from one attempt."""

    candidates: tuple[RouteCandidate, ...]
    validation_results: tuple[RouteValidationResult, ...]
    attempt_number: int

    def __post_init__(self) -> None:
        """Enforce immutable ordered results and candidate-ID correspondence."""
        for field_name in ("candidates", "validation_results"):
            values = getattr(self, field_name)
            if isinstance(values, (str, bytes, bytearray)) or not isinstance(
                values, Sequence
            ):
                raise DomainValidationError(f"{field_name} must be a sequence.")
            object.__setattr__(self, field_name, tuple(values))

        if (
            isinstance(self.attempt_number, bool)
            or not isinstance(self.attempt_number, int)
            or self.attempt_number < 1
        ):
            raise DomainValidationError("attempt_number must be a positive integer.")
        if any(not isinstance(candidate, RouteCandidate) for candidate in self.candidates):
            raise DomainValidationError(
                "candidates must contain only RouteCandidate instances."
            )
        if any(
            not isinstance(result, RouteValidationResult)
            for result in self.validation_results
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


class RoutePlanningService:
    """Coordinate one route-generator call and validation of its whole batch."""

    def __init__(
        self, route_generator: RouteGenerator, route_validator: RouteValidator
    ) -> None:
        """Create the service with replaceable route generation and validation."""
        if route_generator is None:
            raise DomainValidationError("A RouteGenerator is required.")
        if route_validator is None:
            raise DomainValidationError("A RouteValidator is required.")
        self._route_generator = route_generator
        self._route_validator = route_validator

    def generate_and_validate_batch(
        self,
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> RouteGenerationBatchResult:
        """Generate once and validate every candidate without ranking or retrying."""
        if not isinstance(scene, Scene):
            raise DomainValidationError("Route planning requires a Scene.")
        if (
            isinstance(attempt_number, bool)
            or not isinstance(attempt_number, int)
            or attempt_number < 1
        ):
            raise DomainValidationError("attempt_number must be a positive integer.")
        if isinstance(previously_generated, (str, bytes, bytearray)) or not isinstance(
            previously_generated, Sequence
        ):
            raise DomainValidationError(
                "previously_generated must be a sequence of RouteCandidate instances."
            )
        if any(
            not isinstance(candidate, RouteCandidate)
            for candidate in previously_generated
        ):
            raise DomainValidationError(
                "previously_generated must contain only RouteCandidate instances."
            )

        candidates = self._route_generator.generate(
            scene, attempt_number, previously_generated
        )
        if isinstance(candidates, (str, bytes, bytearray)) or not isinstance(
            candidates, Sequence
        ):
            raise DomainValidationError(
                "RouteGenerator must return a sequence of RouteCandidate instances."
            )
        batch_candidates = tuple(candidates)
        if any(
            not isinstance(candidate, RouteCandidate)
            for candidate in batch_candidates
        ):
            raise DomainValidationError(
                "RouteGenerator must return only RouteCandidate instances."
            )

        validation_results = tuple(
            self._route_validator.validate(scene, candidate)
            for candidate in batch_candidates
        )
        return RouteGenerationBatchResult(
            batch_candidates, validation_results, attempt_number
        )
