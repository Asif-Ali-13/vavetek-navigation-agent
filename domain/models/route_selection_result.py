"""Immutable result models for deterministic route selection."""

from collections.abc import Sequence
from dataclasses import dataclass

from domain.exceptions import DomainValidationError
from domain.models.route_candidate import RouteCandidate
from domain.models.route_validation_result import RouteValidationResult


@dataclass(frozen=True, slots=True)
class RankedRoute:
    """One selected candidate and its validation evidence at a one-based rank."""

    rank: int
    candidate: RouteCandidate
    validation: RouteValidationResult

    def __post_init__(self) -> None:
        """Ensure the rank and validation evidence belong to the candidate."""
        if (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or self.rank < 1
        ):
            raise DomainValidationError("Route rank must be a positive integer.")
        if not isinstance(self.candidate, RouteCandidate):
            raise DomainValidationError("Ranked route requires a RouteCandidate.")
        if not isinstance(self.validation, RouteValidationResult):
            raise DomainValidationError(
                "Ranked route requires a RouteValidationResult."
            )
        if self.candidate.candidate_id != self.validation.candidate_id:
            raise DomainValidationError(
                "Candidate and validation result identifiers must match."
            )
        if not self.validation.is_valid:
            raise DomainValidationError("An invalid candidate cannot be selected.")


@dataclass(frozen=True, slots=True)
class RouteSelectionResult:
    """Ranked routes and a concise explanation when fewer than three were found."""

    selected_routes: tuple[RankedRoute, ...]
    valid_candidate_count: int
    selection_reason: str | None

    def __post_init__(self) -> None:
        """Retain selected routes immutably and validate result consistency."""
        if isinstance(self.selected_routes, (str, bytes, bytearray)) or not isinstance(
            self.selected_routes, Sequence
        ):
            raise DomainValidationError("Selected routes must be a sequence.")
        routes = tuple(self.selected_routes)
        if any(not isinstance(route, RankedRoute) for route in routes):
            raise DomainValidationError(
                "Selected routes must contain RankedRoute instances."
            )
        if len(routes) > 3:
            raise DomainValidationError("At most three routes may be selected.")
        if tuple(route.rank for route in routes) != tuple(range(1, len(routes) + 1)):
            raise DomainValidationError("Selected route ranks must be consecutive.")
        candidate_ids = tuple(route.candidate.candidate_id for route in routes)
        if len(set(candidate_ids)) != len(candidate_ids):
            raise DomainValidationError("A candidate cannot be selected more than once.")
        if (
            isinstance(self.valid_candidate_count, bool)
            or not isinstance(self.valid_candidate_count, int)
            or self.valid_candidate_count < len(routes)
        ):
            raise DomainValidationError(
                "valid_candidate_count must be an integer at least as large as "
                "the selected route count."
            )
        if len(routes) < 3 and (
            not isinstance(self.selection_reason, str)
            or not self.selection_reason.strip()
        ):
            raise DomainValidationError(
                "A selection reason is required when fewer than three routes are selected."
            )
        if len(routes) == 3 and self.selection_reason is not None:
            raise DomainValidationError(
                "A selection reason is only used when fewer than three routes are selected."
            )
        object.__setattr__(self, "selected_routes", routes)
