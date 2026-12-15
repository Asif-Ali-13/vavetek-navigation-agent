"""Abstraction for deterministic selection of distinct validated routes."""

from collections.abc import Sequence
from typing import Protocol

from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RouteSelectionResult
from domain.models.route_validation_result import RouteValidationResult
from domain.models.scene import Scene


class RouteSelector(Protocol):
    """Contract for ranking and selecting geometrically distinct valid routes."""

    def select(
        self,
        scene: Scene,
        candidates: Sequence[RouteCandidate],
        validation_results: Sequence[RouteValidationResult],
    ) -> RouteSelectionResult:
        """Return at most three ranked routes from the supplied candidates."""
        ...
