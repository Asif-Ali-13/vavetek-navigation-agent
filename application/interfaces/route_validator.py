"""Abstraction for deterministic route validation."""

from typing import Protocol

from domain.models.route_candidate import RouteCandidate
from domain.models.route_validation_result import RouteValidationResult
from domain.models.scene import Scene


class RouteValidator(Protocol):
    """Contract for validating a route candidate against a scene."""

    def validate(
        self, scene: Scene, candidate: RouteCandidate
    ) -> RouteValidationResult:
        """Return validation checks and deterministic route metrics."""
        ...
