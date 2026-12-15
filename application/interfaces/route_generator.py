"""Abstraction for deterministic route-candidate generation."""

from collections.abc import Sequence
from typing import Protocol

from domain.models.route_candidate import RouteCandidate
from domain.models.scene import Scene


class RouteGenerator(Protocol):
    """Contract for proposing routes without asserting their validity."""

    def generate(
        self,
        scene: Scene,
        attempt_number: int,
        previously_generated: Sequence[RouteCandidate],
    ) -> Sequence[RouteCandidate]:
        """Return new candidate routes for a one-based planning attempt."""
        ...
