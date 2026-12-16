"""Deterministic ranking and distinctness selection for validated candidates."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
import math

from application.interfaces.geometry_service import GeometryService
from domain.exceptions import DomainValidationError
from domain.models.point import Point
from domain.models.route_candidate import RouteCandidate
from domain.models.route_selection_result import RankedRoute, RouteSelectionResult
from domain.models.route_validation_result import RouteValidationResult
from domain.models.scene import Scene

DISTINCTNESS_THRESHOLD_M = 1.5
SAMPLE_INTERVAL_M = 0.02
_PRIMARY_TIE_TOLERANCE_M = 0.001
_MAX_SELECTED_ROUTES = 3
_NEIGHBOR_OFFSETS = tuple(product((-1, 0, 1), repeat=3))
_Cell = tuple[int, int, int]
_SpatialIndex = dict[_Cell, tuple[Point, ...]]


@dataclass(frozen=True, slots=True)
class _RankableCandidate:
    candidate: RouteCandidate
    validation: RouteValidationResult
    length_m: float
    min_clearance_m: float | None

    @property
    def waypoint_order(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(
            (point.x, point.y, point.z) for point in self.candidate.waypoints
        )


@dataclass(frozen=True, slots=True)
class _SampledRoute:
    points: tuple[Point, ...]
    spatial_index: _SpatialIndex


class GeometricRouteSelector:
    """Select up to three highest-ranked, mutually distinct valid routes.

    Routes are sampled segment-by-segment at intervals no longer than 0.02 m.
    A pair is distinct if a sample on either route is at least 1.5 m from every
    sample on the other route. Spatial buckets limit distance checks to nearby
    samples while retaining exact GeometryService distance comparisons.
    """

    def __init__(self, geometry: GeometryService) -> None:
        """Create a selector with its geometry dependency supplied by caller."""
        if geometry is None:
            raise DomainValidationError("A GeometryService is required.")
        self._geometry = geometry

    def select(
        self,
        scene: Scene,
        candidates: Sequence[RouteCandidate],
        validation_results: Sequence[RouteValidationResult],
    ) -> RouteSelectionResult:
        """Filter, rank, and select up to three distinct validated candidates."""
        self._validate_inputs(scene, candidates, validation_results)
        candidate_map, validation_map = self._index_inputs(
            candidates, validation_results
        )
        rankable = tuple(
            self._measure_candidate(scene, candidate, validation_map[candidate_id])
            for candidate_id, candidate in candidate_map.items()
            if validation_map[candidate_id].is_valid
        )
        ordered = self._rank_candidates(rankable, scene.preference)
        sampled = {
            item.candidate.candidate_id: self._sampled_route(item.candidate)
            for item in ordered
        }
        selected = self._best_distinct_set(ordered, sampled)
        ranked_routes = tuple(
            RankedRoute(
                rank=rank,
                candidate=item.candidate,
                validation=item.validation,
            )
            for rank, item in enumerate(selected, start=1)
        )
        reason = self._selection_reason(len(ranked_routes), len(rankable))
        return RouteSelectionResult(
            selected_routes=ranked_routes,
            valid_candidate_count=len(rankable),
            selection_reason=reason,
        )

    @staticmethod
    def _validate_inputs(
        scene: Scene,
        candidates: Sequence[RouteCandidate],
        validation_results: Sequence[RouteValidationResult],
    ) -> None:
        if not isinstance(scene, Scene):
            raise DomainValidationError("Route selection requires a Scene.")
        for value, name in (
            (candidates, "candidates"),
            (validation_results, "validation_results"),
        ):
            if isinstance(value, (str, bytes, bytearray)) or not isinstance(
                value, Sequence
            ):
                raise DomainValidationError(f"{name} must be a sequence.")

    @staticmethod
    def _index_inputs(
        candidates: Sequence[RouteCandidate],
        validation_results: Sequence[RouteValidationResult],
    ) -> tuple[
        dict[str, RouteCandidate],
        dict[str, RouteValidationResult],
    ]:
        candidate_map: dict[str, RouteCandidate] = {}
        for candidate in candidates:
            if not isinstance(candidate, RouteCandidate):
                raise DomainValidationError(
                    "candidates must contain RouteCandidate instances."
                )
            previous = candidate_map.get(candidate.candidate_id)
            if previous is not None and previous.waypoints != candidate.waypoints:
                raise DomainValidationError(
                    f"Candidate id '{candidate.candidate_id}' refers to multiple routes."
                )
            candidate_map.setdefault(candidate.candidate_id, candidate)

        validation_map: dict[str, RouteValidationResult] = {}
        for result in validation_results:
            if not isinstance(result, RouteValidationResult):
                raise DomainValidationError(
                    "validation_results must contain RouteValidationResult instances."
                )
            previous = validation_map.get(result.candidate_id)
            if previous is not None and previous != result:
                raise DomainValidationError(
                    f"Candidate '{result.candidate_id}' has conflicting validation results."
                )
            validation_map.setdefault(result.candidate_id, result)

        candidate_ids = set(candidate_map)
        result_ids = set(validation_map)
        if candidate_ids != result_ids:
            missing = sorted(candidate_ids - result_ids)
            unexpected = sorted(result_ids - candidate_ids)
            details = []
            if missing:
                details.append(f"missing results for {', '.join(missing)}")
            if unexpected:
                details.append(f"results without candidates for {', '.join(unexpected)}")
            raise DomainValidationError(
                "Candidate and validation-result ids must match: "
                + "; ".join(details)
                + "."
            )
        return candidate_map, validation_map

    def _measure_candidate(
        self,
        scene: Scene,
        candidate: RouteCandidate,
        validation: RouteValidationResult,
    ) -> _RankableCandidate:
        length = self._geometry.route_length(candidate.waypoints)
        clearance = self._minimum_clearance(scene, candidate.waypoints)
        return _RankableCandidate(candidate, validation, length, clearance)

    def _minimum_clearance(
        self, scene: Scene, waypoints: Sequence[Point]
    ) -> float | None:
        if not scene.obstacles:
            return None
        return min(
            self._geometry.polyline_to_obstacle_distance(waypoints, obstacle)
            for obstacle in scene.obstacles
        )

    @classmethod
    def _rank_candidates(
        cls,
        candidates: Sequence[_RankableCandidate],
        preference: str,
    ) -> tuple[_RankableCandidate, ...]:
        """Rank by assignment metrics using anchored, non-overlapping tie groups.

        Each group is anchored to its best remaining primary value, so a chain
        of overlapping near-ties cannot make the tolerance comparison
        non-transitive. The 0.001 m boundary is inclusive.
        """
        if preference == "clearance" and any(
            candidate.min_clearance_m is not None for candidate in candidates
        ):
            ordered = sorted(
                candidates,
                key=lambda candidate: (
                    candidate.min_clearance_m is None,
                    -candidate.min_clearance_m
                    if candidate.min_clearance_m is not None
                    else 0.0,
                    candidate.candidate.candidate_id,
                ),
            )
            primary = "clearance"
        else:
            # With no defined obstacle clearance, clearance preference falls
            # back to route length without assigning a synthetic clearance.
            ordered = sorted(
                candidates,
                key=lambda candidate: (
                    candidate.length_m,
                    candidate.candidate.candidate_id,
                ),
            )
            primary = "length"

        if preference == "clearance":
            secondary = "length" if primary == "clearance" else None
        else:
            secondary = "clearance"
        ranked: list[_RankableCandidate] = []
        remaining = list(ordered)
        while remaining:
            anchor_value = cls._primary_value(remaining[0], primary)
            group_size = 1
            while group_size < len(remaining):
                value = cls._primary_value(remaining[group_size], primary)
                if anchor_value is None:
                    if value is not None:
                        break
                elif (
                    value is None
                    or abs(anchor_value - value) > _PRIMARY_TIE_TOLERANCE_M
                ):
                    break
                group_size += 1
            group = remaining[:group_size]
            del remaining[:group_size]
            ranked.extend(
                sorted(
                    group,
                    key=lambda candidate: cls._secondary_sort_key(
                        candidate, secondary
                    ),
                )
            )
        return tuple(ranked)

    @staticmethod
    def _primary_value(candidate: _RankableCandidate, primary: str) -> float | None:
        return (
            candidate.length_m
            if primary == "length"
            else candidate.min_clearance_m
        )

    @staticmethod
    def _secondary_sort_key(
        candidate: _RankableCandidate,
        secondary: str | None,
    ) -> tuple[bool, float, int, tuple[tuple[float, float, float], ...], str]:
        """Apply specified secondary keys; candidate ID is only the final fallback."""
        if secondary == "clearance":
            value = candidate.min_clearance_m
            secondary_missing = value is None
            secondary_value = -value if value is not None else 0.0
        elif secondary == "length":
            secondary_missing = False
            secondary_value = candidate.length_m
        else:
            secondary_missing = False
            secondary_value = 0.0
        return (
            secondary_missing,
            secondary_value,
            len(candidate.candidate.waypoints),
            candidate.waypoint_order,
            candidate.candidate.candidate_id,
        )

    def _sampled_route(self, candidate: RouteCandidate) -> _SampledRoute:
        points = self._sample_route(candidate)
        return _SampledRoute(points, self._build_spatial_index(points))

    def _sample_route(self, candidate: RouteCandidate) -> tuple[Point, ...]:
        """Sample every segment, including endpoints and each segment boundary."""
        waypoints = candidate.waypoints
        samples = [waypoints[0]]
        for start, end in zip(waypoints, waypoints[1:]):
            segment_length = self._geometry.distance(start, end)
            interval_count = max(
                1, math.ceil(segment_length / SAMPLE_INTERVAL_M)
            )
            for step in range(1, interval_count + 1):
                if step == interval_count:
                    point = end
                else:
                    fraction = step / interval_count
                    point = Point(
                        (1 - fraction) * start.x + fraction * end.x,
                        (1 - fraction) * start.y + fraction * end.y,
                        (1 - fraction) * start.z + fraction * end.z,
                    )
                if point != samples[-1]:
                    samples.append(point)
        return tuple(samples)

    @staticmethod
    def _build_spatial_index(points: Sequence[Point]) -> _SpatialIndex:
        buckets: dict[_Cell, list[Point]] = defaultdict(list)
        for point in points:
            buckets[GeometricRouteSelector._cell(point)].append(point)
        return {cell: tuple(bucket) for cell, bucket in buckets.items()}

    @staticmethod
    def _cell(point: Point) -> _Cell:
        return (
            math.floor(point.x / DISTINCTNESS_THRESHOLD_M),
            math.floor(point.y / DISTINCTNESS_THRESHOLD_M),
            math.floor(point.z / DISTINCTNESS_THRESHOLD_M),
        )

    def _routes_are_distinct(
        self, first: _SampledRoute, second: _SampledRoute
    ) -> bool:
        """Apply the isolated-sample rule in both route directions."""
        first_has_isolated_sample = self._has_isolated_sample(
            first.points, second.spatial_index
        )
        second_has_isolated_sample = self._has_isolated_sample(
            second.points, first.spatial_index
        )
        return first_has_isolated_sample or second_has_isolated_sample

    def _has_isolated_sample(
        self, points: Sequence[Point], other_index: _SpatialIndex
    ) -> bool:
        for point in points:
            cell = self._cell(point)
            has_nearby_sample = False
            for offset in _NEIGHBOR_OFFSETS:
                neighbor_cell: _Cell = (
                    cell[0] + offset[0],
                    cell[1] + offset[1],
                    cell[2] + offset[2],
                )
                for other in other_index.get(neighbor_cell, ()):
                    if (
                        self._geometry.distance(point, other)
                        < DISTINCTNESS_THRESHOLD_M
                    ):
                        has_nearby_sample = True
                        break
                if has_nearby_sample:
                    break
            if not has_nearby_sample:
                return True
        return False

    def _best_distinct_set(
        self,
        ranked: Sequence[_RankableCandidate],
        sampled: dict[str, _SampledRoute],
    ) -> tuple[_RankableCandidate, ...]:
        """Choose the best-ranked compatible set, maximizing size up to three."""
        distinct_cache: dict[tuple[int, int], bool] = {}

        def are_distinct(first: int, second: int) -> bool:
            key = (first, second)
            if key not in distinct_cache:
                first_id = ranked[first].candidate.candidate_id
                second_id = ranked[second].candidate.candidate_id
                distinct_cache[key] = self._routes_are_distinct(
                    sampled[first_id], sampled[second_id]
                )
            return distinct_cache[key]

        best_pair: tuple[int, int] | None = None
        for first in range(len(ranked)):
            for second in range(first + 1, len(ranked)):
                if not are_distinct(first, second):
                    continue
                if best_pair is None:
                    best_pair = (first, second)
                for third in range(second + 1, len(ranked)):
                    if are_distinct(first, third) and are_distinct(second, third):
                        return ranked[first], ranked[second], ranked[third]
        if best_pair is not None:
            return ranked[best_pair[0]], ranked[best_pair[1]]
        return tuple(ranked[:1])

    @staticmethod
    def _selection_reason(selected_count: int, valid_count: int) -> str | None:
        if selected_count >= _MAX_SELECTED_ROUTES:
            return None
        if valid_count == 0:
            return "No candidates passed route validation."
        return (
            f"Only {selected_count} mutually distinct valid route(s) could be "
            f"selected from {valid_count} valid candidate(s)."
        )
