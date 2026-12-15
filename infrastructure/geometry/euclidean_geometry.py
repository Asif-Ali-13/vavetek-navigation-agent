"""Euclidean geometry implementation for points, AABBs and routes."""

from collections.abc import Sequence
import math

from domain.exceptions import DomainValidationError
from domain.models.obstacle import Obstacle
from domain.models.point import Point

_AXES = ("x", "y", "z")


class EuclideanGeometry:
    """Compute Euclidean distances for three-dimensional navigation geometry."""

    def distance(self, first: Point, second: Point) -> float:
        """Return the 3D Euclidean distance between two points."""
        self._validate_points(first, second)
        first_coordinates = (first.x, first.y, first.z)
        second_coordinates = (second.x, second.y, second.z)
        scale = max(
            abs(coordinate)
            for coordinate in (*first_coordinates, *second_coordinates)
        )
        if scale == 0.0:
            return 0.0
        normalized_distance = math.dist(
            tuple(coordinate / scale for coordinate in first_coordinates),
            tuple(coordinate / scale for coordinate in second_coordinates),
        )
        return self._rescale_distance(normalized_distance, scale)

    def point_to_aabb_distance(self, point: Point, obstacle: Obstacle) -> float:
        """Return zero inside the box, otherwise the Euclidean distance to it."""
        self._validate_point_and_obstacle(point, obstacle)
        coordinates = tuple(getattr(point, axis) for axis in _AXES)
        minimums = tuple(getattr(obstacle.min_point, axis) for axis in _AXES)
        maximums = tuple(getattr(obstacle.max_point, axis) for axis in _AXES)
        scale = max(abs(value) for value in (*coordinates, *minimums, *maximums))
        if scale == 0.0:
            return 0.0
        normalized_coordinates = tuple(value / scale for value in coordinates)
        normalized_minimums = tuple(value / scale for value in minimums)
        normalized_maximums = tuple(value / scale for value in maximums)
        normalized_distance = self._normalized_point_to_aabb_distance(
            normalized_coordinates, normalized_minimums, normalized_maximums
        )
        return self._rescale_distance(normalized_distance, scale)

    def segment_to_aabb_distance(
        self, start: Point, end: Point, obstacle: Obstacle
    ) -> float:
        """Return the exact segment-to-AABB minimum distance.

        Face-crossing parameters partition the segment into intervals where the
        set of coordinates outside the box is fixed. On each interval the
        squared distance is a convex quadratic, so its stationary point and
        both interval endpoints contain the minimum. Coordinates are scaled
        before subtraction to avoid overflow for finite extreme inputs. A
        distance larger than the largest representable float raises
        DomainValidationError; results remain subject to normal float rounding.
        """
        self._validate_point_and_obstacle(start, obstacle)
        self._validate_points(end, start)
        start_coordinates = tuple(getattr(start, axis) for axis in _AXES)
        end_coordinates = tuple(getattr(end, axis) for axis in _AXES)
        minimums = tuple(getattr(obstacle.min_point, axis) for axis in _AXES)
        maximums = tuple(getattr(obstacle.max_point, axis) for axis in _AXES)
        scale = max(
            abs(value)
            for value in (
                *start_coordinates,
                *end_coordinates,
                *minimums,
                *maximums,
            )
        )
        if scale == 0.0:
            return 0.0

        start_values = tuple(value / scale for value in start_coordinates)
        end_values = tuple(value / scale for value in end_coordinates)
        lower_values = tuple(value / scale for value in minimums)
        upper_values = tuple(value / scale for value in maximums)
        deltas = tuple(
            end_value - start_value
            for start_value, end_value in zip(start_values, end_values)
        )
        breakpoints = {0.0, 1.0}

        for origin, endpoint, delta, minimum, maximum in zip(
            start_values, end_values, deltas, lower_values, upper_values
        ):
            for face in (minimum, maximum):
                if min(origin, endpoint) < face < max(origin, endpoint):
                    breakpoints.add((face - origin) / delta)

        ordered = sorted(breakpoints)
        candidate_parameters = set(ordered)
        for left, right in zip(ordered, ordered[1:]):
            midpoint = (left + right) / 2.0
            outside_terms: list[tuple[float, float]] = []

            for index, delta in enumerate(deltas):
                coordinate = start_values[index] + midpoint * delta
                minimum = lower_values[index]
                maximum = upper_values[index]
                if coordinate < minimum:
                    face = minimum
                elif coordinate > maximum:
                    face = maximum
                else:
                    continue
                offset_at_left = start_values[index] + left * delta - face
                outside_terms.append((delta, offset_at_left))

            if outside_terms:
                coefficient_scale = max(
                    max(abs(delta), abs(offset)) for delta, offset in outside_terms
                )
                if coefficient_scale > 0.0:
                    quadratic_coefficient = math.fsum(
                        (delta / coefficient_scale) ** 2
                        for delta, _ in outside_terms
                    )
                    linear_coefficient = math.fsum(
                        (delta / coefficient_scale) * (offset / coefficient_scale)
                        for delta, offset in outside_terms
                    )
                    if quadratic_coefficient > 0.0:
                        interval_width = right - left
                        derivative_at_right = (
                            linear_coefficient
                            + quadratic_coefficient * interval_width
                        )
                        if linear_coefficient < 0.0 < derivative_at_right:
                            offset_to_stationary = (
                                -linear_coefficient / quadratic_coefficient
                            )
                            candidate_parameters.add(left + offset_to_stationary)

        normalized_distance = min(
            self._normalized_point_to_aabb_distance(
                tuple(origin + parameter * delta for origin, delta in zip(start_values, deltas)),
                lower_values,
                upper_values,
            )
            for parameter in candidate_parameters
        )
        return self._rescale_distance(normalized_distance, scale)

    def polyline_to_obstacle_distance(
        self, waypoints: Sequence[Point], obstacle: Obstacle
    ) -> float:
        """Return minimum distance over segments; require at least two points."""
        validated_waypoints = self._validate_waypoint_sequence(waypoints)
        if len(validated_waypoints) < 2:
            raise DomainValidationError("A polyline must contain at least two waypoints.")
        return min(
            self.segment_to_aabb_distance(start, end, obstacle)
            for start, end in zip(validated_waypoints, validated_waypoints[1:])
        )

    def route_length(self, waypoints: Sequence[Point]) -> float:
        """Return total route length; empty and single-point routes have length zero."""
        validated_waypoints = self._validate_waypoint_sequence(waypoints)
        try:
            length = math.fsum(
                self.distance(start, end)
                for start, end in zip(validated_waypoints, validated_waypoints[1:])
            )
        except OverflowError as exc:
            raise DomainValidationError(
                "Route length exceeds the finite floating-point range."
            ) from exc
        if not math.isfinite(length):
            raise DomainValidationError(
                "Route length exceeds the finite floating-point range."
            )
        return length

    @staticmethod
    def _normalized_point_to_aabb_distance(
        point: tuple[float, ...],
        minimums: tuple[float, ...],
        maximums: tuple[float, ...],
    ) -> float:
        gaps = tuple(
            max(minimum - coordinate, 0.0, coordinate - maximum)
            for coordinate, minimum, maximum in zip(point, minimums, maximums)
        )
        return math.hypot(*gaps)

    @staticmethod
    def _rescale_distance(distance: float, scale: float) -> float:
        result = distance * scale
        if not math.isfinite(result):
            raise DomainValidationError(
                "Distance exceeds the finite floating-point range."
            )
        return result

    @staticmethod
    def _validate_points(*points: Point) -> None:
        if any(not isinstance(point, Point) for point in points):
            raise DomainValidationError("Geometry operations require Point instances.")

    @classmethod
    def _validate_point_and_obstacle(cls, point: Point, obstacle: Obstacle) -> None:
        cls._validate_points(point)
        if not isinstance(obstacle, Obstacle):
            raise DomainValidationError("Geometry operations require an Obstacle instance.")

    @classmethod
    def _validate_waypoint_sequence(
        cls, waypoints: Sequence[Point]
    ) -> tuple[Point, ...]:
        if isinstance(waypoints, (str, bytes, bytearray)) or not isinstance(
            waypoints, Sequence
        ):
            raise DomainValidationError("Waypoints must be a sequence of Point instances.")
        validated_waypoints = tuple(waypoints)
        if any(not isinstance(point, Point) for point in validated_waypoints):
            raise DomainValidationError(
                "Waypoints must be a sequence of Point instances."
            )
        return validated_waypoints
