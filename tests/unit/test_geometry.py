import math

import pytest

from domain.exceptions import DomainValidationError
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from infrastructure.geometry.euclidean_geometry import EuclideanGeometry


@pytest.fixture
def geometry() -> EuclideanGeometry:
    return EuclideanGeometry()


@pytest.fixture
def box() -> Obstacle:
    return Obstacle("box", Point(0, 0, 0), Point(2, 2, 2))


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (Point(0, 0, 0), Point(3, 0, 0), 3),
        (Point(0, 0, 0), Point(0, 0, 4), 4),
        (Point(0, 0, 0), Point(1, 2, 2), 3),
        (Point(1, 1, 1), Point(1, 1, 1), 0),
    ],
)
def test_euclidean_distance(
    geometry: EuclideanGeometry, first: Point, second: Point, expected: float
) -> None:
    assert geometry.distance(first, second) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("point", "expected"),
    [
        (Point(1, 1, 1), 0),
        (Point(2, 1, 1), 0),
        (Point(4, 1, 1), 2),
        (Point(3, 4, 2), math.sqrt(5)),
    ],
)
def test_point_to_aabb_distance(
    geometry: EuclideanGeometry, box: Obstacle, point: Point, expected: float
) -> None:
    assert geometry.point_to_aabb_distance(point, box) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (Point(-1, 1, 1), Point(3, 1, 1), 0),  # passes through
        (Point(-1, 3, 1), Point(3, 3, 1), 1),  # parallel above one face
        (Point(-1, 3, 3), Point(3, 3, 3), math.sqrt(2)),  # parallel above an edge
        (Point(-1, 1, 1), Point(1, -1, 1), 0),  # tangent at a corner
        (Point(-1, 3, 1), Point(3, -1, 1), 0),  # closest point is interior
        (Point(1, 1, 1), Point(1, 1, 1), 0),  # degenerate inside
        (Point(4, 1, 1), Point(4, 1, 1), 2),  # degenerate outside
        (Point(-1, 1, 1), Point(1, 1, 1), 0),  # ends inside
        (Point(1, 1, 1), Point(3, 1, 1), 0),  # starts inside
        (Point(-1, 4, 1), Point(3, 4, 1), 2),  # stationary minimum between endpoints
    ],
)
def test_segment_to_aabb_distance(
    geometry: EuclideanGeometry,
    box: Obstacle,
    start: Point,
    end: Point,
    expected: float,
) -> None:
    assert geometry.segment_to_aabb_distance(start, end, box) == pytest.approx(expected)


def test_segment_distance_is_not_based_only_on_endpoint_distances(
    geometry: EuclideanGeometry, box: Obstacle
) -> None:
    start = Point(-1, 3, 1)
    end = Point(3, 3, 1)

    assert geometry.point_to_aabb_distance(start, box) == pytest.approx(math.sqrt(2))
    assert geometry.point_to_aabb_distance(end, box) == pytest.approx(math.sqrt(2))
    assert geometry.segment_to_aabb_distance(start, end, box) == 1


def test_segment_crossing_aabb_with_extreme_finite_endpoints(
    geometry: EuclideanGeometry, box: Obstacle
) -> None:
    assert geometry.segment_to_aabb_distance(
        Point(-1e308, 1, 1), Point(1e308, 1, 1), box
    ) == 0


def test_unrepresentable_extreme_distance_raises_domain_error(
    geometry: EuclideanGeometry, box: Obstacle
) -> None:
    with pytest.raises(DomainValidationError, match="finite floating-point range"):
        geometry.distance(Point(-1e308, 0, 0), Point(1e308, 0, 0))

    with pytest.raises(DomainValidationError, match="finite floating-point range"):
        geometry.point_to_aabb_distance(Point(1.7e308, 1.7e308, 1), box)

    with pytest.raises(DomainValidationError, match="finite floating-point range"):
        geometry.segment_to_aabb_distance(
            Point(1.7e308, 1.7e308, 1),
            Point(1.7e308, 1.7e308, 2),
            box,
        )


def test_polyline_distance_uses_every_segment(
    geometry: EuclideanGeometry, box: Obstacle
) -> None:
    route = [Point(-1, 4, 1), Point(-1, 1, 1), Point(3, 1, 1)]

    assert geometry.polyline_to_obstacle_distance(route, box) == 0


def test_polyline_clearance_can_be_compared_across_multiple_obstacles(
    geometry: EuclideanGeometry,
) -> None:
    route = [Point(-1, 4, 1), Point(3, 4, 1)]
    obstacles = [
        Obstacle("lower", Point(0, 0, 0), Point(2, 2, 2)),
        Obstacle("upper", Point(0, 5, 0), Point(2, 7, 2)),
    ]

    distances = [
        geometry.polyline_to_obstacle_distance(route, obstacle)
        for obstacle in obstacles
    ]

    assert distances == pytest.approx([2, 1])
    assert min(distances) == pytest.approx(1)


def test_polyline_distance_rejects_fewer_than_two_waypoints(
    geometry: EuclideanGeometry, box: Obstacle
) -> None:
    with pytest.raises(DomainValidationError, match="at least two"):
        geometry.polyline_to_obstacle_distance([Point(0, 0, 0)], box)

    with pytest.raises(DomainValidationError, match="at least two"):
        geometry.polyline_to_obstacle_distance([], box)


def test_polyline_distance_rejects_iterators_without_consuming_them(
    geometry: EuclideanGeometry, box: Obstacle
) -> None:
    waypoints = iter([Point(0, 0, 0), Point(1, 1, 1)])

    with pytest.raises(DomainValidationError, match="sequence"):
        geometry.polyline_to_obstacle_distance(waypoints, box)  # type: ignore[arg-type]

    assert next(waypoints) == Point(0, 0, 0)

def test_route_length_for_two_waypoints(geometry: EuclideanGeometry) -> None:
    assert geometry.route_length([Point(0, 0, 0), Point(3, 4, 0)]) == 5


def test_route_length_for_multiple_segments(geometry: EuclideanGeometry) -> None:
    route = [Point(0, 0, 0), Point(3, 4, 0), Point(3, 4, 12)]

    assert geometry.route_length(route) == 17


def test_route_length_counts_identical_consecutive_waypoints_as_zero(
    geometry: EuclideanGeometry,
) -> None:
    route = [Point(0, 0, 0), Point(0, 0, 0), Point(0, 0, 2)]

    assert geometry.route_length(route) == 2


@pytest.mark.parametrize("waypoints", [[], [Point(1, 2, 3)]])
def test_route_length_is_zero_for_empty_or_single_waypoint(
    geometry: EuclideanGeometry, waypoints: list[Point]
) -> None:
    assert geometry.route_length(waypoints) == 0


def test_route_length_rejects_iterators_without_consuming_them(
    geometry: EuclideanGeometry,
) -> None:
    waypoints = iter([Point(0, 0, 0), Point(1, 1, 1)])

    with pytest.raises(DomainValidationError, match="sequence"):
        geometry.route_length(waypoints)  # type: ignore[arg-type]

    assert next(waypoints) == Point(0, 0, 0)


def test_route_length_overflow_raises_domain_error(
    geometry: EuclideanGeometry,
) -> None:
    route = [
        Point(0, 0, 0),
        Point(1e308, 0, 0),
        Point(0, 0, 0),
    ]

    with pytest.raises(DomainValidationError, match="finite floating-point range"):
        geometry.route_length(route)
