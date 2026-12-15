import pytest
from dataclasses import FrozenInstanceError

from domain.exceptions import DomainValidationError
from domain.models.obstacle import Obstacle
from domain.models.point import Point


@pytest.fixture
def obstacle() -> Obstacle:
    return Obstacle("box-1", Point(1, 2, 3), Point(4, 5, 6))


def test_contains_interior_point(obstacle: Obstacle) -> None:
    assert obstacle.contains(Point(2, 3, 4))


def test_contains_surface_point(obstacle: Obstacle) -> None:
    assert obstacle.contains(Point(1, 3, 4))


def test_excludes_outside_point(obstacle: Obstacle) -> None:
    assert not obstacle.contains(Point(0.9, 3, 4))


def test_preserves_obstacle_identifier(obstacle: Obstacle) -> None:
    assert obstacle.obstacle_id == "box-1"


def test_rejects_invalid_obstacle_dimensions() -> None:
    with pytest.raises(DomainValidationError, match="minimum y"):
        Obstacle("bad", Point(0, 2, 0), Point(1, 1, 1))


def test_obstacle_is_immutable(obstacle: Obstacle) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(obstacle, "obstacle_id", "changed")
