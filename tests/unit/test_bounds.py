import pytest
from dataclasses import FrozenInstanceError

from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.point import Point


@pytest.fixture
def bounds() -> Bounds:
    return Bounds(Point(0, 0, 0), Point(10, 10, 10))


def test_contains_interior_point(bounds: Bounds) -> None:
    assert bounds.contains(Point(5, 5, 5))


def test_contains_includes_boundary(bounds: Bounds) -> None:
    assert bounds.contains(Point(0, 10, 5))


def test_excludes_outside_point(bounds: Bounds) -> None:
    assert not bounds.contains(Point(10.01, 5, 5))


def test_rejects_minimum_greater_than_maximum() -> None:
    with pytest.raises(DomainValidationError, match="minimum x"):
        Bounds(Point(2, 0, 0), Point(1, 10, 10))


def test_bounds_is_immutable(bounds: Bounds) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(bounds, "min_point", Point(-1, 0, 0))
