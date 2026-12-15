import math
from dataclasses import FrozenInstanceError

import pytest

from domain.exceptions import DomainValidationError
from domain.models.point import Point


def test_point_accepts_finite_positive_and_negative_coordinates() -> None:
    assert Point(1, -2, 3.5) == Point(1.0, -2.0, 3.5)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True])
def test_point_rejects_non_finite_or_non_numeric_coordinates(value: object) -> None:
    with pytest.raises(DomainValidationError):
        Point(value, 0, 0)  # type: ignore[arg-type]


@pytest.mark.parametrize("values", [[1, 2], [1, 2, 3, 4], "123"])
def test_point_from_json_array_rejects_invalid_dimensions(values: object) -> None:
    with pytest.raises(DomainValidationError):
        Point.from_json_array(values)  # type: ignore[arg-type]


def test_point_json_array_round_trip() -> None:
    point = Point.from_json_array([1.0, -2.0, 3.0])

    assert point.to_json_array() == [1.0, -2.0, 3.0]


def test_point_is_immutable() -> None:
    point = Point(1, 2, 3)

    with pytest.raises(FrozenInstanceError):
        setattr(point, "x", 4)
