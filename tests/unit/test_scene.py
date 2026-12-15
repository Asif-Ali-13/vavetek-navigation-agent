from dataclasses import FrozenInstanceError

import pytest

from domain.exceptions import DomainValidationError
from domain.models.bounds import Bounds
from domain.models.obstacle import Obstacle
from domain.models.point import Point
from domain.models.scene import Scene


def _scene(obstacles: list[Obstacle] | tuple[Obstacle, ...]) -> Scene:
    return Scene(
        id="scene",
        bounds=Bounds(Point(0, 0, 0), Point(10, 10, 10)),
        start=Point(1, 1, 1),
        goal=Point(9, 9, 9),
        max_altitude=10,
        max_distance=100,
        clearance=0.5,
        obstacles=obstacles,  # type: ignore[arg-type]
        preference="shortest",
    )


def test_scene_is_immutable() -> None:
    scene = _scene(())

    with pytest.raises(FrozenInstanceError):
        setattr(scene, "id", "changed")


def test_scene_converts_obstacle_list_to_immutable_tuple() -> None:
    obstacle = Obstacle("box", Point(2, 2, 2), Point(3, 3, 3))
    obstacles = [obstacle]
    scene = _scene(obstacles)

    obstacles.clear()

    assert scene.obstacles == (obstacle,)
    assert isinstance(scene.obstacles, tuple)


def test_scene_rejects_duplicate_obstacle_ids() -> None:
    first = Obstacle("same-id", Point(1, 1, 1), Point(2, 2, 2))
    second = Obstacle("same-id", Point(3, 3, 3), Point(4, 4, 4))

    with pytest.raises(DomainValidationError, match="unique"):
        _scene([first, second])
