import json
from pathlib import Path
from typing import Any

import pytest

from domain.exceptions import SceneParsingError
from domain.models.scene import Scene
from infrastructure.parsers.scene_parser import SceneParser

DATASET_DIR = Path(__file__).parents[2] / "datasets"


@pytest.mark.parametrize("filename", ["case_a.json", "case_b.json", "case_c.json"])
def test_parses_public_datasets(filename: str) -> None:
    scene = SceneParser().parse_file(DATASET_DIR / filename)

    assert isinstance(scene, Scene)
    assert scene.id == filename[5].upper()
    assert scene.start.to_json_array() == [1.0, 5.0, 2.0]


def _case_a_data() -> dict[str, Any]:
    return json.loads((DATASET_DIR / "case_a.json").read_text(encoding="utf-8"))


def test_rejects_missing_required_field() -> None:
    data = _case_a_data()
    del data["goal"]

    with pytest.raises(SceneParsingError, match="goal"):
        SceneParser().parse(data)


def test_rejects_malformed_json_file(tmp_path: Path) -> None:
    file_path = tmp_path / "broken.json"
    file_path.write_text('{"id":', encoding="utf-8")

    with pytest.raises(SceneParsingError, match="malformed JSON"):
        SceneParser().parse_file(file_path)


def test_rejects_incorrect_coordinate_dimensions() -> None:
    data = _case_a_data()
    data["start"] = [1, 2]

    with pytest.raises(SceneParsingError, match="exactly 3"):
        SceneParser().parse(data)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "not-a-number", True])
def test_rejects_invalid_numeric_values(value: object) -> None:
    data = _case_a_data()
    data["max_distance"] = value

    with pytest.raises(SceneParsingError):
        SceneParser().parse(data)


def test_rejects_non_finite_coordinate() -> None:
    data = _case_a_data()
    data["start"] = [float("nan"), 5, 2]

    with pytest.raises(SceneParsingError, match="finite"):
        SceneParser().parse(data)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 10**400],
    ids=["nan", "positive-infinity", "negative-infinity", "huge-integer"],
)
def test_rejects_non_finite_and_unrepresentable_numeric_fields(value: object) -> None:
    data = _case_a_data()
    data["max_altitude"] = value

    with pytest.raises(SceneParsingError, match="max_altitude.*finite"):
        SceneParser().parse(data)


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_distance", 0), ("clearance", -0.1)],
)
def test_rejects_out_of_range_constraints(field: str, value: float) -> None:
    data = _case_a_data()
    data[field] = value

    with pytest.raises(SceneParsingError, match=field):
        SceneParser().parse(data)


def test_rejects_invalid_preference() -> None:
    data = _case_a_data()
    data["preference"] = "fastest"

    with pytest.raises(SceneParsingError, match="preference"):
        SceneParser().parse(data)


def test_rejects_duplicate_obstacle_ids() -> None:
    data = _case_a_data()
    data["obstacles"].append(dict(data["obstacles"][0]))

    with pytest.raises(SceneParsingError, match="unique"):
        SceneParser().parse(data)


def test_rejects_scene_start_outside_bounds() -> None:
    data = _case_a_data()
    data["start"] = [-1, 5, 2]

    with pytest.raises(SceneParsingError, match="start"):
        SceneParser().parse(data)
