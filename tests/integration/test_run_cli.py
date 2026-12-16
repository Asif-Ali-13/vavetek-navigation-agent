"""Offline end-to-end coverage for the CLI and persistent integrations."""

import json
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import pytest

import run
from application.llm_contracts import LLMMessage, LLMRole, ToolCall
from application.result_models import ResultStatus
from infrastructure.session_store import JsonSessionStore, SessionStoreError
from infrastructure.telemetry.jsonl_event_logger import JsonlEventLogger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_A = PROJECT_ROOT / "datasets" / "case_a.json"
CASE_B = PROJECT_ROOT / "datasets" / "case_b.json"
CASE_C = PROJECT_ROOT / "datasets" / "case_c.json"


def _call(name: str, call_id: str, arguments: dict[str, object] | None = None) -> ToolCall:
    return ToolCall(call_id, name, arguments or {})


def _interpret(
    call_id: str = "interpret-1",
    constraints: dict[str, object] | None = None,
) -> ToolCall:
    arguments: dict[str, object] = {
        "goal": "Reach the scene destination.",
        "requested_route_count": 3,
    }
    if constraints is not None:
        arguments["constraints"] = constraints
    return _call("interpret_request", call_id, arguments)


def _assistant(*calls: ToolCall) -> LLMMessage:
    return LLMMessage(LLMRole.ASSISTANT, tool_calls=calls)


class ScriptedLLM:
    def __init__(
        self,
        replies: Sequence[LLMMessage | Exception],
        on_complete: Callable[[Sequence[LLMMessage]], None] | None = None,
    ) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[LLMMessage, ...]] = []
        self.on_complete = on_complete
        self.closed = False

    def complete(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[object],
    ) -> LLMMessage:
        del tools
        self.calls.append(tuple(messages))
        if self.on_complete is not None:
            self.on_complete(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self) -> None:
        self.closed = True


def _success_replies(
    constraints: dict[str, object] | None = None,
) -> list[LLMMessage]:
    return [
        _assistant(_interpret(constraints=constraints), _call("request_next_batch", "batch-1")),
        _assistant(_call("finish_planning", "finish-1")),
    ]


def _budget_replies(
    constraints: dict[str, object] | None = None,
) -> list[LLMMessage]:
    replies = [_assistant(_interpret(constraints=constraints))]
    replies.extend(
        _assistant(_call("request_next_batch", f"batch-{attempt}"))
        for attempt in range(1, 13)
    )
    return replies


def _cli_args(
    tmp_path: Path,
    *,
    scene: Path = CASE_A,
    request: str = "Find three routes.",
    output: Path | None = None,
    session: Path | None = None,
    log: Path | None = None,
) -> list[str]:
    output_path = output or tmp_path / "nested" / "result.json"
    log_path = log or tmp_path / "logs" / "events.jsonl"
    args = [
        "--scene",
        str(scene),
        "--request",
        request,
        "--out",
        str(output_path),
        "--log",
        str(log_path),
    ]
    if session is not None:
        args.extend(("--session", str(session)))
    return args


def _run_with_fake(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    llm: ScriptedLLM,
    *,
    scene: Path = CASE_A,
    request: str = "Find three routes.",
    output: Path | None = None,
    session: Path | None = None,
    log: Path | None = None,
) -> int:
    monkeypatch.chdir(tmp_path)
    return run.main(
        _cli_args(
            tmp_path,
            scene=scene,
            request=request,
            output=output,
            session=session,
            log=log,
        ),
        llm_client_factory=lambda: llm,
    )


def _read_result(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_cli_help_does_not_initialize_provider(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run.main(["--help"])

    output = capsys.readouterr().out
    assert exit_info.value.code == 0
    assert "--scene" in output
    assert "--session" in output


def test_successful_cli_writes_schema_valid_result_and_structured_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    request = "Find three routes; private-marker-do-not-log."
    llm = ScriptedLLM(_success_replies())
    output = tmp_path / "new" / "nested" / "result.json"
    log = tmp_path / "logs" / "events.jsonl"

    status = _run_with_fake(
        monkeypatch, tmp_path, llm, request=request, output=output, log=log
    )

    document = _read_result(output)
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    event_names = {event["event"] for event in events}
    assert status == 0
    assert document["status"] == "ok"
    assert len(document["routes"]) == 3
    assert {"request_started", "scene_loaded", "tool_invocation", "tool_result",
            "planning_attempt_completed", "candidate_validation",
            "final_selection_completed", "result_serialization_completed",
            "request_completed"} <= event_names
    assert any(
        event["event"] == "candidate_validation" and event["success"] is False
        for event in events
    )
    assert all(event.get("timestamp_utc", "").endswith("Z") for event in events)
    assert "private-marker-do-not-log" not in log.read_text(encoding="utf-8")
    assert llm.closed


def test_cli_writes_partial_only_after_twelve_attempts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from domain.models.point import Point
    from domain.models.route_candidate import RouteCandidate
    from infrastructure.route_generation.geometric_route_generator import (
        GeometricRouteGenerator,
    )

    candidate = RouteCandidate(
        "only-valid-route",
        (
            Point(1, 5, 2),
            Point(1, 8, 2),
            Point(9, 8, 2),
            Point(9, 5, 2),
        ),
    )
    monkeypatch.setattr(
        GeometricRouteGenerator,
        "generate",
        lambda self, scene, attempt, previously: (candidate,) if attempt == 1 else (),
    )
    output = tmp_path / "partial.json"
    log = tmp_path / "events.jsonl"

    status = _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(_budget_replies()),
        output=output,
        log=log,
    )

    document = _read_result(output)
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert status == 0
    assert document["status"] == "partial"
    assert len(document["routes"]) == 1
    assert document["attempts"] == 12
    assert document["shortfall"]["kind"] == "budget_exhausted"
    assert sum(event["event"] == "planning_attempt_started" for event in events) == 12
    assert sum(event["event"] == "planning_attempt_completed" for event in events) == 12
    assert sum(event["event"] == "planning_budget_exhausted" for event in events) == 1


def test_cli_reports_not_found_without_claiming_infeasibility(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from infrastructure.route_generation.geometric_route_generator import (
        GeometricRouteGenerator,
    )

    monkeypatch.setattr(
        GeometricRouteGenerator, "generate", lambda self, scene, attempt, previous: ()
    )
    output = tmp_path / "not-found.json"

    status = _run_with_fake(
        monkeypatch, tmp_path, ScriptedLLM(_budget_replies()), output=output
    )

    document = _read_result(output)
    assert status == 0
    assert document["status"] == "not_found"
    assert document["attempts"] == 12
    assert document["shortfall"]["kind"] == "budget_exhausted"


def test_case_c_remains_not_found_without_a_deterministic_proof(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from infrastructure.route_generation.geometric_route_generator import (
        GeometricRouteGenerator,
    )

    monkeypatch.setattr(
        GeometricRouteGenerator, "generate", lambda self, scene, attempt, previous: ()
    )
    output = tmp_path / "case-c.json"

    status = _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(_budget_replies()),
        scene=CASE_C,
        output=output,
    )

    document = _read_result(output)
    assert status == 0
    assert document["status"] == "not_found"
    assert document["shortfall"]["kind"] == "budget_exhausted"
    assert document["attempts"] == 12


def test_empty_request_writes_a_malformed_input_result_without_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "empty-request.json"

    status = run.main(
        _cli_args(tmp_path, request=" ", output=output),
        llm_client_factory=lambda: pytest.fail("provider must not be constructed"),
    )

    document = _read_result(output)
    assert status != 0
    assert document["status"] == "error"
    assert document["error"]["code"] == "MALFORMED_INPUT"


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("{not-json", "malformed JSON"),
        ('{"id":"incomplete"}', "missing required field"),
    ],
)
def test_cli_rejects_malformed_or_invalid_scene_without_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    contents: str,
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scene = tmp_path / "broken.json"
    scene.write_text(contents, encoding="utf-8")
    output = tmp_path / "result.json"
    monkeypatch.chdir(tmp_path)

    status = run.main(
        _cli_args(tmp_path, scene=scene, output=output),
        llm_client_factory=lambda: pytest.fail("provider must not be constructed"),
    )

    assert status != 0
    assert not output.exists()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("environment", "expected_error"),
    [
        ({"LLM_PROVIDER": "openai"}, "OPENAI_API_KEY"),
        (
            {
                "LLM_PROVIDER": "unsupported",
                "OPENAI_API_KEY": "not-a-real-secret",
            },
            "Unsupported LLM_PROVIDER",
        ),
    ],
)
def test_cli_reports_missing_or_invalid_provider_configuration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    environment: dict[str, str],
    expected_error: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OLLAMA_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    output = tmp_path / "result.json"

    status = run.main(_cli_args(tmp_path, output=output))

    error_output = capsys.readouterr().err
    assert status != 0
    assert not output.exists()
    assert expected_error in error_output
    assert "not-a-real-secret" not in error_output


def test_provider_failure_writes_truthful_error_result_and_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "provider-error.json"
    llm = ScriptedLLM([RuntimeError("provider secret details")])

    status = _run_with_fake(
        monkeypatch, tmp_path, llm, output=output, session=tmp_path / "session.json"
    )

    document = _read_result(output)
    assert status != 0
    assert document["status"] == "error"
    assert document["error"]["code"] == "LLM_FAILURE"
    assert "provider secret details" not in output.read_text(encoding="utf-8")
    assert not (tmp_path / "session.json").exists()


def test_unrecovered_tool_failures_are_logged_and_return_error_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    call_id = "private-call-id-do-not-log"
    tool_name = "unknown-tool-with-private-token"
    llm = ScriptedLLM(
        [
            _assistant(
                *(
                    _call(tool_name, f"{call_id}-{index}")
                    for index in range(4)
                )
            )
        ]
    )
    output = tmp_path / "tool-error.json"
    log = tmp_path / "events.jsonl"

    status = _run_with_fake(
        monkeypatch, tmp_path, llm, output=output, log=log
    )

    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert status != 0
    assert _read_result(output)["error"]["code"] == "TOOL_FAILURE"
    assert "tool_retry_limit_reached" in {event["event"] for event in events}
    log_text = log.read_text(encoding="utf-8")
    assert call_id not in log_text
    assert tool_name not in log_text


def test_output_path_cannot_overwrite_scene_or_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    scene_copy = tmp_path / "scene.json"
    scene_copy.write_bytes(CASE_A.read_bytes())
    original = scene_copy.read_bytes()
    monkeypatch.chdir(tmp_path)

    status = run.main(
        _cli_args(tmp_path, scene=scene_copy, output=scene_copy),
        llm_client_factory=lambda: pytest.fail("provider must not be constructed"),
    )

    assert status != 0
    assert scene_copy.read_bytes() == original

    session_path = tmp_path / "session.json"
    session_path.write_text("existing session state", encoding="utf-8")
    original_session = session_path.read_bytes()
    session_output_status = run.main(
        _cli_args(
            tmp_path,
            scene=scene_copy,
            output=session_path,
            session=session_path,
        ),
        llm_client_factory=lambda: pytest.fail("provider must not be constructed"),
    )
    assert session_output_status != 0
    assert session_path.read_bytes() == original_session


def test_output_write_failure_is_reported_without_persisting_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocking_parent = tmp_path / "not-a-directory"
    blocking_parent.write_text("block", encoding="utf-8")
    session = tmp_path / "session.json"

    status = _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(_success_replies()),
        output=blocking_parent / "result.json",
        session=session,
    )

    assert status != 0
    assert not session.exists()
    assert "Error:" in capsys.readouterr().err


def test_session_creation_and_reload_preserve_effective_constraints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from infrastructure.route_generation.geometric_route_generator import (
        GeometricRouteGenerator,
    )

    monkeypatch.setattr(
        GeometricRouteGenerator, "generate", lambda self, scene, attempt, previous: ()
    )
    session = tmp_path / "sessions" / "navigation.json"
    first = tmp_path / "first.json"
    first_status = _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(
            _budget_replies(
                {
                    "max_altitude": 8,
                    "max_distance": 25,
                    "clearance": 0.75,
                    "preference": "clearance",
                }
            )
        ),
        output=first,
        session=session,
    )
    saved = json.loads(session.read_text(encoding="utf-8"))
    second = tmp_path / "second.json"
    second_status = _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(_budget_replies()),
        output=second,
        session=session,
    )

    second_result = _read_result(second)
    constraints = second_result["constraints_applied"]
    assert first_status == second_status == 0
    assert saved["version"] == 1
    assert saved["constraints"]["max_altitude"] == 8
    assert constraints["max_altitude"] == 8
    assert constraints["max_distance"] == 25
    assert constraints["clearance"] == 0.75
    assert second_result["preference"] == "clearance"


def test_case_reference_constraint_update_preserves_unmentioned_session_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from infrastructure.route_generation.geometric_route_generator import (
        GeometricRouteGenerator,
    )
    from infrastructure.parsers.scene_parser import SceneParser

    monkeypatch.setattr(
        GeometricRouteGenerator, "generate", lambda self, scene, attempt, previous: ()
    )
    parser = SceneParser()
    case_b = parser.parse_file(CASE_B)
    obstacle_payload = [
        {
            "id": obstacle.obstacle_id,
            "min": obstacle.min_point.to_json_array(),
            "max": obstacle.max_point.to_json_array(),
        }
        for obstacle in case_b.obstacles
    ]
    calls = 0

    def inspect_reference(messages: Sequence[LLMMessage]) -> None:
        nonlocal calls
        if calls == 0:
            assert "case_b" in (messages[0].content or "")
        calls += 1

    session = tmp_path / "session.json"
    initial = _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(
            _budget_replies(
                {
                    "max_altitude": 8,
                    "max_distance": 25,
                    "clearance": 0.75,
                    "preference": "clearance",
                }
            )
        ),
        output=tmp_path / "initial.json",
        session=session,
    )
    update_replies = _budget_replies(
        {"max_altitude": 4, "obstacles": obstacle_payload}
    )
    update = _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(update_replies, inspect_reference),
        request="Use case B obstacles and limit altitude to 4 m.",
        output=tmp_path / "updated.json",
        session=session,
    )

    document = _read_result(tmp_path / "updated.json")
    constraints = document["constraints_applied"]
    persisted = json.loads(session.read_text(encoding="utf-8"))["constraints"]
    assert initial == update == 0
    assert constraints["max_altitude"] == 4
    assert constraints["max_distance"] == 25
    assert constraints["clearance"] == 0.75
    assert document["preference"] == "clearance"
    assert persisted["obstacles"] == obstacle_payload


def test_session_scene_mismatch_and_invalid_versions_are_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = tmp_path / "session.json"
    saved = tmp_path / "first.json"
    _run_with_fake(
        monkeypatch,
        tmp_path,
        ScriptedLLM(_budget_replies()),
        output=saved,
        session=session,
    )
    valid_contents = session.read_text(encoding="utf-8")
    mismatched_output = tmp_path / "mismatch.json"
    monkeypatch.chdir(tmp_path)
    mismatch_status = run.main(
        _cli_args(
            tmp_path,
            scene=CASE_C,
            session=session,
            output=mismatched_output,
        ),
        llm_client_factory=lambda: pytest.fail("provider must not be constructed"),
    )

    assert mismatch_status != 0
    assert not mismatched_output.exists()
    assert session.read_text(encoding="utf-8") == valid_contents

    payload = json.loads(valid_contents)
    payload["version"] = 99
    session.write_text(json.dumps(payload), encoding="utf-8")
    invalid_output = tmp_path / "invalid-version.json"
    invalid_status = run.main(
        _cli_args(tmp_path, session=session, output=invalid_output),
        llm_client_factory=lambda: pytest.fail("provider must not be constructed"),
    )
    assert invalid_status != 0
    assert not invalid_output.exists()


def test_session_store_rejects_malformed_json_and_writes_atomically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from infrastructure.parsers.scene_parser import SceneParser
    from infrastructure.storage import atomic_file

    scene = SceneParser().parse_file(CASE_A)
    session = tmp_path / "session.json"
    store = JsonSessionStore()
    session.write_text("{", encoding="utf-8")
    with pytest.raises(SessionStoreError, match="malformed"):
        store.load(session, scene)

    store.save(
        session,
        scene,
        scene,
        request_id="initial-request",
        result_status=ResultStatus.NOT_FOUND,
    )
    original_session = session.read_bytes()

    def fail_replace(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(atomic_file.os, "replace", fail_replace)
    with pytest.raises(SessionStoreError, match="write"):
        store.save(
            session,
            scene,
            scene,
            request_id="replacement-request",
            result_status=ResultStatus.NOT_FOUND,
        )
    assert session.read_bytes() == original_session
    assert list(tmp_path.glob(".session.json.*.tmp")) == []


def test_jsonl_logger_appends_strict_json_events(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "events.jsonl"
    logger = JsonlEventLogger(path)
    logger.emit("first", correlation_id="request-1", details={"attempt": 1})
    logger.emit("second", correlation_id="request-1", success=True)

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == ["first", "second"]
    assert all(event["correlation_id"] == "request-1" for event in events)
    assert all(os.linesep not in line for line in path.read_text().splitlines())


def test_jsonl_logger_rejects_nested_sensitive_detail_keys(tmp_path: Path) -> None:
    logger = JsonlEventLogger(tmp_path / "events.jsonl")
    with pytest.raises(ValueError, match="Sensitive detail keys"):
        logger.emit(
            "unsafe",
            correlation_id="request-1",
            details={"nested": [{"authorization": "not-a-real-secret"}]},
        )
    assert not (tmp_path / "events.jsonl").exists()


def test_log_write_failure_warns_but_does_not_change_successful_result(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_emit(self: JsonlEventLogger, *args: object, **kwargs: object) -> None:
        raise OSError("simulated disk failure")

    monkeypatch.setattr(JsonlEventLogger, "emit", fail_emit)
    output = tmp_path / "result.json"

    status = _run_with_fake(
        monkeypatch, tmp_path, ScriptedLLM(_success_replies()), output=output
    )

    assert status == 0
    assert _read_result(output)["status"] == "ok"
    assert "logging disabled" in capsys.readouterr().err
