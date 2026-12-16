#!/usr/bin/env python3
"""Command-line composition root for the Vavetek navigation agent."""

import argparse
from collections.abc import Mapping
from pathlib import Path
import re
import sys
from typing import Callable
import uuid

from application.interfaces.event_sink import EventSink
from application.interfaces.llm_client import LLMClient
from application.navigation_agent import NavigationAgent
from application.navigation_orchestrator import NavigationOrchestrator
from application.result_builder import ResultBuilder
from application.result_models import (
    RequestContext,
    ResultError,
    ResultErrorCode,
    ResultStatus,
)
from application.route_planning_service import RoutePlanningService
from domain.exceptions import NavigationError, SceneParsingError
from domain.models.scene import Scene
from infrastructure.geometry.euclidean_geometry import EuclideanGeometry
from infrastructure.llm.configuration import LLMConfigurationError
from infrastructure.llm.provider_factory import create_llm_client
from infrastructure.parsers.scene_parser import SceneParser
from infrastructure.route_generation.geometric_route_generator import (
    GeometricRouteGenerator,
)
from infrastructure.selection.geometric_route_selector import (
    GeometricRouteSelector,
)
from infrastructure.serialization.result_schema_validator import (
    ResultSchemaLoadError,
    ResultSchemaValidationError,
    ResultSchemaValidator,
)
from infrastructure.serialization.result_serializer import (
    ResultSerializationError,
    ResultSerializer,
)
from infrastructure.session_store import JsonSessionStore, SessionStoreError
from infrastructure.storage.atomic_file import write_atomic_text
from infrastructure.telemetry.jsonl_event_logger import JsonlEventLogger
from infrastructure.validation.geometric_route_validator import (
    GeometricRouteValidator,
)

_PROJECT_ROOT = Path(__file__).resolve().parent
_SCHEMA_PATH = _PROJECT_ROOT / "schema" / "result.schema.json"
_CASE_REFERENCE = re.compile(r"\bcase[\s_-]+([a-z0-9]+)\b", re.IGNORECASE)


class _BestEffortEventSink:
    """Keep logging I/O failure explicit without changing navigation results."""

    def __init__(self, sink: EventSink) -> None:
        self._sink = sink
        self._disabled = False

    def emit(
        self,
        event: str,
        *,
        correlation_id: str,
        scene_id: str | None = None,
        attempt_number: int | None = None,
        tool_name: str | None = None,
        success: bool | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if self._disabled:
            return
        try:
            self._sink.emit(
                event,
                correlation_id=correlation_id,
                scene_id=scene_id,
                attempt_number=attempt_number,
                tool_name=tool_name,
                success=success,
                details=details,
            )
        except OSError as exc:
            self._disabled = True
            print(
                f"Warning: event logging disabled after an I/O failure: {exc}",
                file=sys.stderr,
            )


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan and validate 3D navigation routes for a scene."
    )
    parser.add_argument("--scene", required=True, help="Path to the input scene JSON.")
    parser.add_argument("--request", required=True, help="Natural-language navigation request.")
    parser.add_argument("--out", required=True, help="Path for the validated result JSON.")
    parser.add_argument(
        "--session",
        help="Optional path for versioned effective-constraint state.",
    )
    parser.add_argument(
        "--log",
        default="logs/events.jsonl",
        help="Append-only JSONL event log path (default: logs/events.jsonl).",
    )
    return parser


def _resolve_path(path: str | Path, label: str) -> Path:
    try:
        return Path(path).expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"{label} path is invalid.") from exc


def _validate_paths(
    scene_path: Path, output_path: Path, session_path: Path | None, log_path: Path
) -> None:
    if output_path in {scene_path, session_path, log_path}:
        raise ValueError("The output path must be different from input and log paths.")
    if session_path is not None and session_path in {scene_path, log_path}:
        raise ValueError("The session path must be different from input and log paths.")
    if log_path == scene_path:
        raise ValueError("The log path must be different from the scene path.")


def _load_scene_references(
    request: str, scene_path: Path, parser: SceneParser
) -> dict[str, Scene]:
    references: dict[str, Scene] = {}
    for alias in sorted({match.lower() for match in _CASE_REFERENCE.findall(request)}):
        reference_path = scene_path.parent / f"case_{alias}.json"
        try:
            references[f"case_{alias}"] = parser.parse_file(reference_path)
        except SceneParsingError as exc:
            raise ValueError(
                f"Unable to resolve referenced dataset case '{alias}'."
            ) from exc
    return references


def _emit_failure(
    sink: EventSink,
    correlation_id: str,
    error_type: str,
    *,
    scene_id: str | None = None,
    error_code: str | None = None,
) -> None:
    details: dict[str, object] = {"error_type": error_type}
    if error_code is not None:
        details["error_code"] = error_code
    sink.emit(
        "request_failed",
        correlation_id=correlation_id,
        scene_id=scene_id,
        success=False,
        details=details,
    )


def _close_client(client: LLMClient | None) -> None:
    if client is None:
        return
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            print(
                "Warning: provider client could not be closed "
                f"({type(exc).__name__}).",
                file=sys.stderr,
            )


def main(
    argv: list[str] | None = None,
    *,
    llm_client_factory: Callable[[], LLMClient] | None = None,
) -> int:
    """Run one CLI request; return zero only for a completed non-error result."""
    args = _argument_parser().parse_args(argv)
    correlation_id = uuid.uuid4().hex
    event_sink = _BestEffortEventSink(JsonlEventLogger(args.log))
    client: LLMClient | None = None
    scene_id: str | None = None

    try:
        scene_path = _resolve_path(args.scene, "scene")
        output_path = _resolve_path(args.out, "output")
        session_path = (
            _resolve_path(args.session, "session") if args.session else None
        )
        log_path = _resolve_path(args.log, "log")
        _validate_paths(scene_path, output_path, session_path, log_path)
        event_sink.emit("request_started", correlation_id=correlation_id)

        parser = SceneParser()
        base_scene = parser.parse_file(scene_path)
        scene_id = base_scene.id
        event_sink.emit(
            "scene_loaded",
            correlation_id=correlation_id,
            scene_id=scene_id,
            success=True,
        )

        store = JsonSessionStore()
        if session_path is None:
            effective_scene = base_scene
            session_loaded = False
        else:
            loaded = store.load(session_path, base_scene)
            effective_scene = loaded.scene
            session_loaded = loaded.loaded
        event_sink.emit(
            "session_loaded" if session_loaded else "session_initialized",
            correlation_id=correlation_id,
            scene_id=scene_id,
            success=True,
            details={"enabled": session_path is not None},
        )

        schema_validator = ResultSchemaValidator(_SCHEMA_PATH)
        serializer = ResultSerializer(schema_validator)
        result_builder = ResultBuilder()
        if not args.request.strip():
            result = result_builder.build(
                RequestContext(args.request, effective_scene.id, effective_scene.preference),
                effective_scene,
                None,
                error=ResultError(
                    ResultErrorCode.MALFORMED_INPUT,
                    "The navigation request must be a non-empty string.",
                ),
                attempts_used=0,
            )
            agent = None
        else:
            geometry = EuclideanGeometry()
            generator = GeometricRouteGenerator()
            validator = GeometricRouteValidator(geometry)
            selector = GeometricRouteSelector(geometry)
            planning_service = RoutePlanningService(generator, validator)
            orchestrator = NavigationOrchestrator(planning_service, selector)
            references = _load_scene_references(args.request, scene_path, parser)
            factory = llm_client_factory or create_llm_client
            client = factory()
            agent = NavigationAgent(
                client,
                orchestrator,
                result_builder=result_builder,
                event_sink=event_sink,
                scene_references=references,
            )
            result = agent.run(
                args.request,
                effective_scene,
                correlation_id=correlation_id,
            )

        serialized_result = serializer.to_json(result)
        event_sink.emit(
            "result_serialization_completed",
            correlation_id=correlation_id,
            scene_id=scene_id,
            success=True,
            details={"status": result.status.value},
        )
        write_atomic_text(output_path, serialized_result + "\n")

        if session_path is not None and result.status is not ResultStatus.ERROR:
            persisted_scene = (
                agent.effective_scene if agent is not None else effective_scene
            )
            if persisted_scene is None:
                raise SessionStoreError(
                    "The completed agent run did not expose its effective scene."
                )
            store.save(
                session_path,
                base_scene,
                persisted_scene,
                request_id=correlation_id,
                result_status=result.status,
            )
            event_sink.emit(
                "session_saved",
                correlation_id=correlation_id,
                scene_id=scene_id,
                success=True,
            )

        if result.status is ResultStatus.ERROR:
            error_code = result.error.code.value if result.error is not None else "OTHER"
            _emit_failure(
                event_sink,
                correlation_id,
                "NavigationExecutionError",
                scene_id=scene_id,
                error_code=error_code,
            )
            print(
                f"Error: navigation failed ({error_code}); wrote error result to "
                f"'{output_path}'.",
                file=sys.stderr,
            )
            return 1

        event_sink.emit(
            "request_completed",
            correlation_id=correlation_id,
            scene_id=scene_id,
            success=True,
            details={"status": result.status.value},
        )
        print(f"Wrote {result.status.value} result to '{output_path}'.")
        return 0
    except (
        LLMConfigurationError,
        NavigationError,
        ResultSchemaLoadError,
        ResultSchemaValidationError,
        ResultSerializationError,
        SessionStoreError,
        OSError,
        ValueError,
    ) as exc:
        _emit_failure(
            event_sink,
            correlation_id,
            type(exc).__name__,
            scene_id=scene_id,
        )
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        _emit_failure(
            event_sink,
            correlation_id,
            type(exc).__name__,
            scene_id=scene_id,
        )
        print(
            f"Error: unexpected execution failure ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 1
    finally:
        _close_client(client)


if __name__ == "__main__":
    raise SystemExit(main())
