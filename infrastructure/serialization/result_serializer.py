"""Serialize immutable result models into assignment JSON documents."""

import json
from typing import Any

from application.result_models import FinalNavigationResult, OutputRoute
from infrastructure.serialization.result_schema_validator import (
    ResultSchemaValidator,
)


class ResultSerializationError(ValueError):
    """Raised when a result model cannot be represented by the supplied schema."""


class ResultSerializer:
    """Convert results to JSON-compatible mappings and validated JSON text."""

    def __init__(self, schema_validator: ResultSchemaValidator) -> None:
        if not isinstance(schema_validator, ResultSchemaValidator):
            raise ValueError("A ResultSchemaValidator is required.")
        self._schema_validator = schema_validator

    def to_dict(self, result: FinalNavigationResult) -> dict[str, Any]:
        """Create and schema-validate the assignment result mapping."""
        if not isinstance(result, FinalNavigationResult):
            raise ValueError("result must be a FinalNavigationResult.")
        for route in result.routes:
            if route.min_clearance_m is None:
                raise ResultSerializationError(
                    "The supplied schema requires numeric min_clearance_m, but "
                    f"route '{route.candidate_id}' has undefined clearance because "
                    "the scene has no obstacles."
                )

        document: dict[str, Any] = {
            "schema_version": result.schema_version,
            "scene_id": result.scene_id,
            "request": result.request,
            "status": result.status.value,
            "preference": result.preference,
            "constraints_applied": self._constraints(result),
            "routes": [self._route(route) for route in result.routes],
            "recommended_route_id": result.recommended_route_id,
            "rejected_routes": [
                {
                    "id": route.candidate_id,
                    "waypoints": [point.to_json_array() for point in route.waypoints],
                    "failed_checks": list(route.failed_checks),
                }
                for route in result.rejected_routes
            ],
            "attempts": result.attempts,
            "max_attempts": result.max_attempts,
            "explanation": result.explanation,
        }
        if result.shortfall is not None:
            document["shortfall"] = {
                "kind": result.shortfall.kind.value,
                "code": result.shortfall.code.value,
                "reason": result.shortfall.reason,
            }
        if result.error is not None:
            document["error"] = {
                "code": result.error.code.value,
                "message": result.error.message,
            }
        self._schema_validator.validate(document)
        return document

    def to_json(self, result: FinalNavigationResult) -> str:
        """Return indented JSON text without writing a file."""
        return json.dumps(self.to_dict(result), indent=2, allow_nan=False)

    @staticmethod
    def _constraints(result: FinalNavigationResult) -> dict[str, Any] | None:
        constraints = result.constraints_applied
        if constraints is None:
            return None
        return {
            "start": constraints.start.to_json_array(),
            "goal": constraints.goal.to_json_array(),
            "max_altitude": constraints.max_altitude,
            "max_distance": constraints.max_distance,
            "clearance": constraints.clearance,
            "obstacle_ids": list(constraints.obstacle_ids),
        }

    @staticmethod
    def _route(route: OutputRoute) -> dict[str, Any]:
        return {
            "id": route.candidate_id,
            "rank": route.rank,
            "waypoints": [point.to_json_array() for point in route.waypoints],
            "length_m": route.length_m,
            "min_clearance_m": route.min_clearance_m,
            "validation": {
                "status": "valid",
                "checks": {
                    "obstacle_clearance": route.validation.obstacle_clearance,
                    "bounds": route.validation.bounds,
                    "altitude": route.validation.altitude,
                    "distance": route.validation.distance,
                },
            },
        }
