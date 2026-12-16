"""Immutable application-level models for the assignment result document."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
from numbers import Real

from application.planning_limits import MAX_PLANNING_ATTEMPTS
from domain.models.point import Point

SCHEMA_VERSION = "1.0"
MAX_ATTEMPTS = MAX_PLANNING_ATTEMPTS


class ResultStatus(str, Enum):
    OK = "ok"
    PARTIAL = "partial"
    INFEASIBLE = "infeasible"
    NOT_FOUND = "not_found"
    ERROR = "error"


class ShortfallKind(str, Enum):
    PROVEN = "proven"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ShortfallCode(str, Enum):
    WALL_SEPARATES_START_GOAL = "WALL_SEPARATES_START_GOAL"
    START_OR_GOAL_INVALID = "START_OR_GOAL_INVALID"
    DISTANCE_LIMIT = "DISTANCE_LIMIT"
    FEWER_DISTINCT_ROUTES_EXIST = "FEWER_DISTINCT_ROUTES_EXIST"
    SEARCH_BUDGET_EXHAUSTED = "SEARCH_BUDGET_EXHAUSTED"
    OTHER = "OTHER"


class ResultErrorCode(str, Enum):
    MALFORMED_INPUT = "MALFORMED_INPUT"
    TOOL_FAILURE = "TOOL_FAILURE"
    LLM_FAILURE = "LLM_FAILURE"
    OTHER = "OTHER"


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Request text and the original scene identifier, if one was supplied."""

    request: str
    raw_scene_id: str | None
    preference: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, str):
            raise ValueError("request must be a string.")
        if self.raw_scene_id is not None and not isinstance(self.raw_scene_id, str):
            raise ValueError("raw_scene_id must be a string or None.")
        if self.preference not in (None, "shortest", "clearance"):
            raise ValueError("preference must be shortest, clearance, or None.")


@dataclass(frozen=True, slots=True)
class AppliedConstraints:
    start: Point
    goal: Point
    max_altitude: float
    max_distance: float
    clearance: float
    obstacle_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.start, Point) or not isinstance(self.goal, Point):
            raise ValueError("Applied start and goal must be Point instances.")
        for field_name in ("max_altitude", "max_distance", "clearance"):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{field_name} must be a finite number.")
        if self.max_distance <= 0 or self.clearance < 0:
            raise ValueError("Applied distance and clearance constraints are invalid.")
        if isinstance(self.obstacle_ids, (str, bytes, bytearray)) or not isinstance(
            self.obstacle_ids, Sequence
        ):
            raise ValueError("obstacle_ids must be a sequence.")
        ids = tuple(self.obstacle_ids)
        if any(not isinstance(item, str) or not item for item in ids):
            raise ValueError("obstacle_ids must contain non-empty strings.")
        object.__setattr__(self, "obstacle_ids", ids)


@dataclass(frozen=True, slots=True)
class RouteValidationSummary:
    obstacle_clearance: bool
    bounds: bool
    altitude: bool
    distance: bool

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, bool)
            for value in (
                self.obstacle_clearance,
                self.bounds,
                self.altitude,
                self.distance,
            )
        ):
            raise ValueError("Serialized validation checks must be booleans.")
        if not all(
            (
                self.obstacle_clearance,
                self.bounds,
                self.altitude,
                self.distance,
            )
        ):
            raise ValueError("Only passing routes can appear in the routes array.")


@dataclass(frozen=True, slots=True)
class OutputRoute:
    candidate_id: str
    rank: int
    waypoints: tuple[Point, ...]
    length_m: float
    min_clearance_m: float | None
    validation: RouteValidationSummary

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("Route id must be a non-empty string.")
        if (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or self.rank < 1
        ):
            raise ValueError("Route rank must be a positive integer.")
        if isinstance(self.waypoints, (str, bytes, bytearray)) or not isinstance(
            self.waypoints, Sequence
        ):
            raise ValueError("Route waypoints must be a sequence.")
        immutable_waypoints = tuple(self.waypoints)
        if not 2 <= len(immutable_waypoints) <= 30 or any(
            not isinstance(point, Point) for point in immutable_waypoints
        ):
            raise ValueError("Serialized routes require 2 to 30 Point waypoints.")
        object.__setattr__(self, "waypoints", immutable_waypoints)
        if (
            isinstance(self.length_m, bool)
            or not isinstance(self.length_m, Real)
            or not math.isfinite(self.length_m)
            or self.length_m < 0
        ):
            raise ValueError("length_m must be finite and non-negative.")
        clearance = self.min_clearance_m
        if clearance is not None and (
            isinstance(clearance, bool)
            or not isinstance(clearance, Real)
            or not math.isfinite(clearance)
            or clearance < 0
        ):
            raise ValueError("min_clearance_m must be finite and non-negative or None.")
        if not isinstance(self.validation, RouteValidationSummary):
            raise ValueError("A serialized route requires validation evidence.")


_SERIALIZABLE_FAILED_CHECKS = frozenset(
    {"obstacle_clearance", "bounds", "altitude", "distance"}
)


@dataclass(frozen=True, slots=True)
class RejectedRoute:
    candidate_id: str
    waypoints: tuple[Point, ...]
    failed_checks: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("Rejected-route id must be a non-empty string.")
        waypoints = tuple(self.waypoints)
        if not 2 <= len(waypoints) <= 30 or any(
            not isinstance(point, Point) for point in waypoints
        ):
            raise ValueError("Rejected routes require 2 to 30 Point waypoints.")
        checks = tuple(self.failed_checks)
        if not checks or any(
            check not in _SERIALIZABLE_FAILED_CHECKS for check in checks
        ):
            raise ValueError(
                "Rejected-route checks must be fully schema-representable."
            )
        object.__setattr__(self, "waypoints", waypoints)
        object.__setattr__(self, "failed_checks", checks)


@dataclass(frozen=True, slots=True)
class Shortfall:
    kind: ShortfallKind
    code: ShortfallCode
    reason: str
    proof_evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ShortfallKind):
            raise ValueError("Shortfall kind is invalid.")
        if not isinstance(self.code, ShortfallCode):
            raise ValueError("Shortfall code is invalid.")
        if not isinstance(self.reason, str) or len(self.reason) < 10:
            raise ValueError("Shortfall reason must contain at least 10 characters.")
        evidence = tuple(self.proof_evidence)
        if any(not isinstance(item, str) or not item.strip() for item in evidence):
            raise ValueError("Proof evidence must contain non-empty strings.")
        if self.kind is ShortfallKind.PROVEN and not evidence:
            raise ValueError("A proven shortfall requires explicit proof evidence.")
        if (
            self.kind is ShortfallKind.PROVEN
            and self.code is ShortfallCode.SEARCH_BUDGET_EXHAUSTED
        ):
            raise ValueError(
                "A proven shortfall cannot use the search-budget code."
            )
        if self.kind is ShortfallKind.BUDGET_EXHAUSTED and evidence:
            raise ValueError(
                "Budget exhaustion cannot carry infeasibility proof evidence."
            )
        if (
            self.kind is ShortfallKind.BUDGET_EXHAUSTED
            and self.code is not ShortfallCode.SEARCH_BUDGET_EXHAUSTED
        ):
            raise ValueError("Budget exhaustion requires the search-budget code.")
        object.__setattr__(self, "proof_evidence", evidence)


@dataclass(frozen=True, slots=True)
class ResultError:
    code: ResultErrorCode
    message: str

    def __post_init__(self) -> None:
        if not isinstance(self.code, ResultErrorCode):
            raise ValueError("Result error code is invalid.")
        if not isinstance(self.message, str) or not self.message:
            raise ValueError("Result error message must be a non-empty string.")


@dataclass(frozen=True, slots=True)
class FinalNavigationResult:
    schema_version: str
    scene_id: str
    request: str
    status: ResultStatus
    preference: str | None
    constraints_applied: AppliedConstraints | None
    routes: tuple[OutputRoute, ...]
    recommended_route_id: str | None
    rejected_routes: tuple[RejectedRoute, ...]
    attempts: int
    max_attempts: int
    explanation: str
    shortfall: Shortfall | None = None
    error: ResultError | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}.")
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise ValueError("scene_id must be a non-empty string.")
        if not isinstance(self.request, str):
            raise ValueError("request must be a string.")
        if not isinstance(self.status, ResultStatus):
            raise ValueError("Result status is invalid.")
        if self.preference not in (None, "shortest", "clearance"):
            raise ValueError("preference must be shortest, clearance, or None.")
        if self.status is not ResultStatus.ERROR and self.preference is None:
            raise ValueError("A non-error result requires a preference.")
        if self.constraints_applied is not None and not isinstance(
            self.constraints_applied, AppliedConstraints
        ):
            raise ValueError("constraints_applied has an invalid model.")
        if self.status is ResultStatus.ERROR:
            if self.constraints_applied is not None:
                raise ValueError("Error results require null constraints_applied.")
        elif self.constraints_applied is None:
            raise ValueError("Non-error results require applied constraints.")
        if isinstance(self.routes, (str, bytes, bytearray)) or not isinstance(
            self.routes, Sequence
        ):
            raise ValueError("routes must be a sequence.")
        routes = tuple(self.routes)
        if len(routes) > 3 or any(
            not isinstance(route, OutputRoute) for route in routes
        ):
            raise ValueError("routes must contain at most three output routes.")
        if tuple(route.rank for route in routes) != tuple(
            range(1, len(routes) + 1)
        ):
            raise ValueError("Route ranks must be consecutive and start at one.")
        if len({route.candidate_id for route in routes}) != len(routes):
            raise ValueError("Route ids must be unique.")
        object.__setattr__(self, "routes", routes)
        if isinstance(self.rejected_routes, (str, bytes, bytearray)) or not isinstance(
            self.rejected_routes, Sequence
        ):
            raise ValueError("rejected_routes must be a sequence.")
        rejected = tuple(self.rejected_routes)
        if any(not isinstance(route, RejectedRoute) for route in rejected):
            raise ValueError("rejected_routes must contain RejectedRoute models.")
        object.__setattr__(self, "rejected_routes", rejected)
        if self.recommended_route_id is not None and not isinstance(
            self.recommended_route_id, str
        ):
            raise ValueError("recommended_route_id must be a string or None.")
        if (
            isinstance(self.attempts, bool)
            or not isinstance(self.attempts, int)
            or not 0 <= self.attempts <= MAX_ATTEMPTS
        ):
            raise ValueError("attempts must be between zero and twelve.")
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts != MAX_ATTEMPTS
        ):
            raise ValueError("max_attempts must be twelve.")
        if not isinstance(self.explanation, str) or not self.explanation:
            raise ValueError("explanation must be a non-empty string.")

        route_count = len(routes)
        if self.status is ResultStatus.OK:
            if route_count != 3 or not routes:
                raise ValueError("ok requires three routes and recommends rank one.")
            if self.recommended_route_id != routes[0].candidate_id:
                raise ValueError("ok requires three routes and recommends rank one.")
            if self.shortfall is not None or self.error is not None:
                raise ValueError("ok cannot contain a shortfall or error.")
        elif self.status is ResultStatus.PARTIAL:
            if route_count not in (1, 2) or not routes:
                raise ValueError("partial requires one or two routes.")
            if self.recommended_route_id != routes[0].candidate_id:
                raise ValueError("partial must recommend rank one.")
            if not isinstance(self.shortfall, Shortfall) or self.error is not None:
                raise ValueError("partial requires a shortfall and no error.")
            if (
                self.shortfall.kind is ShortfallKind.BUDGET_EXHAUSTED
                and self.attempts != MAX_ATTEMPTS
            ):
                raise ValueError("Budget exhaustion requires twelve actual attempts.")
            if self.shortfall.kind is ShortfallKind.PROVEN:
                if (
                    self.shortfall.code
                    is not ShortfallCode.FEWER_DISTINCT_ROUTES_EXIST
                ):
                    raise ValueError(
                        "A proven partial result requires the fewer-routes code."
                    )
            elif (
                self.shortfall.code is not ShortfallCode.SEARCH_BUDGET_EXHAUSTED
            ):
                raise ValueError(
                    "A budget-exhausted partial result requires the search-budget code."
                )
        elif self.status is ResultStatus.INFEASIBLE:
            if route_count or self.recommended_route_id is not None:
                raise ValueError("infeasible requires no routes and no recommendation.")
            if (
                not isinstance(self.shortfall, Shortfall)
                or self.shortfall.kind is not ShortfallKind.PROVEN
                or self.shortfall.code is ShortfallCode.SEARCH_BUDGET_EXHAUSTED
                or self.error is not None
            ):
                raise ValueError(
                    "infeasible requires a proven shortfall with a proof code."
                )
        elif self.status is ResultStatus.NOT_FOUND:
            if route_count or self.recommended_route_id is not None:
                raise ValueError("not_found requires no routes and no recommendation.")
            if (
                not isinstance(self.shortfall, Shortfall)
                or self.shortfall.kind is not ShortfallKind.BUDGET_EXHAUSTED
                or self.shortfall.code is not ShortfallCode.SEARCH_BUDGET_EXHAUSTED
                or self.attempts != MAX_ATTEMPTS
                or self.error is not None
            ):
                raise ValueError(
                    "not_found requires twelve attempts and a budget shortfall."
                )
        elif self.status is ResultStatus.ERROR:
            if route_count or self.recommended_route_id is not None:
                raise ValueError("error requires no routes and no recommendation.")
            if not isinstance(self.error, ResultError) or self.shortfall is not None:
                raise ValueError("error requires an error object and no shortfall.")
