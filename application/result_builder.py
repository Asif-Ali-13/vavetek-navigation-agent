"""Build the assignment result from request, scene, and navigation evidence."""

from application.navigation_orchestrator import NavigationResult
from application.result_models import (
    MAX_ATTEMPTS,
    AppliedConstraints,
    FinalNavigationResult,
    OutputRoute,
    RejectedRoute,
    RequestContext,
    ResultError,
    ResultStatus,
    RouteValidationSummary,
    Shortfall,
    ShortfallCode,
    ShortfallKind,
)
from domain.models.route_selection_result import RankedRoute
from domain.models.scene import Scene

_REJECTED_CHECKS = frozenset(
    {"obstacle_clearance", "bounds", "altitude", "distance"}
)


class ResultContractError(ValueError):
    """Raised when available evidence cannot truthfully satisfy the output contract."""


class ResultBuilder:
    """Construct an immutable output result without re-running navigation work."""

    def build(
        self,
        context: RequestContext,
        scene: Scene | None,
        navigation_result: NavigationResult | None,
        *,
        shortfall: Shortfall | None = None,
        error: ResultError | None = None,
        attempts_used: int | None = None,
    ) -> FinalNavigationResult:
        """Create a status-consistent result using explicit proof/error evidence."""
        if not isinstance(context, RequestContext):
            raise ResultContractError("A RequestContext is required.")
        if scene is not None and not isinstance(scene, Scene):
            raise ResultContractError("scene must be a Scene or None.")
        if navigation_result is not None and not isinstance(
            navigation_result, NavigationResult
        ):
            raise ResultContractError(
                "navigation_result must be a NavigationResult or None."
            )
        if shortfall is not None and not isinstance(shortfall, Shortfall):
            raise ResultContractError("shortfall must be a Shortfall or None.")
        if error is not None and not isinstance(error, ResultError):
            raise ResultContractError("error must be a ResultError or None.")
        if error is not None and shortfall is not None:
            raise ResultContractError(
                "An error result cannot also have a shortfall."
            )

        scene_id = self._scene_id(context, scene)
        if error is not None:
            attempts = self._error_attempts(navigation_result, attempts_used)
            return FinalNavigationResult(
                schema_version="1.0",
                scene_id=scene_id,
                request=context.request,
                status=ResultStatus.ERROR,
                preference=(
                    scene.preference if scene is not None else context.preference
                ),
                constraints_applied=None,
                routes=(),
                recommended_route_id=None,
                rejected_routes=(),
                attempts=attempts,
                max_attempts=MAX_ATTEMPTS,
                explanation=error.message,
                error=error,
            )

        if scene is None or navigation_result is None:
            raise ResultContractError(
                "A successful or shortfall result requires a Scene and "
                "NavigationResult."
            )
        if attempts_used is not None:
            raise ResultContractError(
                "attempts_used is only valid when constructing an error result."
            )
        if context.raw_scene_id is not None and context.raw_scene_id != scene.id:
            raise ResultContractError(
                "The raw scene ID does not match the validated Scene ID."
            )

        selected_routes = tuple(
            self._output_route(route)
            for route in navigation_result.selection_result.selected_routes
        )
        rejected_routes = self._rejected_routes(navigation_result)
        route_count = len(selected_routes)
        attempts = navigation_result.attempt_count
        status, resolved_shortfall = self._resolve_status(
            route_count,
            attempts,
            navigation_result.first_empty_batch_attempt,
            shortfall,
        )
        if status is ResultStatus.OK:
            explanation = self._success_explanation(
                selected_routes[0], scene.preference
            )
        elif status is ResultStatus.PARTIAL:
            assert resolved_shortfall is not None
            explanation = (
                f"Selected {route_count} of 3 requested distinct routes. "
                f"{resolved_shortfall.reason} "
                f"{self._recommendation_detail(selected_routes[0])}"
            )
        else:
            assert resolved_shortfall is not None
            explanation = resolved_shortfall.reason

        return FinalNavigationResult(
            schema_version="1.0",
            scene_id=scene.id,
            request=context.request,
            status=status,
            preference=scene.preference,
            constraints_applied=AppliedConstraints(
                start=scene.start,
                goal=scene.goal,
                max_altitude=scene.max_altitude,
                max_distance=scene.max_distance,
                clearance=scene.clearance,
                obstacle_ids=tuple(
                    obstacle.obstacle_id for obstacle in scene.obstacles
                ),
            ),
            routes=selected_routes,
            recommended_route_id=(
                selected_routes[0].candidate_id if selected_routes else None
            ),
            rejected_routes=rejected_routes,
            attempts=attempts,
            max_attempts=MAX_ATTEMPTS,
            explanation=explanation,
            shortfall=resolved_shortfall,
        )

    @staticmethod
    def _scene_id(context: RequestContext, scene: Scene | None) -> str:
        raw_id = context.raw_scene_id
        if scene is not None:
            if raw_id is not None and raw_id != scene.id:
                raise ResultContractError(
                    "The raw scene ID does not match the validated Scene ID."
                )
            return scene.id
        if raw_id is not None and raw_id.strip():
            return raw_id
        raise ResultContractError(
            "The output schema requires a non-empty scene_id; none was supplied."
        )

    @staticmethod
    def _error_attempts(
        navigation_result: NavigationResult | None, attempts_used: int | None
    ) -> int:
        if attempts_used is None:
            return navigation_result.attempt_count if navigation_result else 0
        if (
            isinstance(attempts_used, bool)
            or not isinstance(attempts_used, int)
            or not 0 <= attempts_used <= MAX_ATTEMPTS
        ):
            raise ResultContractError("Error attempts must be between zero and twelve.")
        if navigation_result is not None:
            if attempts_used != navigation_result.attempt_count:
                raise ResultContractError(
                    "attempts_used must match the NavigationResult attempt count."
                )
        return attempts_used

    @staticmethod
    def _resolve_status(
        route_count: int,
        attempts: int,
        first_empty_batch_attempt: int | None,
        shortfall: Shortfall | None,
    ) -> tuple[ResultStatus, Shortfall | None]:
        if route_count == 3:
            if shortfall is not None:
                raise ResultContractError(
                    "Three selected routes cannot have a shortfall."
                )
            return ResultStatus.OK, None

        if route_count in (1, 2):
            if shortfall is None:
                if attempts != MAX_ATTEMPTS:
                    raise ResultContractError(
                        "A partial result before the attempt limit needs "
                        "explicit shortfall evidence."
                    )
                shortfall = ResultBuilder._budget_shortfall(
                    route_count, first_empty_batch_attempt
                )
            if (
                shortfall.kind is ShortfallKind.BUDGET_EXHAUSTED
                and attempts != MAX_ATTEMPTS
            ):
                raise ResultContractError(
                    "Budget exhaustion requires twelve actual attempts."
                )
            return ResultStatus.PARTIAL, shortfall

        if route_count != 0:
            raise ResultContractError(
                "The selection contains an unsupported route count."
            )
        if shortfall is not None:
            if shortfall.kind is ShortfallKind.PROVEN:
                return ResultStatus.INFEASIBLE, shortfall
            if attempts == MAX_ATTEMPTS:
                return ResultStatus.NOT_FOUND, shortfall
            raise ResultContractError(
                "An early empty batch cannot be represented as budget exhaustion."
            )
        if attempts == MAX_ATTEMPTS:
            return (
                ResultStatus.NOT_FOUND,
                ResultBuilder._budget_shortfall(0, first_empty_batch_attempt),
            )
        raise ResultContractError(
            "No route was selected before twelve attempts and no "
            "infeasibility proof exists."
        )

    @staticmethod
    def _budget_shortfall(
        route_count: int, first_empty_batch_attempt: int | None
    ) -> Shortfall:
        reason = (
            f"The 12-attempt limit was reached with {route_count} selected route(s); "
            "no proof of further route infeasibility is available."
        )
        if first_empty_batch_attempt is not None:
            reason += (
                f" The first empty batch occurred at attempt "
                f"{first_empty_batch_attempt}."
            )
        return Shortfall(
            ShortfallKind.BUDGET_EXHAUSTED,
            ShortfallCode.SEARCH_BUDGET_EXHAUSTED,
            reason,
        )

    @staticmethod
    def _output_route(ranked_route: RankedRoute) -> OutputRoute:
        candidate = ranked_route.candidate
        validation = ranked_route.validation
        if not validation.is_valid:
            raise ResultContractError("Only validated routes can appear in routes.")
        if validation.length_m is None:
            raise ResultContractError("A selected route has no computed length.")
        checks = {check.name: check.passed for check in validation.checks}
        try:
            summary = RouteValidationSummary(
                obstacle_clearance=checks["obstacle_clearance"],
                bounds=checks["bounds"],
                altitude=checks["altitude"],
                distance=checks["distance"],
            )
        except KeyError as exc:
            raise ResultContractError(
                f"Selected route is missing required validation check {exc.args[0]}."
            ) from exc
        return OutputRoute(
            candidate_id=candidate.candidate_id,
            rank=ranked_route.rank,
            waypoints=candidate.waypoints,
            length_m=validation.length_m,
            min_clearance_m=validation.min_clearance_m,
            validation=summary,
        )

    @staticmethod
    def _rejected_routes(
        navigation_result: NavigationResult,
    ) -> tuple[RejectedRoute, ...]:
        rejected: list[RejectedRoute] = []
        for candidate, validation in zip(
            navigation_result.candidates,
            navigation_result.validation_results,
            strict=True,
        ):
            if validation.is_valid:
                continue
            failed_checks = tuple(
                check.name for check in validation.checks if not check.passed
            )
            if (
                not 2 <= len(candidate.waypoints) <= 30
                or not failed_checks
                or any(name not in _REJECTED_CHECKS for name in failed_checks)
            ):
                continue
            rejected.append(
                RejectedRoute(
                    candidate_id=candidate.candidate_id,
                    waypoints=candidate.waypoints,
                    failed_checks=failed_checks,
                )
            )
        return tuple(rejected)

    @staticmethod
    def _recommendation_detail(route: OutputRoute) -> str:
        clearance = (
            "undefined because the scene has no obstacles"
            if route.min_clearance_m is None
            else f"{route.min_clearance_m:.3f} m minimum clearance"
        )
        return (
            f"Recommended {route.candidate_id}: {route.length_m:.3f} m length, "
            f"{clearance}."
        )

    @classmethod
    def _success_explanation(cls, route: OutputRoute, preference: str) -> str:
        return (
            f"Recommended {route.candidate_id} as rank 1 for {preference}: "
            f"{cls._recommendation_detail(route)}"
        )
