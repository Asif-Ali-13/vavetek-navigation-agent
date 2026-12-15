"""Immutable result models for deterministic route validation."""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Real

from domain.exceptions import DomainValidationError

_CHECK_NAMES = (
    "waypoint_count",
    "start_goal",
    "bounds",
    "altitude",
    "obstacle_clearance",
    "distance",
)


@dataclass(frozen=True, slots=True)
class ValidationCheck:
    """The result of one named validation rule."""

    name: str
    passed: bool
    rejection_reason: str | None = None

    def __post_init__(self) -> None:
        """Ensure failures always carry a reason and names are recognized."""
        if not isinstance(self.name, str) or self.name not in _CHECK_NAMES:
            raise DomainValidationError(f"Unknown route-validation check: {self.name}.")
        if not isinstance(self.passed, bool):
            raise DomainValidationError("Validation-check passed must be a boolean.")
        if self.passed and self.rejection_reason is not None:
            raise DomainValidationError(
                "A passing validation check cannot have a rejection reason."
            )
        if not self.passed and (
            not isinstance(self.rejection_reason, str)
            or not self.rejection_reason.strip()
        ):
            raise DomainValidationError(
                "A failed validation check must have a rejection reason."
            )


@dataclass(frozen=True, slots=True)
class RouteValidationResult:
    """Immutable metrics and all rule outcomes for one candidate."""

    candidate_id: str
    length_m: float | None
    min_clearance_m: float | None
    checks: tuple[ValidationCheck, ...]

    def __post_init__(self) -> None:
        """Validate metrics and retain checks as an immutable ordered tuple."""
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise DomainValidationError("Candidate id must be a non-empty string.")
        for field_name in ("length_m", "min_clearance_m"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value < 0
            ):
                raise DomainValidationError(
                    f"{field_name} must be a finite non-negative number or None."
                )
        if not isinstance(self.checks, Sequence) or isinstance(
            self.checks, (str, bytes, bytearray)
        ):
            raise DomainValidationError("Validation checks must be a sequence.")
        checks = tuple(self.checks)
        if any(not isinstance(check, ValidationCheck) for check in checks):
            raise DomainValidationError(
                "Validation results must contain ValidationCheck instances."
            )
        if tuple(check.name for check in checks) != _CHECK_NAMES:
            raise DomainValidationError(
                "Validation results must contain each required check in order."
            )
        object.__setattr__(self, "checks", checks)

    @property
    def is_valid(self) -> bool:
        """Return whether every required validation check passed."""
        return all(check.passed for check in self.checks)

    @property
    def rejection_reasons(self) -> tuple[str, ...]:
        """Return the reasons associated with failed checks in check order."""
        return tuple(
            check.rejection_reason
            for check in self.checks
            if not check.passed and check.rejection_reason is not None
        )
