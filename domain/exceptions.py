"""Exceptions shared by the navigation domain and its adapters."""


class NavigationError(Exception):
    """Base exception for expected navigation-agent errors."""


class DomainValidationError(NavigationError, ValueError):
    """Raised when a domain value violates its invariants."""


class SceneParsingError(NavigationError, ValueError):
    """Raised when scene JSON cannot be converted into a valid scene."""
