"""Typed error hierarchy. Every failure the engine reports carries one of these
so callers (and the batch runner) can isolate bad inputs without crashing."""


class BondEngineError(Exception):
    """Base class."""


class TermSheetError(BondEngineError):
    """Invalid or internally inconsistent term sheet / calendar data."""


class MarketDataError(BondEngineError):
    """Quote or curve failed validation."""


class PricingError(BondEngineError):
    """Pricing request cannot be satisfied (matured bond, no solution, ...)."""


class ConvergenceError(PricingError):
    """Root finder failed to bracket or converge."""
