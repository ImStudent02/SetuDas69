"""Custom exception classes for the application."""


class XAIStockForecastingError(Exception):
    """Base exception for the application."""
    pass


class DataLoadingError(XAIStockForecastingError):
    """Raised when data loading fails."""
    pass


class ModelTrainingError(XAIStockForecastingError):
    """Raised when model training fails."""
    pass


class ExplanationError(XAIStockForecastingError):
    """Raised when explanation generation fails."""
    pass


class VisualizationError(XAIStockForecastingError):
    """Raised when visualization creation fails."""
    pass


class ConfigurationError(XAIStockForecastingError):
    """Raised when configuration is invalid."""
    pass


class ValidationError(XAIStockForecastingError):
    """Raised when data validation fails."""
    pass