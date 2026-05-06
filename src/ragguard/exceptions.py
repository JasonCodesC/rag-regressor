class RagguardError(Exception):
    """Base RAGGuard exception."""


class ConfigError(RagguardError):
    """Configuration is invalid."""


class DatasetError(RagguardError):
    """Dataset loading or validation failed."""


class ProviderError(RagguardError):
    """Provider operation failed."""


class RetrievalError(RagguardError):
    """Retrieval operation failed."""


class StorageError(RagguardError):
    """Storage operation failed."""


class ReportError(RagguardError):
    """Report generation failed."""
