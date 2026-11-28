"""Typed errors. Each carries a stable machine-readable ``code`` used by the API layer."""

from __future__ import annotations


class FormaLensError(Exception):
    code = "formalens_error"
    http_status = 500

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class ValidationFailed(FormaLensError):
    code = "validation_failed"
    http_status = 422


class UnsupportedFileType(ValidationFailed):
    code = "unsupported_file_type"
    http_status = 415


class FileTooLarge(ValidationFailed):
    code = "file_too_large"
    http_status = 413


class ResourceLimitExceeded(ValidationFailed):
    code = "resource_limit_exceeded"
    http_status = 422


class CorruptDocument(ValidationFailed):
    code = "corrupt_document"
    http_status = 422


class NotFound(FormaLensError):
    code = "not_found"
    http_status = 404
