"""Domain errors. Each carries an HTTP status and a message that is safe to show to end users;
main.py converts them into a uniform JSON error body."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class IngestionError(AppError):
    status_code, code = 422, "ingestion_error"


class DocumentNotFound(AppError):
    status_code, code = 404, "document_not_found"


class NoDocuments(AppError):
    status_code, code = 409, "no_documents"


class LLMUnavailable(AppError):
    status_code, code = 502, "llm_unavailable"
