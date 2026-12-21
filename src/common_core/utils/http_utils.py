"""HTTP utilities."""


# TODO: Move to classes folder
class HTTPStatusError(ValueError):
    """Exception raised when HTTP status is not 2XX."""

    def __init__(self, status_code: int, message: str):
        """Initialize the exception."""
        self.status_code = status_code
        self.message = message
        super().__init__(f"HTTP status code {status_code}: {message}")
