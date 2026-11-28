"""Stable error codes for user-facing failures."""


class AnalysisError(ValueError):
    def __init__(self, code: str, details: str = "") -> None:
        self.code = code
        self.details = details
        super().__init__(f"{code}: {details}" if details else code)
