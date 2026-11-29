"""Stable error codes for user-facing failures."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..sql.gate_models import GateRejection


class AnalysisError(ValueError):
    def __init__(
        self, code: str, details: str = "", *, rejection: "GateRejection | None" = None
    ) -> None:
        self.rejection = rejection
        self.code = code
        self.details = details
        super().__init__(f"{code}: {details}" if details else code)
