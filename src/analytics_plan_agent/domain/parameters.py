"""Shared strict models and typed SQL bindings."""

from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SqlParameter(StrictModel):
    kind: Literal["date", "string", "integer", "decimal", "boolean"]
    value: date | str | int | Decimal | bool
    source: Literal["period", "filter", "limit", "policy"]

    @model_validator(mode="after")
    def match_kind(self) -> "SqlParameter":
        expected = {
            "date": date,
            "string": str,
            "integer": int,
            "decimal": Decimal,
            "boolean": bool,
        }
        if type(self.value) is not expected[self.kind]:
            raise ValueError("Parameter kind and value must agree")
        return self

    @model_validator(mode="before")
    @classmethod
    def restore_serialized_value(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(data.get("value"), str):
            if data.get("kind") == "date":
                return {**data, "value": date.fromisoformat(data["value"])}
            if data.get("kind") == "decimal":
                try:
                    value = Decimal(data["value"])
                except InvalidOperation:
                    raise ValueError("Invalid decimal parameter") from None
                return {**data, "value": value}
        return data
