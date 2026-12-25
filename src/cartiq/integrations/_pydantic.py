# mypy: disable-error-code="import-not-found"
"""Pydantic argument models shared by optional agent integrations."""

from __future__ import annotations

import operator
from functools import cache
from types import GenericAlias
from typing import Annotated, Any

from pydantic import ConfigDict, Field, create_model

from cartiq.integrations._schema_types import ParamSchema, ToolSchema


def _param_field_type(param: ParamSchema) -> Any:
    """Return the Pydantic field annotation for a parameter, preserving item constraints."""
    if param.type == "array" and param.item_max_length is not None and param.items_type == "string":
        item_type = operator.getitem(Annotated, (str, Field(max_length=param.item_max_length)))
        array_type: Any = GenericAlias(list, (item_type,))
        return array_type if param.required else array_type | None
    return param.python_type()


@cache
def _build_args_schema(schema: ToolSchema) -> Any:
    """Build a Pydantic input model from a generated ``ToolSchema``."""
    fields: dict[str, Any] = {}
    for param in schema.params:
        field_kwargs: dict[str, Any] = {"description": param.doc_description()}
        if param.minimum is not None:
            field_kwargs["ge"] = param.minimum
        if param.maximum is not None:
            field_kwargs["le"] = param.maximum
        if param.min_items is not None:
            field_kwargs["min_length"] = param.min_items
        if param.max_items is not None:
            field_kwargs["max_length"] = param.max_items
        if param.max_length is not None:
            field_kwargs["max_length"] = param.max_length
        default: Any = ... if param.required else None
        fields[param.name] = (_param_field_type(param), Field(default=default, **field_kwargs))

    model_name = "CartIQ" + "".join(part.capitalize() for part in schema.name.split("_")) + "Input"
    return create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
