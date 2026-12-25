# mypy: disable-error-code="import-not-found, misc"
"""Optional CrewAI tools backed by CartIQ's generated schemas."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from cartiq import CartIQ, CartIQError
from cartiq.integrations._common import error_payload
from cartiq.integrations._schemas import select_tools

try:
    from crewai.tools import BaseTool
    from crewai.tools.base_tool import EnvVar
    from pydantic import PrivateAttr

    from cartiq.integrations._pydantic import _build_args_schema
except ModuleNotFoundError as exc:
    if exc.name not in {"crewai", "pydantic"}:
        raise
    raise ImportError(
        "CrewAI integration requires `crewai`. Install it with: pip install 'cartiq[crewai]'"
    ) from exc

__all__ = ["CartIQTool", "cartiq_crewai_tools"]


class CartIQTool(BaseTool):
    """A CrewAI tool returning JSON, including structured CartIQ refusals."""

    _client: CartIQ | None = PrivateAttr(default=None)
    _tool_name: str = PrivateAttr(default="")

    def _run(self, **kwargs: Any) -> str:
        params = {key: value for key, value in kwargs.items() if value is not None}
        try:
            if self._client is not None:
                result = self._client.request(self._tool_name, params or None)
            else:
                with CartIQ() as client:
                    result = client.request(self._tool_name, params or None)
        except CartIQError as exc:
            result = error_payload(exc)
        return json.dumps(result)


def cartiq_crewai_tools(
    client: CartIQ | None = None,
    only: Iterable[str] | None = None,
) -> list[BaseTool]:
    """Build tools from the specification, optionally selecting unprefixed names.

    Unknown names raise ValueError. The caller retains ownership of a supplied
    client. Otherwise each invocation opens and closes a client using environment
    defaults. Refusals preserve code, message, retry guidance and available
    request diagnostics in JSON text.
    """
    if client is not None and not isinstance(client, CartIQ):
        raise TypeError("client must be a CartIQ instance")
    tools: list[BaseTool] = []
    for schema in select_tools(only):
        tool = CartIQTool(
            name=f"cartiq_{schema.name}",
            description=schema.docstring(),
            args_schema=_build_args_schema(schema),
            env_vars=[
                EnvVar(name="CARTIQ_API_KEY", description="CartIQ API key"),
                EnvVar(
                    name="CARTIQ_MARKET", description="CartIQ market", required=False, default="sg"
                ),
            ],
        )
        tool._client = client
        tool._tool_name = schema.name
        tools.append(tool)
    return tools
