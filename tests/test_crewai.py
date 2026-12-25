# mypy: disable-error-code="import-not-found"
"""Exercise real CrewAI tools with no model or network calls."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any

import pytest

from cartiq import TOOLS
from cartiq.integrations._schemas import select_tools

from .conftest import Recorder, make, refusal, reply

os.environ["CREWAI_TELEMETRY_DISABLED"] = "true"
pytest.importorskip("crewai")
from crewai.tools import BaseTool

from cartiq.integrations.crewai import cartiq_crewai_tools


@pytest.fixture(autouse=True)
def deny_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def denied(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("CrewAI tool tests must not connect to the network")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)


def test_factory_metadata_and_selection() -> None:
    tools = cartiq_crewai_tools()
    assert len(tools) == len(TOOLS)
    for tool, schema in zip(tools, select_tools(None), strict=True):
        assert isinstance(tool, BaseTool)
        assert tool.name == f"cartiq_{schema.name}"
        assert schema.docstring() in tool.description
        assert set(tool.args_schema.model_fields) == {p.name for p in schema.params}
        for param in schema.params:
            field = tool.args_schema.model_fields[param.name]
            assert field.is_required() == param.required
            assert field.description == param.doc_description()
        assert {var.name for var in tool.env_vars} == {"CARTIQ_API_KEY", "CARTIQ_MARKET"}
    assert [t.name for t in cartiq_crewai_tools(only=["product", "search", "product"])] == [
        "cartiq_product",
        "cartiq_search",
    ]
    assert cartiq_crewai_tools(only=[]) == []
    with pytest.raises(ValueError):
        cartiq_crewai_tools(only=["unknown"])


def test_run_dispatches_and_preserves_client_ownership() -> None:
    rec = Recorder(reply({"hits": []}), reply({"sku_id": "s1"}))
    with make(rec) as client:
        search, product = cartiq_crewai_tools(client, only=["search", "product"])
        assert json.loads(search.run(q="kettle", limit=3)) == {"hits": []}
        assert rec.last.url.path == "/markets/sg/v1/search"
        assert dict(rec.last.url.params) == {"q": "kettle", "limit": "3"}
        assert json.loads(product.run(sku_id="s1")) == {"sku_id": "s1"}
        assert rec.last.url.path == "/markets/sg/v1/product"
        assert rec.last.url.params["sku_id"] == "s1"


@pytest.mark.parametrize("kwargs", [{}, {"q": "x", "limit": 0}, {"q": "x", "extra": 1}])
def test_framework_validates_before_http(kwargs: dict[str, Any]) -> None:
    rec = Recorder()
    with make(rec) as client:
        tool = cartiq_crewai_tools(client, only=["search"])[0]
        with pytest.raises(ValueError):
            tool.run(**kwargs)
    assert rec.requests == []


def test_refusal_preserves_retry_and_request_diagnostics() -> None:
    rec = Recorder(refusal("rate_limited", 429, {"retry-after": "2", "x-request-id": "req-1"}))
    with make(rec, max_retries=0) as client:
        tool = cartiq_crewai_tools(client, only=["product"])[0]
        assert json.loads(tool.run(sku_id="missing")) == {
            "error": {
                "code": "rate_limited",
                "message": "refused: rate_limited",
                "retry": "after_header",
                "retry_after": 2.0,
                "request_id": "req-1",
            }
        }


def test_base_import_does_not_load_optional_dependencies() -> None:
    script = """
import importlib.abc
import sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'crewai', 'pydantic', 'langchain_core'}:
            raise AssertionError('optional dependency imported: ' + fullname)
sys.meta_path.insert(0, Block())
import cartiq
assert 'crewai' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_default_client_is_lazy_scoped_and_uses_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from .conftest import BASE

    rec = Recorder(reply({"hard_facets": []}))
    monkeypatch.setenv("CARTIQ_API_KEY", "test-env-key")
    monkeypatch.setenv("CARTIQ_MARKET", "sg")
    monkeypatch.setenv("CARTIQ_API_URL", BASE)
    created: list[httpx.Client] = []
    real_client = httpx.Client

    def tracked(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(rec)
        http = real_client(*args, **kwargs)
        created.append(http)
        return http

    monkeypatch.setattr(httpx, "Client", tracked)
    tool = cartiq_crewai_tools(only=["describe"])[0]
    assert created == []
    assert json.loads(tool.run()) == {"hard_facets": []}
    assert len(created) == 1
    assert created[0].is_closed
    assert rec.last.headers["authorization"] == "Bearer test-env-key"
