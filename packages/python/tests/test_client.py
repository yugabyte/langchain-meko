"""The errors a new user hits must say where to get an account or a key, and the key
must never show up in output."""
from __future__ import annotations

import pytest

from langchain_meko import DEFAULT_URL, MekoClient, MekoDatapackNotFound, MekoError
from langchain_meko.client import _status_of, _tool_error, texts


def test_cloud_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEKO_API_KEY", raising=False)
    with pytest.raises(ValueError) as err:
        MekoClient()
    assert "https://cloud.mekodata.ai" in str(err.value) and "Settings → API Keys" in str(err.value)


def test_local_meko_may_run_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEKO_API_KEY", raising=False)
    MekoClient(url="http://127.0.0.1:7777/mcp")


def test_key_from_the_environment_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEKO_API_KEY", "secret-key-123")
    client = MekoClient()
    assert "secret-key-123" not in repr(client)
    assert DEFAULT_URL in repr(client)


class _Resp:
    def __init__(self, code: int) -> None:
        self.status_code = code


class _HTTPError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"HTTP {code}")
        self.response = _Resp(code)


def test_status_is_found_inside_an_exception_group() -> None:
    assert _status_of(BaseExceptionGroup("g", [ValueError("x"), _HTTPError(401)])) == 401
    wrapped = RuntimeError("outer")
    wrapped.__cause__ = _HTTPError(403)
    assert _status_of(wrapped) == 403
    assert _status_of(ValueError("no status")) is None


def test_unknown_datapack_says_where_to_find_one() -> None:
    err = _tool_error("context_search", "datapack dp-9 not found", "dp-9")
    assert isinstance(err, MekoDatapackNotFound)
    assert "dp-9" in str(err) and "https://cloud.mekodata.ai" in str(err)


def test_other_tool_errors_are_plain() -> None:
    err = _tool_error("memory_add", "temporary failure", "dp-1")
    assert type(err) is MekoError


def test_an_argument_rejected_as_plain_text_is_an_error() -> None:
    from langchain_meko.client import _looks_like_rejection

    text = "1 validation error for call[datapack_list]\nagent_id\n  Unexpected keyword argument"
    assert _looks_like_rejection("datapack_list", text)
    assert not _looks_like_rejection("context_search", "Ana mentioned a validation error in her logs")


def test_texts_reads_any_shape_once() -> None:
    found = {"memories": [{"memory": "a"}, {"memory": "a"}], "kb": [{"chunk_text": "b"}], "conv": [{"content": " "}]}
    assert texts(found) == ["a", "b"]
