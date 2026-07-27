import pytest

from app.services.retrieval import hybrid


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)


class FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.executed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def execute(self, *args, **kwargs):
        self.executed = True
        return FakeResult(self.rows)


@pytest.mark.anyio
async def test_fetch_document_names_maps_ids_to_filenames(monkeypatch):
    session = FakeSession([("doc-1", "report.pdf"), ("doc-2", "notes.pdf")])
    monkeypatch.setattr(hybrid, "AsyncSessionLocal", lambda: session)

    result = await hybrid._fetch_document_names(["doc-1", "doc-2"])

    assert result == {"doc-1": "report.pdf", "doc-2": "notes.pdf"}


@pytest.mark.anyio
async def test_fetch_document_names_defaults_blank_filename_to_unknown(monkeypatch):
    session = FakeSession([("doc-1", None)])
    monkeypatch.setattr(hybrid, "AsyncSessionLocal", lambda: session)

    assert await hybrid._fetch_document_names(["doc-1"]) == {"doc-1": "Unknown"}


@pytest.mark.anyio
async def test_fetch_document_names_skips_query_when_no_usable_ids(monkeypatch):
    session = FakeSession([])
    monkeypatch.setattr(hybrid, "AsyncSessionLocal", lambda: session)

    assert await hybrid._fetch_document_names([None, ""]) == {}
    assert session.executed is False
