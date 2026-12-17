"""
Tests for the read-only S3 document source. S3 is faked; no network or AWS credentials are used.
"""

import datetime as dt

import pytest
from botocore.exceptions import ClientError

from app.config import get_settings
from app.exceptions import (
    FileTooLargeError,
    ResourceNotFoundError,
    S3AccessError,
    S3NotConfiguredError,
    UnsupportedFileTypeError,
)
from app.services import s3_service

NOW = dt.datetime(2026, 12, 16, tzinfo=dt.timezone.utc)


class FakeBody:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.data


class FakeS3:
    """Minimal stand-in for the boto3 S3 client."""

    def __init__(self, objects=None, error_code=None):
        self.objects = objects or {}
        self.error_code = error_code
        self.gets = 0

    def _fail(self, op):
        raise ClientError({"Error": {"Code": self.error_code, "Message": "x"}}, op)

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        outer = self

        class P:
            def paginate(self, Bucket, Prefix):
                if outer.error_code:
                    outer._fail("ListObjectsV2")
                items = [{"Key": k, "Size": len(v), "LastModified": NOW + dt.timedelta(seconds=i)}
                         for i, (k, v) in enumerate(outer.objects.items()) if k.startswith(Prefix)]
                return [{"Contents": items}, {}]
        return P()

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            self.error_code = "404"
        if self.error_code:
            self._fail("HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, Bucket, Key):
        self.gets += 1
        return {"Body": FakeBody(self.objects[Key])}


@pytest.fixture
def s3(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "S3_BUCKET", "test-bucket")
    monkeypatch.setattr(s, "S3_PREFIX", "inbox/")
    fake = FakeS3({"inbox/a.pdf": b"%PDF-a", "inbox/b.txt": b"hello", "inbox/c.exe": b"x",
                   "inbox/": b"", "other/d.pdf": b"nope"})
    monkeypatch.setattr(s3_service, "get_s3_client", lambda: fake)
    return fake


def test_not_configured(monkeypatch):
    monkeypatch.setattr(get_settings(), "S3_BUCKET", "")
    with pytest.raises(S3NotConfiguredError):
        s3_service.list_documents()
    with pytest.raises(S3NotConfiguredError):
        s3_service.read_document("inbox/a.pdf")


def test_list_filters_and_sorts(s3):
    docs = s3_service.list_documents()
    assert [d["key"] for d in docs] == ["inbox/b.txt", "inbox/a.pdf"]  # newest first; no .exe, no folder, no other/
    assert docs[1]["size_bytes"] == 6


def test_list_respects_limit(s3, monkeypatch):
    monkeypatch.setattr(get_settings(), "S3_LIST_LIMIT", 1)
    assert len(s3_service.list_documents()) == 1


def test_list_access_error(s3):
    s3.error_code = "AccessDenied"
    with pytest.raises(S3AccessError):
        s3_service.list_documents()


def test_read_ok(s3):
    assert s3_service.read_document("inbox/a.pdf") == ("a.pdf", b"%PDF-a")


@pytest.mark.parametrize("key", ["other/d.pdf", "inbox/../secret.pdf", "inbox/sub/", "", "/inbox/a.pdf"])
def test_read_rejects_bad_keys(s3, key):
    with pytest.raises(ResourceNotFoundError):
        s3_service.read_document(key)
    assert s3.gets == 0


def test_read_rejects_unsupported_type(s3):
    with pytest.raises(UnsupportedFileTypeError):
        s3_service.read_document("inbox/c.exe")


def test_read_missing_key_is_not_found(s3):
    with pytest.raises(ResourceNotFoundError):
        s3_service.read_document("inbox/missing.pdf")


def test_read_too_large_checked_before_download(s3, monkeypatch):
    monkeypatch.setattr(get_settings(), "MAX_FILE_SIZE_MB", 0)
    with pytest.raises(FileTooLargeError):
        s3_service.read_document("inbox/a.pdf")
    assert s3.gets == 0


def test_read_access_denied(s3):
    s3.error_code = "AccessDenied"
    with pytest.raises(S3AccessError):
        s3_service.read_document("inbox/a.pdf")


@pytest.mark.asyncio
async def test_routes_require_auth(client):
    assert (await client.get("/api/v1/analysis/s3/documents")).status_code in (401, 403)
    assert (await client.post("/api/v1/analysis/s3", json={"key": "inbox/a.pdf"})).status_code in (401, 403)


@pytest.mark.asyncio
async def test_list_route(client, auth_headers, s3):
    r = await client.get("/api/v1/analysis/s3/documents", headers=auth_headers)
    assert r.status_code == 200
    assert [d["key"] for d in r.json()["items"]] == ["inbox/b.txt", "inbox/a.pdf"]


@pytest.mark.asyncio
async def test_routes_503_when_not_configured(client, auth_headers, monkeypatch):
    monkeypatch.setattr(get_settings(), "S3_BUCKET", "")
    assert (await client.get("/api/v1/analysis/s3/documents", headers=auth_headers)).status_code == 503
    r = await client.post("/api/v1/analysis/s3", headers=auth_headers, json={"key": "inbox/a.pdf"})
    assert r.status_code == 503


@pytest.mark.asyncio
async def test_analyze_route_saves_record(client, auth_headers, s3, monkeypatch):
    from app.models.schemas import AnalysisResult, RiskLevel
    import app.routers.analysis as analysis_router

    async def fake_analyze(text, filename=""):
        assert "hello" in text and filename == "b.txt"
        return AnalysisResult(
            summary="s", overall_risk_score=40, overall_risk_level=RiskLevel.MODERATE,
            recommendation="approve", risk_flags=[], detailed_analysis="d",
            guidelines_checked=0, processing_time_seconds=0.1)

    monkeypatch.setattr(analysis_router, "analyze_document", fake_analyze)
    r = await client.post("/api/v1/analysis/s3", headers=auth_headers, json={"key": "inbox/b.txt"})
    assert r.status_code == 201, r.text
    assert r.json()["filename"] == "b.txt"
    hist = await client.get("/api/v1/analysis/history", headers=auth_headers)
    assert hist.json()["total"] == 1


@pytest.mark.asyncio
async def test_analyze_route_bad_key_404(client, auth_headers, s3):
    r = await client.post("/api/v1/analysis/s3", headers=auth_headers, json={"key": "other/d.pdf"})
    assert r.status_code == 404
    assert s3.gets == 0
