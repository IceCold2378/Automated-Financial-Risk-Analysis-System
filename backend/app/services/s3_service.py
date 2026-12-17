"""
Read-only access to loan documents stored in S3.

Credentials come from the default AWS chain (the instance role on EC2, a profile locally);
nothing secret is stored in settings. The feature is off while S3_BUCKET is empty.
"""

import logging
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.config import get_settings
from app.exceptions import (
    FileTooLargeError,
    ResourceNotFoundError,
    S3AccessError,
    S3NotConfiguredError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)


@lru_cache
def get_s3_client():
    """One shared client (clients are thread safe)."""
    cfg = Config(retries={"total_max_attempts": 3, "mode": "standard"},
                 connect_timeout=5, read_timeout=30)
    return boto3.client("s3", region_name=get_settings().S3_REGION, config=cfg)


def _require_bucket() -> str:
    bucket = get_settings().S3_BUCKET
    if not bucket:
        raise S3NotConfiguredError()
    return bucket


def validate_key(key: str) -> None:
    """Reject keys outside the configured prefix, path tricks, or unsupported types."""
    s = get_settings()
    if not key.startswith(s.S3_PREFIX) or ".." in key or key.endswith("/"):
        raise ResourceNotFoundError("Document")
    ext = key.rsplit(".", 1)[-1].lower() if "." in key else ""
    if ext not in s.ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(key)


def list_documents() -> list[dict]:
    """List supported documents under the prefix, newest first."""
    s, bucket = get_settings(), _require_bucket()
    client, docs = get_s3_client(), []
    try:
        pages = client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=s.S3_PREFIX)
        for page in pages:
            for obj in page.get("Contents", []):
                key = obj["Key"]
                ext = key.rsplit(".", 1)[-1].lower() if "." in key else ""
                if key.endswith("/") or ext not in s.ALLOWED_EXTENSIONS:
                    continue
                docs.append({"key": key, "size_bytes": obj["Size"], "last_modified": obj["LastModified"]})
    except (ClientError, BotoCoreError) as exc:
        logger.error("S3 list failed: %s", exc)
        raise S3AccessError("Could not list documents in S3.") from exc
    docs.sort(key=lambda d: d["last_modified"], reverse=True)
    return docs[: s.S3_LIST_LIMIT]


def read_document(key: str) -> tuple[str, bytes]:
    """Return (filename, bytes) for one object. Checks the size before downloading."""
    s, bucket = get_settings(), _require_bucket()
    validate_key(key)
    client = get_s3_client()
    try:
        head = client.head_object(Bucket=bucket, Key=key)
        if head["ContentLength"] > s.MAX_FILE_SIZE_MB * 1024 * 1024:
            raise FileTooLargeError(s.MAX_FILE_SIZE_MB)
        with client.get_object(Bucket=bucket, Key=key)["Body"] as body:
            data = body.read()
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") in ("404", "NotFound", "NoSuchKey"):
            raise ResourceNotFoundError("Document") from exc
        logger.error("S3 read failed for %s: %s", key, exc)
        raise S3AccessError() from exc
    except BotoCoreError as exc:
        logger.error("S3 read failed for %s: %s", key, exc)
        raise S3AccessError() from exc
    return key.rsplit("/", 1)[-1], data
