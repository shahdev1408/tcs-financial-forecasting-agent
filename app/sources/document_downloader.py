"""Safe, idempotent HTTP document downloader with checksum and validation guards."""

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx2
from pydantic import BaseModel, Field

from app.sources.tcs_sources import DocumentSourceSpec
from app.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
DEFAULT_MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class DocumentDownloadError(Exception):
    """Raised when downloading or validating a remote source document fails."""


class SourceManifestEntry(BaseModel):
    """Metadata persisted in data/sources_manifest.json for traceability."""

    company: str
    quarter: str
    document_type: str
    title: str
    source_url: str
    local_filename: str
    local_path: str
    sha256: str
    size_bytes: int
    content_type: str | None = None
    retrieved_at: datetime


class DownloadItemResult(BaseModel):
    """Outcome for a single source document acquisition attempt."""

    local_filename: str
    quarter: str
    document_type: str
    source_url: str
    status: Literal["downloaded", "skipped_unchanged", "updated", "failed"]
    sha256: str | None = None
    size_bytes: int | None = None
    error: str | None = None


class DownloadSummary(BaseModel):
    """Aggregate report for a TCS document acquisition run."""

    discovered: int = 0
    downloaded: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    failed: int = 0
    manifest_path: str = ""
    results: list[DownloadItemResult] = Field(default_factory=list)


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sources_manifest(manifest_path: Path) -> dict[str, SourceManifestEntry]:
    """Load persisted source manifest keyed by local_filename."""
    if not manifest_path.exists():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries: dict[str, SourceManifestEntry] = {}
        for key, item in raw.items():
            entries[key] = SourceManifestEntry.model_validate(item)
        return entries
    except Exception:
        return {}


def save_sources_manifest(
    manifest_path: Path, entries: dict[str, SourceManifestEntry]
) -> None:
    """Persist source manifest JSON safely."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        k: v.model_dump(mode="json") for k, v in sorted(entries.items())
    }
    manifest_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")


def _validate_pdf_payload(
    content: bytes,
    content_type: str | None,
    filename: str,
    max_file_size_bytes: int,
) -> None:
    if not content:
        raise DocumentDownloadError(f"Empty response body for '{filename}'.")
    if len(content) > max_file_size_bytes:
        raise DocumentDownloadError(
            f"Downloaded file '{filename}' exceeds max size ({len(content)} > {max_file_size_bytes} bytes)."
        )
    if filename.lower().endswith(".pdf"):
        if content_type and "html" in content_type.lower():
            raise DocumentDownloadError(
                f"Expected PDF for '{filename}' but received content-type '{content_type}'."
            )
        if not content.lstrip().startswith(b"%PDF-"):
            raise DocumentDownloadError(
                f"Invalid PDF payload for '{filename}' (missing %PDF- header)."
            )


class DocumentDownloader:
    """Downloads real TCS documents safely with retries, checksums, and validation."""

    def __init__(
        self,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
        user_agent: str = DEFAULT_USER_AGENT,
        http_client: httpx2.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_file_size_bytes = max_file_size_bytes
        self.user_agent = user_agent
        self._external_client = http_client

    def _fetch_bytes(self, spec: DocumentSourceSpec) -> tuple[bytes, str | None]:
        """Download bytes from spec.source_url with retry/backoff on transient failures."""
        headers = {"User-Agent": self.user_agent}
        last_error: Exception | None = None

        def _do_request(client: httpx2.Client) -> tuple[bytes, str | None]:
            response = client.get(spec.source_url, headers=headers)
            if response.status_code != 200:
                raise DocumentDownloadError(
                    f"HTTP {response.status_code} downloading '{spec.local_filename}'."
                )
            content_len = response.headers.get("content-length")
            if content_len and content_len.isdigit():
                if int(content_len) > self.max_file_size_bytes:
                    raise DocumentDownloadError(
                        f"Remote file '{spec.local_filename}' exceeds max size ({content_len} bytes)."
                    )
            ctype = response.headers.get("content-type")
            _validate_pdf_payload(
                content=response.content,
                content_type=ctype,
                filename=spec.local_filename,
                max_file_size_bytes=self.max_file_size_bytes,
            )
            return response.content, ctype

        for attempt in range(1, self.max_retries + 1):
            try:
                if self._external_client is not None:
                    return _do_request(self._external_client)
                with httpx2.Client(
                    follow_redirects=True,
                    timeout=self.timeout_seconds,
                ) as client:
                    return _do_request(client)
            except DocumentDownloadError as exc:
                last_error = exc
                # Retry only transient HTTP statuses (408/429/5xx)
                msg = str(exc)
                is_retryable_http = any(
                    f"HTTP {code} " in msg for code in _RETRYABLE_STATUS_CODES
                )
                if not is_retryable_http or attempt >= self.max_retries:
                    raise
            except (httpx2.TimeoutException, httpx2.TransportError) as exc:
                last_error = DocumentDownloadError(
                    f"Network error downloading '{spec.local_filename}': {type(exc).__name__}"
                )
                if attempt >= self.max_retries:
                    raise last_error from exc

            time.sleep(min(2.0 ** (attempt - 1), 4.0))

        assert last_error is not None
        raise last_error

    def download_all(
        self,
        sources: list[DocumentSourceSpec],
        financial_raw_dir: Path,
        earnings_raw_dir: Path,
        manifest_path: Path,
        force: bool = False,
    ) -> DownloadSummary:
        """Download configured sources into appropriate raw directories safely."""
        summary = DownloadSummary(
            discovered=len(sources),
            manifest_path=str(manifest_path),
        )
        manifest = load_sources_manifest(manifest_path)

        for spec in sources:
            target_dir = (
                financial_raw_dir
                if spec.document_type == "financial_report"
                else earnings_raw_dir
            )
            target_dir.mkdir(parents=True, exist_ok=True)
            target_file = target_dir / spec.local_filename

            existing_entry = manifest.get(spec.local_filename)
            if (
                not force
                and target_file.exists()
                and target_file.stat().st_size > 0
                and existing_entry is not None
            ):
                local_sha = compute_file_sha256(target_file)
                if (
                    local_sha == existing_entry.sha256
                    and existing_entry.source_url == spec.source_url
                ):
                    summary.skipped_unchanged += 1
                    summary.results.append(
                        DownloadItemResult(
                            local_filename=spec.local_filename,
                            quarter=spec.quarter,
                            document_type=spec.document_type,
                            source_url=spec.source_url,
                            status="skipped_unchanged",
                            sha256=local_sha,
                            size_bytes=target_file.stat().st_size,
                        )
                    )
                    continue

            try:
                content, ctype = self._fetch_bytes(spec)
                new_sha = compute_bytes_sha256(content)

                if target_file.exists() and not force:
                    current_sha = compute_file_sha256(target_file)
                    if current_sha == new_sha:
                        manifest[spec.local_filename] = SourceManifestEntry(
                            company=spec.company,
                            quarter=spec.quarter,
                            document_type=spec.document_type,
                            title=spec.title,
                            source_url=spec.source_url,
                            local_filename=spec.local_filename,
                            local_path=str(target_file),
                            sha256=new_sha,
                            size_bytes=len(content),
                            content_type=ctype,
                            retrieved_at=datetime.now(timezone.utc),
                        )
                        summary.skipped_unchanged += 1
                        summary.results.append(
                            DownloadItemResult(
                                local_filename=spec.local_filename,
                                quarter=spec.quarter,
                                document_type=spec.document_type,
                                source_url=spec.source_url,
                                status="skipped_unchanged",
                                sha256=new_sha,
                                size_bytes=len(content),
                            )
                        )
                        continue

                was_existing = target_file.exists()
                target_file.write_bytes(content)

                manifest[spec.local_filename] = SourceManifestEntry(
                    company=spec.company,
                    quarter=spec.quarter,
                    document_type=spec.document_type,
                    title=spec.title,
                    source_url=spec.source_url,
                    local_filename=spec.local_filename,
                    local_path=str(target_file),
                    sha256=new_sha,
                    size_bytes=len(content),
                    content_type=ctype,
                    retrieved_at=datetime.now(timezone.utc),
                )

                item_status: Literal["downloaded", "updated"] = (
                    "updated" if was_existing else "downloaded"
                )
                if item_status == "updated":
                    summary.updated += 1
                else:
                    summary.downloaded += 1

                summary.results.append(
                    DownloadItemResult(
                        local_filename=spec.local_filename,
                        quarter=spec.quarter,
                        document_type=spec.document_type,
                        source_url=spec.source_url,
                        status=item_status,
                        sha256=new_sha,
                        size_bytes=len(content),
                    )
                )
                logger.info(
                    "Acquired TCS source document",
                    extra={
                        "local_filename": spec.local_filename,
                        "quarter": spec.quarter,
                        "document_type": spec.document_type,
                        "sha256": new_sha[:12],
                    },
                )
            except Exception as exc:
                summary.failed += 1
                summary.results.append(
                    DownloadItemResult(
                        local_filename=spec.local_filename,
                        quarter=spec.quarter,
                        document_type=spec.document_type,
                        source_url=spec.source_url,
                        status="failed",
                        error=str(exc),
                    )
                )
                logger.error(
                    "Failed to acquire TCS source document",
                    extra={
                        "local_filename": spec.local_filename,
                        "quarter": spec.quarter,
                        "error": str(exc),
                    },
                )

        save_sources_manifest(manifest_path, manifest)
        return summary
