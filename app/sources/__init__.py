"""Real TCS source definitions and safe document downloader package."""

from app.sources.document_downloader import (
    DocumentDownloader,
    DocumentDownloadError,
    DownloadItemResult,
    DownloadSummary,
    SourceManifestEntry,
    load_sources_manifest,
)
from app.sources.tcs_sources import (
    TCS_DOCUMENT_SOURCES,
    DocumentCategory,
    DocumentSourceSpec,
    get_tcs_document_sources,
)

__all__ = [
    "DocumentCategory",
    "DocumentDownloadError",
    "DocumentDownloader",
    "DocumentSourceSpec",
    "DownloadItemResult",
    "DownloadSummary",
    "SourceManifestEntry",
    "TCS_DOCUMENT_SOURCES",
    "get_tcs_document_sources",
    "load_sources_manifest",
]
