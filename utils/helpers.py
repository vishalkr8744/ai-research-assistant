"""
Miscellaneous helper utilities: file handling, formatting, validation.
"""

from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from utils.logger import setup_logger

logger = setup_logger()


# ── File helpers ──────────────────────────────────────────────────────────────

def format_file_size(size_bytes: int) -> str:
    """
    Convert raw byte count to a human-readable string.

    Args:
        size_bytes: File size in bytes.

    Returns:
        Human-readable string (e.g. "3.2 MB").
    """
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def sanitize_filename(name: str) -> str:
    """
    Strip unsafe characters from a filename.

    Args:
        name: Raw filename string.

    Returns:
        Sanitized filename safe for the OS filesystem.
    """
    name = re.sub(r"[^\w\s\-.]", "_", name)
    name = re.sub(r"\s+", "_", name)
    return name[:200]


def ensure_dir(path: str | Path) -> Path:
    """
    Create directory (and parents) if it does not exist.

    Args:
        path: Target directory path.

    Returns:
        Resolved Path object.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def is_valid_pdf(file_bytes: bytes) -> bool:
    """
    Check if the raw bytes start with the PDF magic number ``%PDF``.

    Args:
        file_bytes: First few bytes of the uploaded file.

    Returns:
        True if valid PDF header detected.
    """
    return file_bytes[:4] == b"%PDF"


# ── Timestamp / formatting helpers ────────────────────────────────────────────

def format_timestamp(dt: Optional[datetime] = None) -> str:
    """
    Format a datetime as a readable string.

    Args:
        dt: datetime object (default: now).

    Returns:
        Formatted string, e.g. "12 Jun 2025, 14:32".
    """
    if dt is None:
        dt = datetime.now()
    return dt.strftime("%d %b %Y, %H:%M")


def estimate_tokens(text: str) -> int:
    """
    Rough token count estimation (≈ words × 1.3).

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    return int(len(text.split()) * 1.3)


def truncate_text(text: str, max_chars: int = 500) -> str:
    """
    Truncate text to *max_chars* and append an ellipsis if needed.

    Args:
        text:      Input string.
        max_chars: Character limit.

    Returns:
        Possibly-truncated string.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


# ── Input validation ──────────────────────────────────────────────────────────

def validate_email(email: str) -> bool:
    """
    Basic email format validation.

    Args:
        email: Email address string.

    Returns:
        True if the format looks valid.
    """
    pattern = r"^[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))


def validate_username(username: str) -> tuple[bool, str]:
    """
    Validate a username: 3–30 alphanumeric/underscore chars.

    Args:
        username: Candidate username.

    Returns:
        Tuple of (is_valid: bool, message: str).
    """
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if len(username) > 30:
        return False, "Username must be at most 30 characters."
    if not re.match(r"^[\w]+$", username):
        return False, "Username can only contain letters, digits, and underscores."
    return True, "Valid username."


# ── Timing helper ─────────────────────────────────────────────────────────────

class Timer:
    """Simple context-manager timer for benchmarking code blocks."""

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        self.elapsed = time.perf_counter() - self._start

    def __str__(self) -> str:
        return f"{self.elapsed:.2f}s"
