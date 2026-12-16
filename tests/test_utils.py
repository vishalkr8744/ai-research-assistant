"""Unit tests for utility functions."""
import pytest
from utils.helpers import (
    format_file_size, sanitize_filename, validate_email,
    validate_username, estimate_tokens, truncate_text
)
from utils.auth import hash_password, verify_password, validate_password_strength


class TestHelpers:
    def test_format_file_size_bytes(self):
        assert format_file_size(512) == "512.0 B"

    def test_format_file_size_kb(self):
        assert "KB" in format_file_size(2048)

    def test_format_file_size_mb(self):
        assert "MB" in format_file_size(2 * 1024 * 1024)

    def test_sanitize_filename(self):
        result = sanitize_filename("my file (1).pdf")
        assert " " not in result

    def test_validate_email_valid(self):
        assert validate_email("user@example.com") is True

    def test_validate_email_invalid(self):
        assert validate_email("not-an-email") is False

    def test_validate_username_valid(self):
        ok, _ = validate_username("vishal_123")
        assert ok is True

    def test_validate_username_too_short(self):
        ok, _ = validate_username("ab")
        assert ok is False

    def test_estimate_tokens(self):
        tokens = estimate_tokens("hello world foo bar")
        assert tokens > 0

    def test_truncate_text(self):
        text = "a" * 1000
        result = truncate_text(text, max_chars=100)
        assert len(result) <= 105  # Allow for ellipsis


class TestAuth:
    def test_hash_and_verify(self):
        pw = "SecurePass1"
        hashed = hash_password(pw)
        assert verify_password(pw, hashed) is True

    def test_wrong_password(self):
        hashed = hash_password("SecurePass1")
        assert verify_password("WrongPass1", hashed) is False

    def test_password_strength_weak(self):
        ok, _ = validate_password_strength("short")
        assert ok is False

    def test_password_strength_no_digit(self):
        ok, _ = validate_password_strength("NoDigitPass")
        assert ok is False

    def test_password_strength_strong(self):
        ok, _ = validate_password_strength("StrongPass1")
        assert ok is True
