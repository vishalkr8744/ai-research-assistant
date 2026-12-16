"""
Authentication utilities: password hashing via bcrypt and Streamlit
session-state helpers.
"""

from __future__ import annotations

import bcrypt
import streamlit as st

from utils.logger import setup_logger

logger = setup_logger()


# ── Password helpers ─────────────────────────────────────────────────────────

def hash_password(plain: str) -> str:
    """
    Hash a plain-text password with bcrypt.

    Args:
        plain: Plain-text password string.

    Returns:
        UTF-8 decoded bcrypt hash.
    """
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(plain.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """
    Verify a plain-text password against a stored bcrypt hash.

    Args:
        plain:  Plain-text candidate password.
        hashed: Stored bcrypt hash string.

    Returns:
        True if password matches, False otherwise.
    """
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception as exc:
        logger.error("Password verification error: %s", exc)
        return False


def validate_password_strength(password: str) -> tuple[bool, str]:
    """
    Enforce a minimum password policy.

    Rules:
      - At least 8 characters
      - Contains at least one digit
      - Contains at least one uppercase letter

    Args:
        password: Candidate password.

    Returns:
        Tuple of (is_valid: bool, message: str).
    """
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not any(c.isdigit() for c in password):
        return False, "Password must contain at least one digit."
    if not any(c.isupper() for c in password):
        return False, "Password must contain at least one uppercase letter."
    return True, "Password is strong."


# ── Session-state helpers ─────────────────────────────────────────────────────

def init_session_state() -> None:
    """Initialise all required Streamlit session-state keys."""
    defaults: dict = {
        "authenticated": False,
        "user_id": None,
        "username": None,
        "email": None,
        "current_page": "Dashboard",
        "messages": [],
        "current_conversation_id": None,
        "uploaded_docs": [],
        "research_output": None,
        "vector_store_loaded": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def login_user(user_id: int, username: str, email: str) -> None:
    """
    Persist authenticated user info into Streamlit session state.

    Args:
        user_id:  Database PK of the user.
        username: Display name.
        email:    Email address.
    """
    st.session_state.authenticated = True
    st.session_state.user_id = user_id
    st.session_state.username = username
    st.session_state.email = email
    st.session_state.messages = []
    st.session_state.current_conversation_id = None
    logger.info("User '%s' (id=%s) logged in.", username, user_id)


def logout_user() -> None:
    """Clear all authentication-related session state."""
    keys = [
        "authenticated", "user_id", "username", "email",
        "messages", "current_conversation_id",
        "uploaded_docs", "research_output", "vector_store_loaded",
    ]
    for key in keys:
        if key in st.session_state:
            del st.session_state[key]
    logger.info("User logged out — session cleared.")


def is_authenticated() -> bool:
    """Return True if a user is currently logged in."""
    return st.session_state.get("authenticated", False)
