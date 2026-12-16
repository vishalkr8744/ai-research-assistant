"""
DatabaseManager — single interface for all SQLite persistence.

Uses SQLAlchemy's session context-manager pattern so callers never
need to touch sessions directly.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base, Conversation, Document, Message, User
from utils.logger import setup_logger

logger = setup_logger()


class DatabaseManager:
    """Manages the SQLite database connection and all CRUD operations."""

    def __init__(self, db_path: str = "database/research_assistant.db") -> None:
        """
        Initialise the engine and session factory.

        Args:
            db_path: Relative path to the SQLite file.
        """
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        db_url = f"sqlite:///{db_path}"
        self._engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            echo=False,
        )
        self._SessionLocal = sessionmaker(
            bind=self._engine, autocommit=False, autoflush=False
        )
        logger.info("DatabaseManager initialised → %s", db_url)

    def init_db(self) -> None:
        """Create all tables if they do not already exist."""
        Base.metadata.create_all(bind=self._engine)
        logger.info("Database tables verified / created.")

    @contextmanager
    def _session(self) -> Generator[Session, None, None]:
        """Yield a transactional session; auto-rollback on error."""
        session: Session = self._SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.error("DB transaction failed: %s", exc)
            raise
        finally:
            session.close()

    # ── User CRUD ─────────────────────────────────────────────────────────────

    def create_user(self, username: str, email: str, password_hash: str) -> Optional[User]:
        """
        Insert a new user row.

        Returns:
            The newly created User, or None if username/email already exists.
        """
        try:
            with self._session() as s:
                user = User(username=username, email=email, password_hash=password_hash)
                s.add(user)
                s.flush()
                s.refresh(user)
                uid = user.id
            logger.info("Created user '%s' (id=%s).", username, uid)
            return self.get_user_by_id(uid)
        except Exception as exc:
            logger.error("create_user failed: %s", exc)
            return None

    def get_user_by_username(self, username: str) -> Optional[User]:
        """Fetch a user by their unique username."""
        with self._SessionLocal() as s:
            return s.query(User).filter(User.username == username).first()

    def get_user_by_email(self, email: str) -> Optional[User]:
        """Fetch a user by their unique email address."""
        with self._SessionLocal() as s:
            return s.query(User).filter(User.email == email).first()

    def get_user_by_id(self, user_id: int) -> Optional[User]:
        """Fetch a user by primary key."""
        with self._SessionLocal() as s:
            return s.query(User).filter(User.id == user_id).first()

    def user_exists(self, username: str, email: str) -> bool:
        """Return True if either username or email is already taken."""
        with self._SessionLocal() as s:
            return (
                s.query(User)
                .filter((User.username == username) | (User.email == email))
                .first()
                is not None
            )

    # ── Conversation CRUD ─────────────────────────────────────────────────────

    def create_conversation(self, user_id: int, title: str = "New Conversation") -> Optional[Conversation]:
        """Create a new conversation for the given user."""
        try:
            with self._session() as s:
                conv = Conversation(user_id=user_id, title=title)
                s.add(conv)
                s.flush()
                s.refresh(conv)
                cid = conv.id
            return self.get_conversation_by_id(cid)
        except Exception as exc:
            logger.error("create_conversation failed: %s", exc)
            return None

    def get_conversation_by_id(self, conv_id: int) -> Optional[Conversation]:
        """Fetch a conversation by its primary key."""
        with self._SessionLocal() as s:
            return s.query(Conversation).filter(Conversation.id == conv_id).first()

    def get_conversations_for_user(self, user_id: int) -> list[Conversation]:
        """Return all conversations for a user, newest first."""
        with self._SessionLocal() as s:
            return (
                s.query(Conversation)
                .filter(Conversation.user_id == user_id)
                .order_by(Conversation.updated_at.desc())
                .all()
            )

    def update_conversation_title(self, conv_id: int, title: str) -> bool:
        """Rename a conversation."""
        try:
            with self._session() as s:
                conv = s.query(Conversation).filter(Conversation.id == conv_id).first()
                if conv:
                    conv.title = title
                    conv.updated_at = datetime.utcnow()
            return True
        except Exception:
            return False

    def delete_conversation(self, conv_id: int) -> bool:
        """Delete a conversation and all its messages."""
        try:
            with self._session() as s:
                conv = s.query(Conversation).filter(Conversation.id == conv_id).first()
                if conv:
                    s.delete(conv)
            return True
        except Exception:
            return False

    def touch_conversation(self, conv_id: int) -> None:
        """Update the `updated_at` timestamp of a conversation."""
        try:
            with self._session() as s:
                conv = s.query(Conversation).filter(Conversation.id == conv_id).first()
                if conv:
                    conv.updated_at = datetime.utcnow()
        except Exception:
            pass

    # ── Message CRUD ─────────────────────────────────────────────────────────

    def add_message(self, conv_id: int, role: str, content: str) -> Optional[Message]:
        """Append a message to the specified conversation."""
        try:
            with self._session() as s:
                msg = Message(conversation_id=conv_id, role=role, content=content)
                s.add(msg)
                s.flush()
                s.refresh(msg)
                mid = msg.id
            self.touch_conversation(conv_id)
            return self.get_message_by_id(mid)
        except Exception as exc:
            logger.error("add_message failed: %s", exc)
            return None

    def get_message_by_id(self, msg_id: int) -> Optional[Message]:
        with self._SessionLocal() as s:
            return s.query(Message).filter(Message.id == msg_id).first()

    def get_messages_for_conversation(self, conv_id: int) -> list[Message]:
        """Return all messages in a conversation, chronologically."""
        with self._SessionLocal() as s:
            return (
                s.query(Message)
                .filter(Message.conversation_id == conv_id)
                .order_by(Message.created_at.asc())
                .all()
            )

    # ── Document CRUD ─────────────────────────────────────────────────────────

    def add_document(
        self,
        user_id: int,
        filename: str,
        file_path: str,
        file_size: int = 0,
        chunk_count: int = 0,
        page_count: int = 0,
    ) -> Optional[Document]:
        """Record a newly uploaded document."""
        try:
            with self._session() as s:
                doc = Document(
                    user_id=user_id,
                    filename=filename,
                    file_path=file_path,
                    file_size=file_size,
                    chunk_count=chunk_count,
                    page_count=page_count,
                )
                s.add(doc)
                s.flush()
                s.refresh(doc)
                did = doc.id
            return self.get_document_by_id(did)
        except Exception as exc:
            logger.error("add_document failed: %s", exc)
            return None

    def get_document_by_id(self, doc_id: int) -> Optional[Document]:
        with self._SessionLocal() as s:
            return s.query(Document).filter(Document.id == doc_id).first()

    def get_documents_for_user(self, user_id: int) -> list[Document]:
        """Return all documents uploaded by a user, newest first."""
        with self._SessionLocal() as s:
            return (
                s.query(Document)
                .filter(Document.user_id == user_id)
                .order_by(Document.uploaded_at.desc())
                .all()
            )

    def delete_document(self, doc_id: int) -> bool:
        """Delete a document record from the database."""
        try:
            with self._session() as s:
                doc = s.query(Document).filter(Document.id == doc_id).first()
                if doc:
                    s.delete(doc)
            return True
        except Exception:
            return False

    def get_user_stats(self, user_id: int) -> dict:
        """
        Return a summary dict with key stats for the dashboard.

        Returns:
            dict with keys: total_docs, total_chunks, total_pages,
                            total_conversations, total_messages.
        """
        with self._SessionLocal() as s:
            docs = s.query(Document).filter(Document.user_id == user_id).all()
            convs = s.query(Conversation).filter(Conversation.user_id == user_id).all()
            conv_ids = [c.id for c in convs]
            msg_count = (
                s.query(Message)
                .filter(Message.conversation_id.in_(conv_ids))
                .count()
                if conv_ids
                else 0
            )
            return {
                "total_docs": len(docs),
                "total_chunks": sum(d.chunk_count for d in docs),
                "total_pages": sum(d.page_count for d in docs),
                "total_conversations": len(convs),
                "total_messages": msg_count,
            }
