"""Authentication helpers (bcrypt password hashing and JWT tokens) for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
from typing import Any, Optional

import bcrypt
import jwt


def resolve_jwt_secret(db_path: Optional[str | Path] = None) -> str:
    """Return JWT signing secret from env var or deterministic >=32-byte fallback."""
    env_secret = os.environ.get("MEMORYMESH_JWT_SECRET")
    if env_secret and len(env_secret) >= 32:
        return env_secret
    if env_secret:
        return hashlib.sha256(env_secret.encode("utf-8")).hexdigest()
    seed = str(Path(db_path).resolve()) if db_path and str(db_path) != ":memory:" else "memorymesh-default-jwt"
    return hashlib.sha256(f"mm-secret:{seed}".encode("utf-8")).hexdigest()


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(
    user_id: str,
    email: str,
    name: str,
    secret: str,
    expires_hours: int = 24,
) -> str:
    """Issue a signed HS256 JWT containing user identity claims."""
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": user_id,
        "email": email,
        "name": name,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=expires_hours)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def decode_access_token(token: str, secret: str) -> dict[str, Any]:
    """Decode and validate a signed HS256 JWT."""
    return jwt.decode(token, secret, algorithms=["HS256"])
