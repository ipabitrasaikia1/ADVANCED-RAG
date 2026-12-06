"""Server-side user authentication and signed JWT session tokens."""

import json
from datetime import UTC, datetime, timedelta

import jwt
from pydantic import BaseModel

from app.config import Settings
from app.core.access_control import get_allowed_collections
from app.core.exceptions import AuthenticationError, ConfigurationError
from app.models.schemas import Role, UserIdentity


class SeedUserRecord(BaseModel):
    """Internal representation of a record in users_seed.json (includes demo password)."""

    username: str
    password: str
    display_name: str
    role: Role
    matters: list[str]

    def to_identity(self) -> UserIdentity:
        """Convert to public UserIdentity with derived accessible collections."""
        return UserIdentity(
            username=self.username,
            display_name=self.display_name,
            role=self.role,
            matters=list(self.matters),
            accessible_collections=get_allowed_collections(self.role),
        )


def load_seed_users(settings: Settings) -> dict[str, SeedUserRecord]:
    """Load all server-side demo accounts from users_seed.json."""
    seed_path = settings.users_seed_path
    if not seed_path.is_file():
        raise ConfigurationError(f"users_seed.json not found at {seed_path}")

    raw = json.loads(seed_path.read_text(encoding="utf-8"))
    records = [SeedUserRecord.model_validate(item) for item in raw]
    return {rec.username: rec for rec in records}


def authenticate_user(username: str, password: str, settings: Settings) -> UserIdentity:
    """Validate username/password against server-side users_seed.json."""
    users = load_seed_users(settings)
    record = users.get(username.strip())
    if record is None or record.password != password:
        raise AuthenticationError("Invalid username or password.")
    return record.to_identity()


def create_access_token(user: UserIdentity, settings: Settings) -> str:
    """Create a signed JWT encoding username, role, and server-side matter assignments."""
    now = datetime.now(UTC)
    expire = now + timedelta(minutes=settings.access_token_expire_minutes)
    payload = {
        "sub": user.username,
        "display_name": user.display_name,
        "role": user.role,
        "matters": user.matters,
        "iat": now,
        "exp": expire,
    }
    secret = settings.jwt_secret_key.get_secret_value()
    return jwt.encode(payload, secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: Settings) -> UserIdentity:
    """Verify JWT signature and derive UserIdentity strictly from the token claims."""
    secret = settings.jwt_secret_key.get_secret_value()
    try:
        payload = jwt.decode(token, secret, algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Session token has expired. Please log in again.") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token.") from exc

    role: Role = payload["role"]
    return UserIdentity(
        username=payload["sub"],
        display_name=payload["display_name"],
        role=role,
        matters=list(payload.get("matters", [])),
        accessible_collections=get_allowed_collections(role),
    )
