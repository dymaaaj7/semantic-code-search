import hashlib
import hmac
import os


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password with PBKDF2 and a random salt."""
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000)
    return salt.hex() + ":" + digest.hex()


def verify_password(password: str, stored: str) -> bool:
    salt_hex, _ = stored.split(":")
    candidate = hash_password(password, bytes.fromhex(salt_hex))
    return hmac.compare_digest(candidate, stored)


class SessionManager:
    """Keeps track of logged-in users."""

    def __init__(self):
        self._sessions = {}

    def login(self, user_id: int) -> str:
        token = os.urandom(16).hex()
        self._sessions[token] = user_id
        return token

    def logout(self, token: str) -> None:
        self._sessions.pop(token, None)
