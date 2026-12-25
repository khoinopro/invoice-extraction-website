from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from app.config import settings


class StorageBackend(ABC):
    """Storage abstraction (Supabase Storage for MVP, swappable to AWS S3)."""

    @abstractmethod
    def put_bytes(self, path: str, data: bytes, content_type: str) -> str:
        """Upload raw bytes to storage and return the canonical path."""

    @abstractmethod
    def get_bytes(self, path: str) -> bytes:
        """Download raw bytes from storage."""

    @abstractmethod
    def signed_url(self, path: str, expires_in: int = 900) -> str:
        """Create a short-lived signed download URL (default 15 min)."""

    @abstractmethod
    def delete(self, path: str) -> None:
        """Delete an object from storage."""


class SupabaseStorageBackend(StorageBackend):
    def __init__(
        self,
        *,
        supabase_url: str | None = None,
        service_role_key: str | None = None,
        bucket: str | None = None,
    ) -> None:
        self._base = (supabase_url or settings.supabase_url).rstrip("/")
        self._key = service_role_key or settings.supabase_service_role_key
        self._bucket = bucket or settings.supabase_storage_bucket

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"apikey": self._key}
        # Modern sb_secret_ keys are not JWTs; only send Bearer for legacy JWT service_role keys
        if not self._key.startswith("sb_"):
            headers["Authorization"] = f"Bearer {self._key}"
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def put_bytes(self, path: str, data: bytes, content_type: str) -> str:
        url = f"{self._base}/storage/v1/object/{self._bucket}/{path.lstrip('/')}"
        headers = self._headers(content_type)
        headers["x-upsert"] = "true"
        resp = httpx.post(url, content=data, headers=headers, timeout=30.0)
        resp.raise_for_status()
        return path

    def get_bytes(self, path: str) -> bytes:
        url = f"{self._base}/storage/v1/object/{self._bucket}/{path.lstrip('/')}"
        resp = httpx.get(url, headers=self._headers(), timeout=30.0)
        resp.raise_for_status()
        return resp.content

    def signed_url(self, path: str, expires_in: int = 900) -> str:
        url = f"{self._base}/storage/v1/object/sign/{self._bucket}/{path.lstrip('/')}"
        resp = httpx.post(
            url,
            json={"expiresIn": expires_in},
            headers=self._headers("application/json"),
            timeout=15.0,
        )
        resp.raise_for_status()
        signed = str(resp.json()["signedURL"])
        return f"{self._base}/storage/v1{signed}" if signed.startswith("/") else signed

    def delete(self, path: str) -> None:
        url = f"{self._base}/storage/v1/object/{self._bucket}"
        resp = httpx.request(
            "DELETE",
            url,
            json={"prefixes": [path.lstrip("/")]},
            headers=self._headers("application/json"),
            timeout=15.0,
        )
        resp.raise_for_status()


class InMemoryStorageBackend(StorageBackend):
    """Test double for unit and integration tests."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str]] = {}

    def put_bytes(self, path: str, data: bytes, content_type: str) -> str:
        self.objects[path] = (data, content_type)
        return path

    def get_bytes(self, path: str) -> bytes:
        return self.objects[path][0]

    def signed_url(self, path: str, expires_in: int = 900) -> str:
        return f"https://storage.local/signed/{path}?exp={expires_in}"

    def delete(self, path: str) -> None:
        self.objects.pop(path, None)
