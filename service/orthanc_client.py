"""Thin client for the Orthanc REST API (https://orthanc.uclouvain.be/book/users/rest.html)."""
from __future__ import annotations

import requests


class OrthancClient:
    def __init__(self, url: str, user: str | None = None, password: str | None = None, timeout: float = 30.0):
        self.url = url.rstrip("/")
        self.s = requests.Session()
        if user:
            self.s.auth = (user, password or "")
        self.timeout = timeout

    def _get(self, path: str, **params):
        r = self.s.get(f"{self.url}{path}", params=params or None, timeout=self.timeout)
        r.raise_for_status()
        return r

    def system(self) -> dict:
        return self._get("/system").json()

    def changes(self, since: int = 0, limit: int = 100) -> dict:
        """{"Changes": [{"ChangeType", "ID", "ResourceType", "Seq", ...}], "Last": int, "Done": bool}"""
        return self._get("/changes", since=since, limit=limit).json()

    def study_instances(self, study_id: str) -> list[dict]:
        return self._get(f"/studies/{study_id}/instances").json()

    def instance_file(self, instance_id: str) -> bytes:
        return self._get(f"/instances/{instance_id}/file").content

    def upload(self, dicom: bytes) -> dict:
        r = self.s.post(f"{self.url}/instances", data=dicom, headers={"Content-Type": "application/dicom"},
                        timeout=self.timeout)
        r.raise_for_status()
        return r.json()
