
"""SQLite storage for predictions and an APPEND-ONLY audit log.

The audit log is protected by triggers: UPDATE/DELETE on audit_log abort, so
every AI prediction and every radiologist decision is permanently recorded.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    orthanc_study    TEXT NOT NULL,
    orthanc_instance TEXT NOT NULL UNIQUE,
    study_uid        TEXT,
    modality         TEXT,
    created_at       TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    top_label        TEXT,
    top_score        REAL,
    cam_label        TEXT,
    scores           TEXT NOT NULL,
    thresholds       TEXT NOT NULL,
    flagged          TEXT NOT NULL,
    image_path       TEXT NOT NULL,
    heatmap_path     TEXT NOT NULL,
    lung_mask_path   TEXT,
    status           TEXT NOT NULL DEFAULT 'pending_review'
);

CREATE TABLE IF NOT EXISTS audit_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    at            TEXT NOT NULL,
    prediction_id INTEGER,
    action        TEXT NOT NULL,
    actor         TEXT NOT NULL,
    comment       TEXT,
    model_version TEXT,
    details       TEXT
);

CREATE TABLE IF NOT EXISTS kv (
    k TEXT PRIMARY KEY,
    v TEXT
);

CREATE TRIGGER IF NOT EXISTS audit_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;

CREATE TRIGGER IF NOT EXISTS audit_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;
"""

JSON_COLS = ("scores", "thresholds", "flagged")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(
            str(path),
            check_same_thread=False,
        )

        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()

        with self.lock:
            # Create tables and triggers if they do not exist.
            self.conn.executescript(SCHEMA)

            # Migrate existing databases without deleting records.
            columns = {
                row["name"]
                for row in self.conn.execute(
                    "PRAGMA table_info(predictions)"
                ).fetchall()
            }

            if "lung_mask_path" not in columns:
                self.conn.execute(
                    "ALTER TABLE predictions ADD COLUMN lung_mask_path TEXT"
                )

            self.conn.commit()

    # --- predictions -----------------------------------------------------

    def insert_prediction(self, **p) -> int:
        row = {
            **p,
            "created_at": p.get("created_at") or now(),
        }

        for c in JSON_COLS:
            row[c] = json.dumps(row[c])

        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)

        with self.lock:
            cur = self.conn.execute(
                f"INSERT INTO predictions ({cols}) VALUES ({qs})",
                list(row.values()),
            )

            self.conn.commit()
            return int(cur.lastrowid)

    def _decode(self, r: sqlite3.Row | None) -> dict | None:
        if r is None:
            return None

        d = dict(r)

        for c in JSON_COLS:
            d[c] = json.loads(d[c])

        return d

    def get_prediction(self, pid: int) -> dict | None:
        with self.lock:
            r = self.conn.execute(
                "SELECT * FROM predictions WHERE id = ?",
                (pid,),
            ).fetchone()

        return self._decode(r)

    def list_predictions(
        self,
        status: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        q, args = "SELECT * FROM predictions", []

        if status:
            q, args = q + " WHERE status = ?", [status]

        with self.lock:
            rows = self.conn.execute(
                q + " ORDER BY id DESC LIMIT ?",
                [*args, limit],
            ).fetchall()

        return [self._decode(r) for r in rows]

    def has_instance(self, orthanc_instance: str) -> bool:
        with self.lock:
            return self.conn.execute(
                "SELECT 1 FROM predictions WHERE orthanc_instance = ?",
                (orthanc_instance,),
            ).fetchone() is not None

    def set_status(self, pid: int, status: str) -> None:
        with self.lock:
            self.conn.execute(
                "UPDATE predictions SET status = ? WHERE id = ?",
                (status, pid),
            )
            self.conn.commit()

    # --- audit ------------------------------------------------------------

    def audit(
        self,
        action: str,
        actor: str,
        *,
        prediction_id: int | None = None,
        comment: str | None = None,
        model_version: str | None = None,
        details: dict | None = None,
    ) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO audit_log "
                "(at, prediction_id, action, actor, comment, model_version, details) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    now(),
                    prediction_id,
                    action,
                    actor,
                    comment,
                    model_version,
                    json.dumps(details or {}),
                ),
            )

            self.conn.commit()
            return int(cur.lastrowid)

    def list_audit(
        self,
        prediction_id: int | None = None,
        limit: int = 500,
    ) -> list[dict]:
        q, args = "SELECT * FROM audit_log", []

        if prediction_id is not None:
            q, args = q + " WHERE prediction_id = ?", [prediction_id]

        with self.lock:
            rows = self.conn.execute(
                q + " ORDER BY id DESC LIMIT ?",
                [*args, limit],
            ).fetchall()

        out = []

        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d["details"] or "{}")
            out.append(d)

        return out

    # --- key/value (Orthanc change cursor) --------------------------------

    def get_kv(
        self,
        k: str,
        default: str | None = None,
    ) -> str | None:
        with self.lock:
            r = self.conn.execute(
                "SELECT v FROM kv WHERE k = ?",
                (k,),
            ).fetchone()

        return r["v"] if r else default

    def set_kv(self, k: str, v: str) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT INTO kv (k, v) VALUES (?, ?) "
                "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (k, v),
            )
            self.conn.commit()
