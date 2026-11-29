import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient

from medimg.dicom_io import make_secondary_capture
from service.app import create_app
from service.db import DB
from service.inference import Engine, UnsupportedStudy
from service.settings import Settings
from service.worker import poll_once


@pytest.fixture(scope="module")
def engine():
    return Engine.load("does/not/exist.pt", allow_untrained=True)


def _cxr(modality="CR"):
    rng = np.random.default_rng(0)
    return make_secondary_capture(rng.integers(0, 255, (300, 260), dtype=np.uint8), modality=modality)


def test_engine_predicts_scores_and_heatmap(engine):
    p = engine.predict(_cxr())
    assert set(p.scores) == set(engine.labels)
    assert all(0.0 <= v <= 1.0 for v in p.scores.values())
    assert p.display.shape == (300, 260) and p.heatmap.shape == (300, 260, 4)


def test_engine_rejects_ct(engine):
    with pytest.raises(UnsupportedStudy):
        engine.predict(_cxr(modality="CT"))


class FakeOrthanc:
    url = "fake://orthanc"

    def __init__(self):
        self.files = {"inst-1": _cxr(), "inst-2": _cxr("CT")}

    def changes(self, since=0, limit=100):
        if since >= 7:
            return {"Changes": [], "Last": since, "Done": True}
        return {"Changes": [{"ChangeType": "NewInstance", "ID": "inst-1"},
                            {"ChangeType": "StableStudy", "ID": "study-1"}], "Last": 7, "Done": True}

    def study_instances(self, study_id):
        return [{"ID": "inst-1"}, {"ID": "inst-2"}]

    def instance_file(self, iid):
        return self.files[iid]


def test_worker_processes_once_and_is_idempotent(tmp_path, engine):
    db = DB(tmp_path / "t.db")
    orth = FakeOrthanc()
    assert poll_once(db, orth, engine, tmp_path) == 1          # CR processed, CT skipped
    assert poll_once(db, orth, engine, tmp_path) == 0          # cursor + dedupe
    db.set_kv("orthanc_changes_seq", "0")
    assert poll_once(db, orth, engine, tmp_path) == 0          # replay is deduped by instance id
    actions = [a["action"] for a in db.list_audit()]
    assert actions.count("AI_PREDICTION") == 1 and "SKIPPED" in actions


def test_review_api_and_append_only_audit(tmp_path, engine):
    s = Settings(data_dir=str(tmp_path), start_worker=False)
    app = create_app(s, engine=engine, start_worker=False)
    poll_once(app.state.db, FakeOrthanc(), engine, tmp_path)
    c = TestClient(app)

    assert c.get("/api/health").json()["model_version"] == "UNTRAINED-DEV-ONLY"
    items = c.get("/api/predictions?status=pending_review").json()
    assert len(items) == 1
    pid = items[0]["id"]
    assert c.get(f"/api/predictions/{pid}/image").headers["content-type"] == "image/png"
    assert c.get(f"/api/predictions/{pid}/heatmap").status_code == 200

    assert c.post(f"/api/predictions/{pid}/review", json={"action": "maybe", "reviewer": "x"}).status_code == 422
    assert c.post(f"/api/predictions/{pid}/review", json={"action": "approve", "reviewer": ""}).status_code == 422
    assert c.post("/api/predictions/999/review", json={"action": "approve", "reviewer": "dr a"}).status_code == 404

    r = c.post(f"/api/predictions/{pid}/review", json={"action": "reject", "reviewer": "Dr A", "comment": "artefact"})
    assert r.json()["status"] == "rejected"
    log = c.get(f"/api/predictions/{pid}").json()["audit"]
    assert log[0]["action"] == "REJECT" and log[0]["details"]["previous_status"] == "pending_review"

    with pytest.raises(sqlite3.DatabaseError):
        app.state.db.conn.execute("DELETE FROM audit_log")
    with pytest.raises(sqlite3.DatabaseError):
        app.state.db.conn.execute("UPDATE audit_log SET actor = 'someone else'")
