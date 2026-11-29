
"""FastAPI backend for the radiologist review UI.

    uvicorn service.app:app --reload --port 8000

Env vars: see service/settings.py. Docs at http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from medimg import DISCLAIMER
from service.db import DB
from service.orthanc_client import OrthancClient
from service.settings import Settings
from service.worker import poll_once, worker_loop

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

STATUS = {"approve": "approved", "reject": "rejected"}


class ReviewIn(BaseModel):
    action: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1, max_length=100)
    comment: str | None = Field(default=None, max_length=2000)


def _public(p: dict) -> dict:
    p = {
        k: v for k, v in p.items()
        if k not in ("image_path", "heatmap_path", "lung_mask_path")
    }
    p["image_url"] = f"/api/predictions/{p['id']}/image"
    p["heatmap_url"] = f"/api/predictions/{p['id']}/heatmap"
    p["lung_mask_url"] = f"/api/predictions/{p['id']}/lung-mask"
    return p


def create_app(
    settings: Settings | None = None,
    engine=None,
    start_worker: bool | None = None,
) -> FastAPI:
    s = settings or Settings.from_env()
    run_worker = s.start_worker if start_worker is None else start_worker

    db = DB(s.db_path)

    state: dict = {
        "engine": engine,
        "orthanc": None,
        "last_poll_ok": None,
        "last_error": None,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop, thread = threading.Event(), None

        if run_worker:
            if state["engine"] is None:
                from service.inference import Engine

                state["engine"] = Engine.load(
                    s.model_path,
                    s.lung_seg_model_path,
                    s.device,
                    s.allow_untrained,
                )

            state["orthanc"] = OrthancClient(
                s.orthanc_url,
                s.orthanc_user,
                s.orthanc_password,
            )

            thread = threading.Thread(
                target=worker_loop,
                daemon=True,
                args=(
                    stop,
                    db,
                    state["orthanc"],
                    state["engine"],
                    s.data_dir,
                    s.poll_seconds,
                    state,
                ),
            )
            thread.start()

        yield

        stop.set()
        if thread:
            thread.join(timeout=5)

    swagger_dir = os.environ.get("SWAGGER_UI_DIR")

    app = FastAPI(
        title="medimg review API",
        description=DISCLAIMER,
        lifespan=lifespan,
        docs_url=None if swagger_dir else "/docs",
    )

    if swagger_dir:
        app.mount(
            "/_swagger",
            StaticFiles(directory=swagger_dir),
            name="swagger",
        )

        @app.get("/docs", include_in_schema=False)
        def docs():
            return get_swagger_ui_html(
                openapi_url="/openapi.json",
                title="medimg review API — docs",
                swagger_js_url="/_swagger/swagger-ui-bundle.js",
                swagger_css_url="/_swagger/swagger-ui.css",
            )

    app.state.db = db
    app.state.settings = s
    app.state.runtime = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            o.strip()
            for o in s.cors_origins.split(",")
            if o.strip()
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get(pid: int) -> dict:
        p = db.get_prediction(pid)

        if p is None:
            raise HTTPException(
                404,
                f"prediction {pid} not found",
            )

        return p

    @app.get("/api/health")
    def health():
        eng = state["engine"]

        return {
            "ok": True,
            "disclaimer": DISCLAIMER,
            "model_version": getattr(eng, "version", None),
            "labels": getattr(eng, "labels", None),
            "worker": run_worker,
            "last_poll_ok": state["last_poll_ok"],
            "last_error": state["last_error"],
        }

    @app.get("/api/predictions")
    def list_predictions(status: str | None = None, limit: int = 200):
        return [
            _public(p)
            for p in db.list_predictions(status, limit)
        ]

    @app.get("/api/predictions/{pid}")
    def get_prediction(pid: int):
        return _public(_get(pid)) | {
            "audit": db.list_audit(pid)
        }

    @app.get("/api/predictions/{pid}/image")
    def image(pid: int):
        path = Path(_get(pid)["image_path"])

        if not path.is_file():
            raise HTTPException(404, "Original image not found")

        return FileResponse(path, media_type="image/png")

    @app.get("/api/predictions/{pid}/heatmap")
    def heatmap(pid: int):
        path = Path(_get(pid)["heatmap_path"])

        if not path.is_file():
            raise HTTPException(404, "Heatmap not found")

        return FileResponse(path, media_type="image/png")

    @app.get("/api/predictions/{pid}/lung-mask")
    def lung_mask(pid: int):
        path_value = _get(pid).get("lung_mask_path")

        if not path_value:
            raise HTTPException(404, "Lung mask not available")

        path = Path(path_value)

        if not path.is_file():
            raise HTTPException(404, "Lung mask file not found")

        return FileResponse(path, media_type="image/png")

    @app.post("/api/predictions/{pid}/review")
    def review(pid: int, body: ReviewIn):
        p = _get(pid)
        new_status = STATUS[body.action]

        db.set_status(pid, new_status)

        db.audit(
            body.action.upper(),
            body.reviewer.strip(),
            prediction_id=pid,
            comment=body.comment,
            model_version=p["model_version"],
            details={
                "previous_status": p["status"],
                "new_status": new_status,
                "ai_top_label": p["top_label"],
                "ai_top_score": p["top_score"],
                "ai_flagged": p["flagged"],
            },
        )

        return _public(_get(pid))

    @app.get("/api/audit")
    def audit(limit: int = 500):
        return db.list_audit(limit=limit)

    @app.post("/api/poll")
    async def poll_now():
        if state["engine"] is None or state["orthanc"] is None:
            raise HTTPException(503, "worker not running")

        n = await run_in_threadpool(
            poll_once,
            db,
            state["orthanc"],
            state["engine"],
            s.data_dir,
        )

        return {"processed": n}

    frontend = os.environ.get("FRONTEND_DIST")

    if frontend and Path(frontend).is_dir():
        app.mount(
            "/",
            StaticFiles(directory=frontend, html=True),
            name="viewer",
        )

    return app


app = create_app()
