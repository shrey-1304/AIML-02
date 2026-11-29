
"""Milestone 5: pull new studies from Orthanc, run inference, store results.

Uses Orthanc's /changes feed and reacts to `StableStudy` events (fired once no
new instance has arrived for StableAge seconds). The change cursor is stored
in SQLite so restarts don't reprocess history; instances already in the DB
are skipped.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from PIL import Image

from service.db import DB
from service.inference import Engine, UnsupportedStudy
from service.orthanc_client import OrthancClient

log = logging.getLogger(__name__)
CURSOR = "orthanc_changes_seq"


def process_study(
    db: DB,
    orthanc: OrthancClient,
    engine: Engine,
    data_dir: Path,
    study_id: str,
) -> int:
    done = 0

    for inst in orthanc.study_instances(study_id):
        iid = inst["ID"]

        if db.has_instance(iid):
            continue

        try:
            pred = engine.predict(orthanc.instance_file(iid))

        except UnsupportedStudy as e:
            db.audit(
                "SKIPPED",
                "system",
                model_version=engine.version,
                details={
                    "orthanc_instance": iid,
                    "reason": str(e),
                },
            )
            continue

        # Output paths
        img_path = data_dir / "images" / f"{iid}.png"
        heat_path = data_dir / "heatmaps" / f"{iid}.png"
        mask_path = data_dir / "masks" / f"{iid}.png"

        # Create output directories
        img_path.parent.mkdir(parents=True, exist_ok=True)
        heat_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)

        # Save original display image
        Image.fromarray(pred.display).save(img_path)

        # Save Grad-CAM heatmap
        Image.fromarray(
            pred.heatmap,
            mode="RGBA",
        ).save(heat_path)

        # Save MONAI U-Net lung segmentation mask
        Image.fromarray(
            pred.lung_mask,
            mode="L",
        ).save(mask_path)

        # Store prediction in database
        pid = db.insert_prediction(
            orthanc_study=study_id,
            orthanc_instance=iid,
            study_uid=pred.meta.get("StudyInstanceUID"),
            modality=pred.meta.get("Modality"),
            model_version=engine.version,
            top_label=pred.top_label,
            top_score=pred.top_score,
            cam_label=pred.cam_label,
            scores=pred.scores,
            thresholds=pred.thresholds,
            flagged=pred.flagged,
            image_path=str(img_path),
            heatmap_path=str(heat_path),
            lung_mask_path=str(mask_path),
        )

        # Record AI prediction in audit log
        db.audit(
            "AI_PREDICTION",
            "system",
            prediction_id=pid,
            model_version=engine.version,
            details={
                "top_label": pred.top_label,
                "top_score": round(pred.top_score, 4),
                "flagged": pred.flagged,
            },
        )

        log.info(
            "prediction %s for instance %s: %s (%.2f)",
            pid,
            iid,
            pred.top_label,
            pred.top_score,
        )

        done += 1

    return done


def poll_once(
    db: DB,
    orthanc: OrthancClient,
    engine: Engine,
    data_dir: str | Path,
) -> int:
    data_dir = Path(data_dir)

    since = int(db.get_kv(CURSOR, "0"))
    processed = 0

    while True:
        ch = orthanc.changes(since=since)

        for c in ch.get("Changes", []):
            if c.get("ChangeType") == "StableStudy":
                processed += process_study(
                    db,
                    orthanc,
                    engine,
                    data_dir,
                    c["ID"],
                )

        since = int(ch.get("Last", since))
        db.set_kv(CURSOR, str(since))

        if ch.get("Done", True):
            return processed


def worker_loop(
    stop: threading.Event,
    db: DB,
    orthanc: OrthancClient,
    engine: Engine,
    data_dir: str,
    poll_seconds: float,
    state: dict,
) -> None:
    log.info(
        "worker started, polling %s every %.1fs",
        orthanc.url,
        poll_seconds,
    )

    while not stop.is_set():
        try:
            n = poll_once(
                db,
                orthanc,
                engine,
                data_dir,
            )

            state.update(
                last_poll_ok=True,
                last_error=None,
            )

            if n:
                log.info(
                    "processed %d new instance(s)",
                    n,
                )

        except Exception as e:
            # Keep the loop alive and expose errors through /api/health
            state.update(
                last_poll_ok=False,
                last_error=repr(e),
            )

            log.warning(
                "poll failed: %r",
                e,
            )

        stop.wait(poll_seconds)
