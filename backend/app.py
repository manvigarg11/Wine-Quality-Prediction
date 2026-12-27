"""WineIQ REST API and production React frontend."""
from __future__ import annotations

import csv
import io
import logging
import math
import os
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from .db import History
from .features import COLUMNS, CSV_TO_KEY, KEYS, KEY_TO_COLUMN
from .train import ARTIFACT_DIR, ROOT, probabilities

MAX_BYTES = 1_000_000
MAX_ROWS = 500


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    features: dict[str, float]


def validate_features(values, schema):
    if set(values) != set(KEYS):
        raise ValueError("Exactly the 11 required chemical properties must be supplied.")
    result = {}
    for f in schema:
        value = values[f["key"]]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{f['label']} must be a finite number.")
        if not f["min"] <= value <= f["max"]:
            raise ValueError(f"{f['label']} must be within dataset range {f['min']:g}–{f['max']:g}.")
        result[f["key"]] = float(value)
    return result


def frame_for(samples):
    return pd.DataFrame([{KEY_TO_COLUMN[key]: value for key, value in f.items()} for f in samples],
                        columns=COLUMNS)


def infer(bundle, samples):
    model, info = bundle["model"], bundle["info"]
    frame = frame_for(samples)
    good = probabilities(model, frame)
    labels = model.predict(frame)
    return [{"features": sample, "label": "Good rating" if int(label) == 1 else "Lower rating",
             "good_probability": float(prob), "model_version": info["version"]}
            for sample, prob, label in zip(samples, good, labels)]


def sensitivity(bundle, sample, original):
    """One-factor-at-a-time median substitution (not causal or a SHAP attribution)."""
    schema = bundle["info"]["features"]
    perturbed = [sample | {f["key"]: f["median"]} for f in schema]
    replaced = probabilities(bundle["model"], frame_for(perturbed))
    return sorted([
        {"key": f["key"], "label": f["label"], "reference": f["median"],
         "delta": float(p - original)}
        for f, p in zip(schema, replaced)
    ], key=lambda x: abs(x["delta"]), reverse=True)


def parse_csv(content, schema):
    try:
        stream = io.StringIO(content.decode("utf-8-sig"), newline="")
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or set(fields) not in (set(COLUMNS), set(COLUMNS + ["quality"])):
            raise ValueError("CSV must contain the 11 original chemical-column headers; quality is optional and ignored.")
        samples = []
        for index, row in enumerate(reader, start=2):
            if len(samples) >= MAX_ROWS:
                raise ValueError(f"At most {MAX_ROWS} data rows are permitted.")
            if None in row or any(row[col] is None for col in COLUMNS):
                raise ValueError(f"CSV row {index} has the wrong number of fields.")
            try:
                values = {CSV_TO_KEY[col]: float(row[col]) for col in COLUMNS}
                samples.append(validate_features(values, schema))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"CSV row {index}: {exc}") from exc
        if not samples:
            raise ValueError("CSV contains no data rows.")
        return samples
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Upload a valid UTF-8 comma-separated CSV.") from exc


def create_app(artifact_dir=None, db_path=None, frontend_dist=None):
    api = FastAPI(title="WineIQ", version="1.0.0",
                  description="Educational binary red-wine quality classification based on chemical measurements.")
    artifact_dir = Path(artifact_dir or os.environ.get("WINEIQ_ARTIFACT_DIR", ARTIFACT_DIR))
    db_path = Path(db_path or os.environ.get("WINEIQ_DB", ROOT / "backend" / "runtime" / "history.sqlite3"))
    dist = Path(frontend_dist or ROOT / "frontend" / "dist")
    history = History(db_path)
    bundle = None
    path = artifact_dir / "bundle.joblib"
    if path.exists():
        try:
            candidate = joblib.load(path)  # Only locally generated trusted artifacts.
            if candidate["info"]["sklearn_version"] != sklearn.__version__:
                raise ValueError("scikit-learn version differs from training")
            bundle = candidate
        except Exception:
            logging.exception("Unable to load WineIQ model")
    def active():
        if bundle is None:
            raise HTTPException(503, "Model not ready. Run python -m backend.train and restart the API.")
        return bundle

    @api.get("/api/health")
    def health():
        return {"status": "ready" if bundle else "model_not_ready",
                "version": bundle["info"]["version"] if bundle else None}

    @api.get("/api/overview")
    def overview():
        return active()["info"] | {"prediction_count": history.count()}

    @api.post("/api/predict", status_code=201)
    def predict(payload: Sample):
        b = active()
        try:
            sample = validate_features(payload.features, b["info"]["features"])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        result = infer(b, [sample])[0]
        deltas = sensitivity(b, sample, result["good_probability"])
        saved = history.insert_many([result])[0]
        return saved | {"model": b["info"]["selected_model"], "sensitivity": deltas}

    @api.post("/api/bulk", status_code=201)
    async def bulk(request: Request):
        b = active()
        content = bytearray()
        async for chunk in request.stream():
            content.extend(chunk)
            if len(content) > MAX_BYTES:
                raise HTTPException(413, "CSV must be at most 1 MB.")
        try:
            samples = parse_csv(bytes(content), b["info"]["features"])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        from starlette.concurrency import run_in_threadpool
        rows = await run_in_threadpool(infer, b, samples)
        saved = await run_in_threadpool(history.insert_many, rows)
        return {"items": saved, "count": len(saved)}

    @api.get("/api/template.csv")
    def template():
        schema = active()["info"]["features"]
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow({f["column"]: f["median"] for f in schema})
        return Response(stream.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="wineiq-template.csv"'})

    @api.get("/api/history")
    def list_history(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
        return {"items": history.list(limit, offset), "total": history.count()}

    @api.delete("/api/history/{record_id}", status_code=204)
    def delete(record_id: int):
        if not history.delete(record_id):
            raise HTTPException(404, "Prediction not found.")
        return Response(status_code=204)

    @api.get("/api/history.csv")
    def export():
        columns = ["id", "created_at"] + COLUMNS + ["label", "good_probability", "model_version"]
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in history.list(-1):
            sample = row.pop("features")
            writer.writerow(row | {KEY_TO_COLUMN[k]: v for k, v in sample.items()})
        return Response(stream.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="wineiq-history.csv"'})

    if dist.is_dir():
        api.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    else:
        @api.get("/")
        def root():
            return {"message": "WineIQ API. Build the frontend or start Vite.", "docs": "/docs"}
    return api


app = create_app()
