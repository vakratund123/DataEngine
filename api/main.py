"""
FastAPI server for the Physical Synthetic Data Engine.

Endpoints:
  POST /simulate          → start a new simulation job
  GET  /jobs/{job_id}     → poll job status
  GET  /datasets          → list all generated datasets
  GET  /datasets/{job_id}/download  → stream dataset parquet
  GET  /health            → health check
"""
from __future__ import annotations
import asyncio
import uuid
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import GEMINI_API_KEY, DEFAULT_SCENARIOS
from engine.data_engine import DataEngine

app = FastAPI(
    title="AI7 Physical Synthetic Data Engine",
    description="Generate synthetic training data for physical AI / robotics",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton engine (shared across requests)
engine = DataEngine(api_key=GEMINI_API_KEY)


# ── Request / Response models ────────────────────────────────────────────────

class SimulateRequest(BaseModel):
    description: str
    scenarios: int = DEFAULT_SCENARIOS
    output_dir: Optional[str] = None


class SimulateResponse(BaseModel):
    job_id: str
    status: str
    message: str


# ── Background task wrapper ──────────────────────────────────────────────────

def _run_job(job_id: str, description: str, n_scenarios: int, output_dir):
    """Blocking call — runs in a thread via BackgroundTasks."""
    try:
        engine.run(
            description=description,
            n_scenarios=n_scenarios,
            output_dir=output_dir,
            job_id=job_id,
        )
    except Exception as e:
        engine.jobs[job_id]["status"] = "failed"
        engine.jobs[job_id]["error"]  = str(e)


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "engine": "AI7 Physical Synthetic Data Engine v1.0"}


@app.post("/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest, background_tasks: BackgroundTasks):
    """Start a simulation job in the background."""
    job_id = str(uuid.uuid4())[:8]

    # Pre-register with queued status
    engine.jobs[job_id] = {
        "job_id":      job_id,
        "status":      "queued",
        "description": req.description,
        "n_scenarios": req.scenarios,
    }

    background_tasks.add_task(
        _run_job, job_id, req.description, req.scenarios, req.output_dir
    )

    return SimulateResponse(
        job_id=job_id,
        status="queued",
        message=f"Job {job_id} started. Poll /jobs/{job_id} for status.",
    )


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    """Poll the status of a running or completed job."""
    job = engine.get_job(job_id)
    if "error" in job and job["error"] == "job not found":
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return job


@app.get("/datasets")
def list_datasets():
    """List all generated datasets with their catalog metadata."""
    datasets = engine.list_datasets()
    return {"count": len(datasets), "datasets": datasets}


@app.get("/datasets/{job_id}/download")
def download_dataset(job_id: str):
    """Download the Parquet dataset for a given job."""
    from config import OUTPUT_DIR
    parquet_path = OUTPUT_DIR / job_id / "dataset.parquet"
    if not parquet_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found")
    return FileResponse(
        path=str(parquet_path),
        media_type="application/octet-stream",
        filename=f"ai7_synthetic_{job_id}.parquet",
    )


@app.get("/datasets/{job_id}/catalog")
def get_catalog(job_id: str):
    """Return the catalog JSON for a dataset."""
    import json
    from config import OUTPUT_DIR
    catalog_path = OUTPUT_DIR / job_id / "catalog.json"
    if not catalog_path.exists():
        raise HTTPException(status_code=404, detail="Catalog not found")
    with open(catalog_path) as f:
        return json.load(f)


@app.get("/jobs")
def list_jobs():
    """List all in-memory jobs (current session only)."""
    return {"jobs": list(engine.jobs.values())}
