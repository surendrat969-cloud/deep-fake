"""Phase 22: Advanced Model Benchmark Testing API."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, get_current_user_or_query_token
from app.db.session import get_db
from app.models.entities import BenchmarkExperiment, ModelInfo, User
from app.services.audit import log_audit_event
from app.services.benchmarks import run_image_dataset_benchmark, run_latency_benchmark
from app.services.case_report import build_benchmark_pdf

router = APIRouter(prefix="/benchmarks", tags=["Model Benchmarks"])


class LatencyBenchmarkRequest(BaseModel):
    name: str = Field(default="CPU/GPU Inference Latency Probe", min_length=2, max_length=140)
    model_names: list[str] | None = None
    runs_per_model: int = Field(default=3, ge=1, le=10)


class DatasetBenchmarkRequest(BaseModel):
    name: str = Field(default="Held-Out Dataset Evaluation", min_length=2, max_length=140)
    dataset_path: str = Field(default="ml/data/processed/test")
    model_names: list[str] | None = None
    max_per_class: int = Field(default=50, ge=1, le=500)


def _serialize(row: BenchmarkExperiment) -> dict:
    return {
        "id": row.id,
        "name": row.name,
        "experiment_type": row.experiment_type,
        "dataset_path": row.dataset_path,
        "status": row.status,
        "results": row.results_json,
        "summary": row.summary,
        "report_url": f"/api/v1/benchmarks/{row.id}/report",
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.get("")
def list_benchmarks(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = db.scalars(
        select(BenchmarkExperiment)
        .where(BenchmarkExperiment.owner_id == current_user.id)
        .order_by(desc(BenchmarkExperiment.created_at))
        .limit(30)
    ).all()
    return [_serialize(r) for r in rows]


@router.post("/latency", status_code=status.HTTP_201_CREATED)
def run_latency_experiment(
    payload: LatencyBenchmarkRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    models = payload.model_names or [m.name for m in db.scalars(select(ModelInfo)).all()]
    res = run_latency_benchmark(models, runs=payload.runs_per_model)
    measured_count = sum(1 for m in res["models"] if m["status"] == "measured")
    row = BenchmarkExperiment(
        owner_id=current_user.id,
        name=payload.name,
        experiment_type="latency_probe",
        dataset_path=None,
        status="completed",
        results_json=res,
        summary=f"Measured real inference latency across {measured_count} trained model(s) ({payload.runs_per_model} runs each).",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    log_audit_event(db, "benchmark.latency", actor=current_user, resource_type="benchmark", resource_id=row.id, request=request)
    return _serialize(row)


@router.post("/dataset", status_code=status.HTTP_201_CREATED)
def run_dataset_experiment(
    payload: DatasetBenchmarkRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    repo_root = Path(__file__).resolve().parents[4]
    ds_path = Path(payload.dataset_path)
    if not ds_path.is_absolute():
        ds_path = repo_root / ds_path
    # Restrict dataset access to project workspace ml/data to prevent arbitrary path reads
    try:
        ds_path.resolve().relative_to((repo_root / "ml" / "data").resolve())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="dataset_path must reside inside ml/data/ for security.",
        )

    models = payload.model_names or [
        m.name
        for m in db.scalars(select(ModelInfo)).all()
        if m.name not in {"wav2vec2_asvspoof", "audio_cnn_baseline"}
    ]
    try:
        res = run_image_dataset_benchmark(ds_path, models, max_per_class=payload.max_per_class)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    row = BenchmarkExperiment(
        owner_id=current_user.id,
        name=payload.name,
        experiment_type="dataset_eval",
        dataset_path=str(payload.dataset_path),
        status="completed",
        results_json=res,
        summary=f"Evaluated on {res['total_samples']} real samples ({res['real_count']} real, {res['fake_count']} fake).",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    log_audit_event(db, "benchmark.dataset", actor=current_user, resource_type="benchmark", resource_id=row.id, request=request)
    return _serialize(row)


@router.get("/{benchmark_id}/report")
def download_benchmark_pdf(
    benchmark_id: int,
    current_user: User = Depends(get_current_user_or_query_token),
    db: Session = Depends(get_db),
) -> FileResponse:
    row = db.get(BenchmarkExperiment, benchmark_id)
    if not row or (row.owner_id != current_user.id and current_user.role.name != "admin"):
        raise HTTPException(status_code=404, detail="Benchmark experiment not found.")
    pdf = build_benchmark_pdf(row)
    return FileResponse(pdf, media_type="application/pdf", filename=pdf.name)
